use crate::scene::{AudioSource, AudioTrack, Scene};
use std::f32::consts::{PI, TAU};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Default output sample rate (CD-quality stereo, 44.1 kHz).
pub const DEFAULT_SAMPLE_RATE: u32 = 44_100;

const SOFT_LIMIT_HEADROOM: f32 = 0.95;
static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

// ============================================================================
// 1. Deterministic PRNG & Core DSP Primitives
// ============================================================================

/// Deterministic SplitMix64 PRNG seeded from track names so synthesis is 100% reproducible.
#[derive(Clone, Debug)]
struct Rng {
    state: u64,
}

impl Rng {
    fn from_seed(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0.0, 1.0)`.
    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / (1u64 << 24) as f32)
    }

    /// Uniform bipolar float in `[-1.0, 1.0)`.
    #[inline]
    fn next_bipolar(&mut self) -> f32 {
        self.next_f32() * 2.0 - 1.0
    }
}

/// Stable 64-bit FNV-1a hash (independent of Rust RandomState randomization).
fn fnv1a_64(text: &str) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325_u64;
    for b in text.bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01B3);
    }
    hash
}

/// Paul Kellet 7-tap pink noise filter (-3 dB/octave warm spectrum).
#[derive(Clone, Debug, Default)]
struct PinkNoise {
    b0: f32,
    b1: f32,
    b2: f32,
    b3: f32,
    b4: f32,
    b5: f32,
    b6: f32,
}

impl PinkNoise {
    #[inline]
    fn next(&mut self, white: f32) -> f32 {
        self.b0 = 0.99886 * self.b0 + white * 0.0555179;
        self.b1 = 0.99332 * self.b1 + white * 0.0750759;
        self.b2 = 0.96900 * self.b2 + white * 0.1538520;
        self.b3 = 0.86650 * self.b3 + white * 0.3104856;
        self.b4 = 0.55000 * self.b4 + white * 0.5329522;
        self.b5 = -0.7616 * self.b5 - white * 0.0168980;
        let out = self.b0 + self.b1 + self.b2 + self.b3 + self.b4 + self.b5 + self.b6 + white * 0.5362;
        self.b6 = white * 0.115926;
        out * 0.11
    }
}

/// Zero-delay-feedback (TPT) State Variable Filter (stable under fast modulation).
#[derive(Clone, Debug, Default)]
struct Svf {
    ic1eq: f32,
    ic2eq: f32,
}

impl Svf {
    /// Returns `(lowpass, normalized_bandpass, highpass)`.
    #[inline]
    fn tick(&mut self, input: f32, cutoff_hz: f32, q: f32, sr: f32) -> (f32, f32, f32) {
        let fc = cutoff_hz.clamp(20.0, (sr * 0.44).max(20.0));
        let g = (PI * fc / sr).tan();
        let k = 1.0 / q.max(0.5);
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let v3 = input - self.ic2eq;
        let v1 = a1 * self.ic1eq + a2 * v3;
        let v2 = self.ic2eq + a2 * self.ic1eq + a3 * v3;
        self.ic1eq = 2.0 * v1 - self.ic1eq;
        self.ic2eq = 2.0 * v2 - self.ic2eq;
        let bp_norm = k * v1;
        let hp = input - bp_norm - v2;
        (v2, bp_norm, hp)
    }
}

/// First-order DC-blocking highpass filter (~12 Hz cutoff to preserve deep sub-bass).
#[derive(Clone, Debug)]
struct DcBlocker {
    r: f32,
    prev_x: f32,
    prev_y: f32,
}

impl DcBlocker {
    fn new(sample_rate: f32) -> Self {
        let r = (-TAU * 12.0 / sample_rate.max(1.0)).exp().clamp(0.95, 0.9995);
        Self {
            r,
            prev_x: 0.0,
            prev_y: 0.0,
        }
    }

    #[inline]
    fn tick(&mut self, x: f32) -> f32 {
        let x = if x.is_finite() { x } else { 0.0 };
        let y = x - self.prev_x + self.r * self.prev_y;
        self.prev_x = x;
        self.prev_y = if y.is_finite() { y } else { 0.0 };
        self.prev_y
    }
}

/// PolyBLEP anti-aliased correction residual for a discontinuity at phase `t in [0, 1)`.
#[inline]
fn poly_blep(t: f32, dt: f32) -> f32 {
    if dt <= 1e-6 {
        return 0.0;
    }
    if t < dt {
        let x = t / dt;
        x + x - x * x - 1.0
    } else if t > 1.0 - dt {
        let x = (t - 1.0) / dt;
        x * x + x + x + 1.0
    } else {
        0.0
    }
}

#[inline]
fn poly_blep_saw(phase: f32, dt: f32) -> f32 {
    let p = phase.rem_euclid(1.0);
    (2.0 * p - 1.0) - poly_blep(p, dt)
}

#[inline]
fn soft_limit(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    SOFT_LIMIT_HEADROOM * (x / SOFT_LIMIT_HEADROOM).tanh()
}

#[inline]
fn sanitize_non_neg(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 {
        v
    } else {
        0.0
    }
}

#[inline]
fn sanitize_pan(pan: f32) -> f32 {
    if pan.is_finite() {
        pan.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn sanitize_raw_pitch(pitch: f32) -> f32 {
    if pitch.is_finite() && pitch > 0.0 {
        pitch
    } else {
        1.0
    }
}

#[inline]
fn equal_power_gains(pan: f32) -> (f32, f32) {
    let p = sanitize_pan(pan);
    if p <= -1.0 {
        return (1.0, 0.0);
    }
    if p >= 1.0 {
        return (0.0, 1.0);
    }
    let angle = (p + 1.0) * 0.25 * PI;
    (angle.cos(), angle.sin())
}

#[inline]
fn apply_stereo_pan(sl: f32, sr: f32, pan: f32) -> (f32, f32) {
    let p = sanitize_pan(pan);
    let (gl, gr) = equal_power_gains(p);
    let mono = 0.5 * (sl + sr);
    let stereo_mix = 1.0 - p.abs();
    let in_l = mono + (sl - mono) * stereo_mix;
    let in_r = mono + (sr - mono) * stereo_mix;
    (in_l * gl, in_r * gr)
}

#[inline]
fn smooth_fade_curve(u: f32) -> f32 {
    let x = u.clamp(0.0, 1.0);
    0.5 - 0.5 * (PI * x).cos()
}

// ============================================================================
// 2. Built-in Procedural Synth & Foley Presets
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SynthPreset {
    DarkDrone,
    Rain,
    Wind,
    Footstep,
    Heartbeat,
    HorrorSting,
    MonsterRoar,
    Gasp,
    Whoosh,
    Impact,
    Chime,
    Laser,
    Beep,
    Tone,
}

impl SynthPreset {
    fn parse(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "dark_drone" | "drone" | "suspense" => Self::DarkDrone,
            "rain" | "night_rain" => Self::Rain,
            "wind" | "alley_wind" => Self::Wind,
            "footstep" | "wet_step" | "step" => Self::Footstep,
            "heartbeat" | "heart" => Self::Heartbeat,
            "horror_sting" | "sting" | "scare" => Self::HorrorSting,
            "monster_roar" | "roar" | "skull_roar" => Self::MonsterRoar,
            "gasp" | "shock" => Self::Gasp,
            "whoosh" | "swoosh" => Self::Whoosh,
            "impact" | "thud" | "boom" => Self::Impact,
            "chime" | "bell" => Self::Chime,
            "laser" | "sci_fi" => Self::Laser,
            "beep" | "ui" => Self::Beep,
            "tone" | "sine" => Self::Tone,
            _ => Self::Tone,
        }
    }

    fn is_ambient(self) -> bool {
        matches!(self, Self::DarkDrone | Self::Rain | Self::Wind)
    }

    fn default_duration(self, remaining_scene: f32) -> f32 {
        match self {
            Self::DarkDrone | Self::Rain | Self::Wind => remaining_scene.max(0.0),
            Self::Footstep => 0.22,
            Self::Heartbeat => 0.70,
            Self::HorrorSting => 2.40,
            Self::MonsterRoar => 2.60,
            Self::Gasp => 0.45,
            Self::Whoosh => 0.65,
            Self::Impact => 0.85,
            Self::Chime => 1.80,
            Self::Laser => 0.35,
            Self::Beep => 0.18,
            Self::Tone => 0.80,
        }
    }
}

struct PresetState {
    preset: SynthPreset,
    sr: f32,
    rng_l: Rng,
    rng_r: Rng,
    pink_l: PinkNoise,
    pink_r: PinkNoise,
    svf_l: Svf,
    svf_r: Svf,
    svf_aux_l: Svf,
    svf_aux_r: Svf,
    // Oscillator phases in [0, 1)
    p0: f32,
    p1: f32,
    p2: f32,
    p3: f32,
    p4: f32,
    p5: f32,
    // Raindrop / rumble / envelope helpers
    drop_env_l: f32,
    drop_freq_l: f32,
    drop_env_r: f32,
    drop_freq_r: f32,
    smooth_noise: f32,
    beat_phase_a: f32,
    beat_phase_b: f32,
}

impl PresetState {
    fn new(preset: SynthPreset, seed: u64, sr: f32) -> Self {
        Self {
            preset,
            sr,
            rng_l: Rng::from_seed(seed),
            rng_r: Rng::from_seed(seed ^ 0xD1B5_4A32_D192_ED03),
            pink_l: PinkNoise::default(),
            pink_r: PinkNoise::default(),
            svf_l: Svf::default(),
            svf_r: Svf::default(),
            svf_aux_l: Svf::default(),
            svf_aux_r: Svf::default(),
            p0: 0.0,
            p1: 0.0,
            p2: 0.0,
            p3: 0.0,
            p4: 0.0,
            p5: 0.0,
            drop_env_l: 0.0,
            drop_freq_l: 3200.0,
            drop_env_r: 0.0,
            drop_freq_r: 4100.0,
            smooth_noise: 0.0,
            beat_phase_a: 0.0,
            beat_phase_b: 0.0,
        }
    }

    fn reset_cycle(&mut self) {
        self.svf_l = Svf::default();
        self.svf_r = Svf::default();
        self.svf_aux_l = Svf::default();
        self.svf_aux_r = Svf::default();
        self.p0 = 0.0;
        self.p1 = 0.0;
        self.p2 = 0.0;
        self.p3 = 0.0;
        self.p4 = 0.0;
        self.p5 = 0.0;
        self.drop_env_l = 0.0;
        self.drop_env_r = 0.0;
        self.beat_phase_a = 0.0;
        self.beat_phase_b = 0.0;
    }

    #[inline]
    fn advance(phase: &mut f32, freq: f32, sr: f32) -> f32 {
        let out = *phase;
        *phase = (*phase + freq / sr).rem_euclid(1.0);
        out
    }

    /// Synthesizes one stereo sample at local time `t` within a cycle of length `cycle_dur`.
    fn next_sample(&mut self, t: f32, cycle_dur: f32, raw_pitch: f32) -> (f32, f32) {
        let sr = self.sr;
        let p = raw_pitch.clamp(0.1, 8.0);
        let dur = cycle_dur.max(0.02);

        match self.preset {
            SynthPreset::DarkDrone => {
                // Detuned sub-bass bed + dark minor-second/tritone harmonic tension.
                let lfo1 = 0.5 + 0.5 * (TAU * 0.11 * t).sin();
                let lfo2 = 0.5 + 0.5 * (TAU * 0.067 * t + 1.3).sin();
                let lfo_r = 0.5 + 0.5 * (TAU * 0.083 * t + 2.4).sin();

                let a0 = Self::advance(&mut self.p0, 46.0 * p, sr);
                let a1 = Self::advance(&mut self.p1, 46.7 * p, sr);
                let a2 = Self::advance(&mut self.p2, 69.0 * p, sr);
                let a3 = Self::advance(&mut self.p3, 97.0 * p, sr);
                let a4 = Self::advance(&mut self.p4, 97.8 * p, sr);
                let a5 = Self::advance(&mut self.p5, 23.0 * p, sr);

                let sub_l = (a0 * TAU).sin() * 0.40 + (a1 * TAU).sin() * 0.28 + (a5 * TAU).sin() * 0.16;
                let sub_r = (a0 * TAU + 0.18).sin() * 0.38 + (a1 * TAU - 0.15).sin() * 0.30 + (a5 * TAU).sin() * 0.16;

                let harm_l = (a2 * TAU).sin() * 0.20 + (a3 * TAU).sin() * (0.12 + 0.08 * lfo2);
                let harm_r = (a2 * TAU + 0.45).sin() * 0.20 + (a4 * TAU).sin() * (0.12 + 0.08 * lfo_r);

                let w_l = self.rng_l.next_bipolar();
                let w_r = self.rng_r.next_bipolar();
                let air_l = self.pink_l.next(w_l) * 0.26;
                let air_r = self.pink_r.next(w_r) * 0.26;

                // Subtle vinyl dust crackle
                let dust_l = if self.rng_l.next_f32() < 4.5 / sr {
                    self.rng_l.next_bipolar() * 0.12
                } else {
                    0.0
                };
                let dust_r = if self.rng_r.next_f32() < 4.5 / sr {
                    self.rng_r.next_bipolar() * 0.12
                } else {
                    0.0
                };

                let cutoff_l = 125.0 + 235.0 * lfo1 + 55.0 * lfo2;
                let cutoff_r = 125.0 + 235.0 * lfo1 + 55.0 * lfo_r;

                let (lp_l, _, _) = self.svf_l.tick(sub_l + harm_l + air_l, cutoff_l, 2.6, sr);
                let (lp_r, _, _) = self.svf_r.tick(sub_r + harm_r + air_r, cutoff_r, 2.6, sr);

                let (_, _, air_hi_l) = self.svf_aux_l.tick(air_l * 0.55 + dust_l, 1600.0, 0.9, sr);
                let (_, _, air_hi_r) = self.svf_aux_r.tick(air_r * 0.55 + dust_r, 1750.0, 0.9, sr);

                let env = (t / 0.25).clamp(0.0, 1.0);
                let out_l = (lp_l * 0.78 + sub_l * 0.25 + air_hi_l * 0.22) * env;
                let out_r = (lp_r * 0.78 + sub_r * 0.25 + air_hi_r * 0.22) * env;
                (out_l, out_r)
            }

            SynthPreset::Rain => {
                let w_l = self.rng_l.next_bipolar();
                let w_r = self.rng_r.next_bipolar();
                let pk_l = self.pink_l.next(w_l);
                let pk_r = self.pink_r.next(w_r);

                // Lush rain sheen (mid-high wet spray)
                let (rumble_l, spray_l, _) = self.svf_l.tick(pk_l, 1450.0 * p, 0.75, sr);
                let (rumble_r, spray_r, _) = self.svf_r.tick(pk_r, 1620.0 * p, 0.75, sr);

                // Crisp high-frequency street raindrop crackle impulses
                let drop_prob = (95.0 / sr).clamp(0.0, 0.05);
                if self.rng_l.next_f32() < drop_prob {
                    self.drop_env_l = 0.25 + 0.75 * self.rng_l.next_f32();
                    self.drop_freq_l = (2400.0 + 4200.0 * self.rng_l.next_f32()) * p;
                }
                if self.rng_r.next_f32() < drop_prob {
                    self.drop_env_r = 0.25 + 0.75 * self.rng_r.next_f32();
                    self.drop_freq_r = (2400.0 + 4200.0 * self.rng_r.next_f32()) * p;
                }
                let drop_decay = (-210.0 / sr).exp();
                self.drop_env_l *= drop_decay;
                self.drop_env_r *= drop_decay;

                let (_, ping_l, _) = self.svf_aux_l.tick(w_l * self.drop_env_l, self.drop_freq_l, 3.8, sr);
                let (_, ping_r, _) = self.svf_aux_r.tick(w_r * self.drop_env_r, self.drop_freq_r, 3.8, sr);

                // Soft city low rumble swell
                let city_swell = 0.78 + 0.22 * (TAU * 0.08 * t).sin();
                let low_l = rumble_l * 0.34 * city_swell;
                let low_r = rumble_r * 0.34 * city_swell;

                let env = (t / 0.15).clamp(0.0, 1.0);
                let out_l = (low_l + spray_l * 0.62 + w_l * 0.045 + ping_l * 0.65) * env;
                let out_r = (low_r + spray_r * 0.62 + w_r * 0.045 + ping_r * 0.65) * env;
                (out_l, out_r)
            }

            SynthPreset::Wind => {
                let w_l = self.rng_l.next_bipolar();
                let w_r = self.rng_r.next_bipolar();
                let pk_l = self.pink_l.next(w_l);
                let pk_r = self.pink_r.next(w_r);

                // Multi-LFO slow whistle drifting between 240 Hz and 680 Hz
                let lfo_slow = 0.5 + 0.5 * (TAU * 0.13 * t).sin();
                let lfo_mid = 0.5 + 0.5 * (TAU * 0.29 * t + 0.9).sin();
                let lfo_drift = 0.5 + 0.5 * (TAU * 0.071 * t + 2.1).sin();

                let f_l = (240.0 + 440.0 * (0.55 * lfo_slow + 0.30 * lfo_mid + 0.15 * lfo_drift)) * p;
                let f_r = (240.0 + 440.0 * (0.50 * lfo_slow + 0.25 * (0.5 + 0.5 * (TAU * 0.27 * t + 2.0).sin()) + 0.25 * lfo_drift)) * p;

                let (_, whistle_l, _) = self.svf_l.tick(pk_l, f_l, 5.2, sr);
                let (_, whistle_r, _) = self.svf_r.tick(pk_r, f_r, 5.2, sr);

                let (draft_l, breath_l, _) = self.svf_aux_l.tick(pk_l, 150.0 + 140.0 * lfo_slow, 1.4, sr);
                let (draft_r, breath_r, _) = self.svf_aux_r.tick(pk_r, 165.0 + 130.0 * lfo_drift, 1.4, sr);

                let gust = 0.55 + 0.45 * (0.65 * lfo_slow + 0.35 * lfo_mid);
                let env = (t / 0.20).clamp(0.0, 1.0);
                let out_l = (whistle_l * 0.62 + breath_l * 0.35 + draft_l * 0.45) * gust * env;
                let out_r = (whistle_r * 0.62 + breath_r * 0.35 + draft_r * 0.45) * gust * env;
                (out_l, out_r)
            }

            SynthPreset::Footstep => {
                // Sharp heel thud (110 Hz -> 45 Hz, ~45 ms) + wet cobblestone gravel splash (~95 ms).
                let attack = (t / 0.002).clamp(0.0, 1.0);
                let heel_freq = (45.0 + 65.0 * (-t / 0.022).exp()) * p;
                let ph = Self::advance(&mut self.p0, heel_freq, sr);
                let heel_env = (-t / 0.026).exp() * attack;
                let heel = (ph * TAU).sin() * heel_env * 0.90;

                // Subtle hard stone click
                let pk_phase = Self::advance(&mut self.p1, 310.0 * p, sr);
                let knock = (pk_phase * TAU).sin() * (-t / 0.011).exp() * attack * 0.28;

                // Wet gravel splash noise burst sweeping across 900 - 2800 Hz
                let w = self.rng_l.next_bipolar();
                let pk = self.pink_l.next(w);
                let splash_env = (-(t - 0.006).max(0.0) / 0.048).exp() * (t / 0.008).clamp(0.0, 1.0);
                let grit_mod = 0.72 + 0.28 * (self.rng_l.next_f32() > 0.88) as u8 as f32 * 1.4;
                let cutoff = (900.0 + 1900.0 * (-t / 0.06).exp()) * p;
                let (_, splash_bp, _) = self.svf_l.tick((w * 0.55 + pk * 0.45) * grit_mod, cutoff, 1.7, sr);

                let (_, hi_wet, _) = self.svf_aux_l.tick(w, 2600.0 * p, 1.2, sr);
                let wet_tail = hi_wet * (-(t - 0.012).max(0.0) / 0.055).exp() * (t / 0.012).clamp(0.0, 1.0) * 0.24;

                let mono = heel + knock + splash_bp * splash_env * 0.85 + wet_tail;
                (mono, mono)
            }

            SynthPreset::Heartbeat => {
                // Double lub-dub repeating every 0.85 / pitch when duration > 0.7s.
                let lub_f = (32.0 + 26.0 * (-t / 0.038).exp()) * p;
                let pa = Self::advance(&mut self.beat_phase_a, lub_f, sr);
                let lub_env = (t / 0.008).clamp(0.0, 1.0) * (-t / 0.068).exp();
                let lub_raw = (pa * TAU).sin() + 0.22 * (pa * TAU * 2.0).sin();
                let lub = (lub_raw * 0.88).tanh() * lub_env;

                let dub_offset = 0.24 / p.clamp(0.5, 2.5);
                let dub = if t >= dub_offset {
                    let td = t - dub_offset;
                    let dub_f = (28.0 + 22.0 * (-td / 0.032).exp()) * p;
                    let pb = Self::advance(&mut self.beat_phase_b, dub_f, sr);
                    let dub_env = (td / 0.007).clamp(0.0, 1.0) * (-td / 0.055).exp();
                    let dub_raw = (pb * TAU).sin() + 0.18 * (pb * TAU * 2.0).sin();
                    (dub_raw * 0.82).tanh() * dub_env * 0.78
                } else {
                    0.0
                };

                // Muffled blood/chest resonance on thumps
                let w = self.rng_l.next_bipolar();
                let thump_env = lub_env + if t >= dub_offset {
                    (-((t - dub_offset).max(0.0)) / 0.045).exp() * 0.65
                } else {
                    0.0
                };
                let (chest, _, _) = self.svf_l.tick(self.pink_l.next(w), 135.0 * p, 1.6, sr);
                let mono = (lub + dub) * 0.92 + chest * thump_env * 0.30;
                (mono, mono)
            }

            SynthPreset::HorrorSting => {
                // Massive sub-drop boom (95 -> 26 Hz) + dissonant metallic bowed cluster.
                let attack_sub = (t / 0.006).clamp(0.0, 1.0);
                let sub_f = (26.0 + 69.0 * (-t / 0.42).exp()) * p;
                let ps = Self::advance(&mut self.p0, sub_f, sr);
                let sub_env = attack_sub * (-t / 1.15).exp();
                let sub = ((ps * TAU).sin() * 1.45).tanh() * sub_env * 0.72;

                // Dissonant minor-second / tritone cluster around 580, 615, 870, 1240 Hz
                let vib = 1.0 + 0.004 * (TAU * 5.2 * t).sin();
                let c0 = Self::advance(&mut self.p1, 580.0 * p * vib, sr);
                let c1 = Self::advance(&mut self.p2, 615.0 * p * (2.0 - vib), sr);
                let c2 = Self::advance(&mut self.p3, 870.0 * p * vib, sr);
                let c3 = Self::advance(&mut self.p4, 1240.0 * p * (1.0 + 0.006 * (TAU * 7.1 * t).sin()), sr);

                let dt0 = 580.0 * p / sr;
                let dt1 = 615.0 * p / sr;
                let dt2 = 870.0 * p / sr;
                let dt3 = 1240.0 * p / sr;

                let cluster_l = poly_blep_saw(c0, dt0) * 0.32
                    + poly_blep_saw(c1 + 0.17, dt1) * 0.30
                    + poly_blep_saw(c2, dt2) * 0.22
                    + poly_blep_saw(c3 + 0.31, dt3) * 0.16;
                let cluster_r = poly_blep_saw(c0 + 0.23, dt0) * 0.30
                    + poly_blep_saw(c1, dt1) * 0.32
                    + poly_blep_saw(c2 + 0.41, dt2) * 0.20
                    + poly_blep_saw(c3, dt3) * 0.18;

                // Metallic bowed scrape transient
                let w_l = self.rng_l.next_bipolar();
                let w_r = self.rng_r.next_bipolar();
                let scrape_env = (t / 0.015).clamp(0.0, 1.0) * (-t / 0.85).exp();
                let screech_cutoff = (2600.0 * (-t / 0.95).exp() + 720.0) * p;
                let (_, sc_l, _) = self.svf_l.tick(cluster_l + w_l * 0.25, screech_cutoff, 2.8, sr);
                let (_, sc_r, _) = self.svf_r.tick(cluster_r + w_r * 0.25, screech_cutoff * 1.07, 2.8, sr);

                let screech_env = (t / 0.018).clamp(0.0, 1.0) * (-t / 0.95).exp();
                let out_l = sub + (sc_l * 0.65 + cluster_l * 0.16) * screech_env + w_l * scrape_env * 0.08;
                let out_r = sub + (sc_r * 0.65 + cluster_r * 0.16) * screech_env + w_r * scrape_env * 0.08;
                (out_l, out_r)
            }

            SynthPreset::MonsterRoar => {
                // Guttural vocal roar: saw+sub sweep (135 -> 62 Hz) with ~28 Hz AM/FM rattle + dual formants.
                let u = (t / dur).clamp(0.0, 1.0);
                let attack = (t / 0.085).clamp(0.0, 1.0);
                let tail = ((1.0 - u) / 0.28).clamp(0.0, 1.0);
                let roar_env = attack * smooth_fade_curve(tail) * (0.65 + 0.35 * (-t / 1.4).exp());

                // Smooth organic pitch jitter
                let raw_j = self.rng_l.next_bipolar();
                self.smooth_noise += (raw_j - self.smooth_noise) * (120.0 / sr).clamp(0.0, 1.0);

                // Pitch contour: slight fierce rise then ominous downward drop 135 -> 62 Hz
                let contour = 62.0 + 73.0 * (1.0 - u.powf(0.75)) + 16.0 * (-(u - 0.12).powi(2) / 0.015).exp();
                let rattle_hz = 28.0 + 5.0 * (TAU * 3.1 * t).sin() + 4.0 * self.smooth_noise;
                let rattle_ph = Self::advance(&mut self.p3, rattle_hz, sr);
                let fm_rattle = 1.0 + 0.11 * (rattle_ph * TAU).sin() + 0.05 * self.smooth_noise;
                let am_rattle = 0.68 + 0.32 * (rattle_ph * TAU).sin();

                let freq = (contour * p * fm_rattle).max(24.0);
                let dt = freq / sr;
                let ph_saw = Self::advance(&mut self.p0, freq, sr);
                let ph_sub = Self::advance(&mut self.p1, freq * 0.5, sr);
                let ph_det = Self::advance(&mut self.p2, freq * 1.015, sr);

                let osc = poly_blep_saw(ph_saw, dt) * 0.52
                    + poly_blep_saw(ph_det, dt * 1.015) * 0.30
                    + (ph_sub * TAU).sin() * 0.38;

                let w_l = self.rng_l.next_bipolar();
                let w_r = self.rng_r.next_bipolar();
                let rasp_l = (osc * 1.35 + w_l * 0.42) * am_rattle;
                let rasp_r = (osc * 1.35 + w_r * 0.42) * am_rattle;

                // Dual vocal formant bandpass filters (~420 Hz & ~1150 Hz sweeping downward)
                let f1 = (490.0 - 165.0 * u) * p;
                let f2 = (1320.0 - 410.0 * u) * p;

                let (_, f1_l, _) = self.svf_l.tick(rasp_l, f1, 3.6, sr);
                let (_, f2_l, _) = self.svf_aux_l.tick(rasp_l, f2, 4.2, sr);
                let (_, f1_r, _) = self.svf_r.tick(rasp_r, f1 * 1.03, 3.6, sr);
                let (_, f2_r, _) = self.svf_aux_r.tick(rasp_r, f2 * 0.97, 4.2, sr);

                let out_l = ((f1_l * 1.35 + f2_l * 0.85 + osc * 0.22) * 1.25).tanh() * roar_env;
                let out_r = ((f1_r * 1.35 + f2_r * 0.85 + osc * 0.22) * 1.25).tanh() * roar_env;
                (out_l, out_r)
            }

            SynthPreset::Gasp => {
                // Sharp startled breath intake (rising bandpass 700 -> 1900 Hz) + tense chest jolt.
                let u_breath = (t / 0.28).clamp(0.0, 1.0);
                let breath_env = if t < 0.30 {
                    smooth_fade_curve((t / 0.045).clamp(0.0, 1.0)) * (-(t - 0.09).max(0.0) / 0.09).exp()
                } else {
                    0.0
                };
                let w = self.rng_l.next_bipolar();
                let pk = self.pink_l.next(w);
                let fc = (700.0 + 1200.0 * u_breath) * p;
                let (_, gasp_bp, _) = self.svf_l.tick(w * 0.65 + pk * 0.35, fc, 3.2, sr);
                let (_, gasp_hi, _) = self.svf_aux_l.tick(w, (2400.0 + 1100.0 * u_breath) * p, 2.2, sr);

                // Subtle tense startle heart transient
                let jolt_f = (44.0 + 48.0 * (-t / 0.028).exp()) * p;
                let pj = Self::advance(&mut self.p0, jolt_f, sr);
                let jolt = (pj * TAU).sin() * (t / 0.004).clamp(0.0, 1.0) * (-t / 0.08).exp() * 0.48;

                let mono = (gasp_bp * 0.95 + gasp_hi * 0.32) * breath_env + jolt;
                (mono, mono)
            }

            SynthPreset::Whoosh => {
                // Bell-shaped camera/motion swoosh sweeping 180 -> 1600 -> 180 Hz.
                let u = (t / dur).clamp(0.0, 1.0);
                let arch = (PI * u).sin();
                let env = arch.powf(1.55);
                let fc = (180.0 + 1420.0 * arch * arch) * p;

                let w_l = self.rng_l.next_bipolar();
                let w_r = self.rng_r.next_bipolar();
                let pk_l = self.pink_l.next(w_l);
                let pk_r = self.pink_r.next(w_r);

                let (_, bp_l, _) = self.svf_l.tick(pk_l * 0.7 + w_l * 0.3, fc * 0.96, 2.5, sr);
                let (_, bp_r, _) = self.svf_r.tick(pk_r * 0.7 + w_r * 0.3, fc * 1.04, 2.5, sr);

                // Subtle built-in stereo sweep L -> R
                let pan_l = (1.0 - u * 0.45).clamp(0.2, 1.0);
                let pan_r = (0.55 + u * 0.45).clamp(0.2, 1.0);
                (bp_l * env * 1.15 * pan_l, bp_r * env * 1.15 * pan_r)
            }

            SynthPreset::Impact => {
                // Heavy cinematic hit: pitch-dropping punch (140 -> 30 Hz) + crisp noise transient.
                let attack = (t / 0.002).clamp(0.0, 1.0);
                let freq = (30.0 + 110.0 * (-t / 0.048).exp()) * p;
                let ph = Self::advance(&mut self.p0, freq, sr);
                let sub_env = attack * (-t / 0.24).exp();
                let punch = ((ph * TAU).sin() * 1.45).tanh() * sub_env * 0.92;

                let w = self.rng_l.next_bipolar();
                let pk = self.pink_l.next(w);
                let snap = w * (-t / 0.018).exp() * attack * 0.60;
                let (debris, _, _) = self.svf_l.tick(pk, (820.0 * (-t / 0.14).exp() + 140.0) * p, 1.1, sr);
                let debris_out = debris * (-t / 0.15).exp() * attack * 0.65;

                let mono = (punch + snap + debris_out).tanh();
                (mono, mono)
            }

            SynthPreset::Chime => {
                // Crystalline FM harmonic bell with shimmering exponential decay.
                let base_f = 783.99 * p; // G5
                let mod_idx = 2.6 * (-t / 0.38).exp();
                let m1 = Self::advance(&mut self.p1, base_f * 2.0, sr);
                let m2 = Self::advance(&mut self.p2, base_f * 2.756, sr);
                let m3 = Self::advance(&mut self.p3, base_f * 5.404, sr);

                let c_l = Self::advance(&mut self.p0, base_f, sr);
                let c_r = Self::advance(&mut self.p4, base_f * 1.0025, sr);

                let mod_sig = (m1 * TAU).sin() * mod_idx + (m2 * TAU).sin() * (mod_idx * 0.35);
                let attack = (t / 0.004).clamp(0.0, 1.0);
                let env_main = attack * (-t / 0.65).exp();
                let env_hi = attack * (-t / 0.28).exp();

                let out_l = (c_l * TAU + mod_sig).sin() * env_main * 0.62
                    + (m2 * TAU).sin() * env_hi * 0.18
                    + (m3 * TAU).sin() * attack * (-t / 0.15).exp() * 0.10;
                let out_r = (c_r * TAU + mod_sig * 0.94).sin() * env_main * 0.62
                    + (m2 * TAU + 0.5).sin() * env_hi * 0.18
                    + (m3 * TAU + 0.8).sin() * attack * (-t / 0.15).exp() * 0.10;
                (out_l, out_r)
            }

            SynthPreset::Laser => {
                // Fast downward FM/sine sci-fi zap.
                let u = (t / dur).clamp(0.0, 1.0);
                let attack = (t / 0.002).clamp(0.0, 1.0);
                let env = attack * (1.0 - u).powf(1.3);
                let freq = (120.0 + 1680.0 * (-t / 0.09).exp()) * p;
                let pm = Self::advance(&mut self.p1, freq * 1.5, sr);
                let pc = Self::advance(&mut self.p0, freq, sr);
                let mod_amt = 1.8 * (1.0 - u);
                let mono = ((pc * TAU + (pm * TAU).sin() * mod_amt).sin() * 1.15).tanh() * env * 0.78;
                (mono, mono)
            }

            SynthPreset::Beep => {
                // Crisp retro/HUD beep.
                let freq = 1046.5 * p; // C6
                let ph = Self::advance(&mut self.p0, freq, sr);
                let a = (t / 0.004).clamp(0.0, 1.0);
                let r = ((dur - t) / 0.012).clamp(0.0, 1.0);
                let env = a * r;
                let sig = (ph * TAU).sin() * 0.82 + (ph * TAU * 2.0).sin() * 0.14 + (ph * TAU * 3.0).sin() * 0.05;
                let mono = sig * env * 0.72;
                (mono, mono)
            }

            SynthPreset::Tone => {
                // Clean musical note: pitch > 20 Hz sets frequency directly, else 440 * pitch.
                let freq = (if raw_pitch > 20.0 {
                    raw_pitch
                } else {
                    440.0 * raw_pitch
                })
                .clamp(20.0, 20_000.0);
                let ph = Self::advance(&mut self.p0, freq, sr);

                let att = 0.015_f32.min(dur * 0.25).max(0.001);
                let dec = 0.060_f32.min(dur * 0.25).max(0.001);
                let rel = 0.120_f32.min(dur * 0.35).max(0.001);
                let sustain = 0.75_f32;
                let rel_start = (dur - rel).max(att + dec);

                let env = if t < att {
                    smooth_fade_curve(t / att)
                } else if t < att + dec {
                    let u = (t - att) / dec;
                    1.0 + (sustain - 1.0) * u
                } else if t < rel_start {
                    sustain
                } else {
                    let u = ((dur - t) / rel).clamp(0.0, 1.0);
                    sustain * smooth_fade_curve(u)
                };

                let mono = (ph * TAU).sin() * env * 0.72;
                (mono, mono)
            }
        }
    }
}

// ============================================================================
// 3. Stereo Mix Rendering & WAV Encoding
// ============================================================================

fn render_synth_track(
    track: &AudioTrack,
    preset_name: &str,
    mix_l: &mut [f32],
    mix_r: &mut [f32],
    scene_dur: f32,
    sample_rate: u32,
) {
    let total_frames = mix_l.len();
    let sr = sample_rate as f32;
    let start_sec = sanitize_non_neg(track.start);
    let start_frame = (start_sec * sr).round() as usize;
    if start_frame >= total_frames {
        return;
    }

    let volume = sanitize_non_neg(track.volume);
    if volume <= 0.0 {
        return;
    }

    let preset = SynthPreset::parse(preset_name);
    let remaining_scene = (scene_dur - start_sec).max(0.0);
    let raw_pitch = sanitize_raw_pitch(track.pitch);
    let pitch_mul = raw_pitch.clamp(0.1, 8.0);

    let span_sec = match track.duration {
        Some(d) => sanitize_non_neg(d),
        None => {
            if track.loop_audio && !preset.is_ambient() {
                remaining_scene
            } else {
                preset.default_duration(remaining_scene)
            }
        }
    };
    if span_sec <= 0.0 {
        return;
    }

    let desired_frames = (span_sec * sr).round() as usize;
    let max_avail = total_frames - start_frame;
    let span_frames = desired_frames.min(max_avail);
    if span_frames == 0 {
        return;
    }
    let effective_span_sec = span_frames as f32 / sr;

    // Proportional fade clamping so fade_in + fade_out never collide abruptly.
    let mut fade_in = sanitize_non_neg(track.fade_in);
    let mut fade_out = sanitize_non_neg(track.fade_out);
    if fade_in + fade_out > effective_span_sec && fade_in + fade_out > 1e-6 {
        let scale = effective_span_sec / (fade_in + fade_out);
        fade_in *= scale;
        fade_out *= scale;
    }

    // Determine cycle duration for looping / repeating presets.
    let (cycle_dur, looping_discrete) = if preset.is_ambient() {
        (effective_span_sec.max(0.02), false)
    } else if preset == SynthPreset::Heartbeat {
        if span_sec > 0.70 || track.loop_audio {
            ((0.85 / pitch_mul).max(0.15), true)
        } else {
            (0.70, false)
        }
    } else if track.loop_audio {
        let base = preset.default_duration(remaining_scene);
        ((base / pitch_mul).max(0.05), true)
    } else {
        (span_sec.max(0.02), false)
    };
    let cycle_frames = ((cycle_dur * sr).round() as usize).max(1);
    let edge_taper = ((0.003 * sr).round() as usize).min(cycle_frames / 4);

    let seed = fnv1a_64(&track.name);
    let mut state = PresetState::new(preset, seed, sr);
    let pan = sanitize_pan(track.pan);

    for i in 0..span_frames {
        let (local_t, cycle_env) = if looping_discrete {
            let cf = i % cycle_frames;
            if i > 0 && cf == 0 {
                state.reset_cycle();
            }
            let taper = if edge_taper > 0 && cf + edge_taper >= cycle_frames {
                (cycle_frames - cf) as f32 / edge_taper as f32
            } else {
                1.0
            };
            (cf as f32 / sr, taper)
        } else {
            (i as f32 / sr, 1.0)
        };

        let (sl, sr_sample) = state.next_sample(local_t, cycle_dur, raw_pitch);

        let track_t = i as f32 / sr;
        let mut env = cycle_env;
        if fade_in > 1e-6 && track_t < fade_in {
            env *= smooth_fade_curve(track_t / fade_in);
        }
        if fade_out > 1e-6 && effective_span_sec - track_t < fade_out {
            env *= smooth_fade_curve((effective_span_sec - track_t) / fade_out);
        }

        let (pl, pr) = apply_stereo_pan(sl, sr_sample, pan);
        let gain = volume * env;
        let dst = start_frame + i;
        mix_l[dst] += pl * gain;
        mix_r[dst] += pr * gain;
    }
}

/// Encodes stereo `f32` buffers as a standard 44-byte RIFF/WAVE 16-bit PCM stereo byte vector.
fn encode_wav_stereo_i16(left: &[f32], right: &[f32], sample_rate: u32) -> Vec<u8> {
    let frames = left.len().min(right.len());
    let data_bytes = (frames as u64).saturating_mul(4).min(u32::MAX as u64) as u32;
    let chunk_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sample_rate.saturating_mul(4);

    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&chunk_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // AudioFormat = PCM
    out.extend_from_slice(&2u16.to_le_bytes()); // Channels = 2 (stereo)
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes()); // BlockAlign = 2 * 2
    out.extend_from_slice(&16u16.to_le_bytes()); // BitsPerSample = 16
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());

    let writable_frames = (data_bytes / 4) as usize;
    for i in 0..writable_frames {
        let l = (left[i] * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
        let r = (right[i] * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
        out.extend_from_slice(&l.to_le_bytes());
        out.extend_from_slice(&r.to_le_bytes());
    }
    out
}

/// Renders all `AudioSource::Synth(_)` tracks in `scene` into a mastered stereo 16-bit PCM WAV.
/// Returns `None` if there are no synth tracks in `scene.audio_tracks`.
pub fn render_synth_mix_wav(scene: &Scene, sample_rate: u32) -> Option<Vec<u8>> {
    let has_synth = scene
        .audio_tracks
        .iter()
        .any(|t| matches!(t.source, AudioSource::Synth(_)));
    if !has_synth {
        return None;
    }

    let sr = if sample_rate == 0 {
        DEFAULT_SAMPLE_RATE
    } else {
        sample_rate
    };
    let scene_dur = if scene.duration.is_finite() {
        scene.duration.max(0.1)
    } else {
        0.1
    };
    let total_frames = ((scene_dur * sr as f32).round() as usize).max(1);

    let mut mix_l = vec![0.0_f32; total_frames];
    let mut mix_r = vec![0.0_f32; total_frames];

    for track in &scene.audio_tracks {
        if let AudioSource::Synth(ref preset_name) = track.source {
            render_synth_track(track, preset_name, &mut mix_l, &mut mix_r, scene_dur, sr);
        }
    }

    // Gentle stereo mastering: DC-blocker highpass + smooth tanh soft limiter at 0.95 headroom.
    let mut dc_l = DcBlocker::new(sr as f32);
    let mut dc_r = DcBlocker::new(sr as f32);
    for i in 0..total_frames {
        mix_l[i] = soft_limit(dc_l.tick(mix_l[i]));
        mix_r[i] = soft_limit(dc_r.tick(mix_r[i]));
    }

    Some(encode_wav_stereo_i16(&mix_l, &mix_r, sr))
}

// ============================================================================
// 4. Temp File Guard & FFmpeg Multi-Track Mixer / Muxer
// ============================================================================

struct TempFileGuard {
    path: PathBuf,
}

impl TempFileGuard {
    fn new(prefix: &str, ext: &str) -> Self {
        let pid = std::process::id();
        let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!("{prefix}_{pid}_{seq}_{nanos}.{ext}"));
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn ensure_parent_dir(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create directory '{}': {e}", parent.display()))?;
        }
    }
    Ok(())
}

/// Exports the full mixed scene audio (synth + file tracks) as a 44.1 kHz stereo 16-bit PCM WAV.
/// Returns `Ok(false)` when `scene.audio_tracks` is empty (or contains no renderable tracks).
pub fn export_scene_audio_wav(scene: &Scene, out_path: &Path) -> Result<bool, String> {
    if scene.audio_tracks.is_empty() {
        return Ok(false);
    }

    let synth_wav = render_synth_mix_wav(scene, DEFAULT_SAMPLE_RATE);
    let file_tracks: Vec<(&AudioTrack, &str)> = scene
        .audio_tracks
        .iter()
        .filter_map(|t| match &t.source {
            AudioSource::File(p) => Some((t, p.as_str())),
            AudioSource::Synth(_) => None,
        })
        .collect();

    // Fast pure-Rust path: only Synth tracks exist (zero FFmpeg dependency).
    if file_tracks.is_empty() {
        let Some(bytes) = synth_wav else {
            return Ok(false);
        };
        ensure_parent_dir(out_path)?;
        fs::write(out_path, bytes)
            .map_err(|e| format!("failed to write synth wav '{}': {e}", out_path.display()))?;
        return Ok(true);
    }

    // Validate active file tracks before launching ffmpeg.
    let active_files: Vec<(&AudioTrack, &str)> = file_tracks
        .into_iter()
        .filter(|(t, _)| {
            let vol = sanitize_non_neg(t.volume);
            let dur_ok = t
                .duration
                .map(|d| d.is_finite() && d > 0.0)
                .unwrap_or(true);
            vol > 0.0 && dur_ok
        })
        .collect();

    if active_files.is_empty() {
        if let Some(bytes) = synth_wav {
            ensure_parent_dir(out_path)?;
            fs::write(out_path, bytes)
                .map_err(|e| format!("failed to write synth wav '{}': {e}", out_path.display()))?;
            return Ok(true);
        }
        return Ok(false);
    }

    for (_, file_path) in &active_files {
        if !Path::new(file_path).exists() {
            return Err(format!("audio file track not found: '{file_path}'"));
        }
    }

    let scene_dur = if scene.duration.is_finite() {
        scene.duration.max(0.1)
    } else {
        0.1
    };

    ensure_parent_dir(out_path)?;

    let temp_synth_guard = if let Some(ref bytes) = synth_wav {
        let guard = TempFileGuard::new("sonhador_synth", "wav");
        fs::write(guard.path(), bytes).map_err(|e| {
            format!(
                "failed to write temp synth wav '{}': {e}",
                guard.path().display()
            )
        })?;
        Some(guard)
    } else {
        None
    };

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-y", "-v", "error"]);

    let mut filter_parts: Vec<String> = Vec::new();
    let mut mix_labels: Vec<String> = Vec::new();
    let mut input_idx = 0usize;

    if let Some(ref guard) = temp_synth_guard {
        cmd.arg("-i").arg(guard.path());
        let label = format!("m{input_idx}");
        filter_parts.push(format!(
            "[{input_idx}:a]aformat=sample_fmts=fltp:sample_rates={DEFAULT_SAMPLE_RATE}:channel_layouts=stereo[{label}]"
        ));
        mix_labels.push(format!("[{label}]"));
        input_idx += 1;
    }

    for (track, file_path) in &active_files {
        cmd.arg("-i").arg(file_path);

        let mut chain: Vec<String> = vec![format!(
            "aformat=sample_fmts=fltp:sample_rates={DEFAULT_SAMPLE_RATE}:channel_layouts=stereo"
        )];

        if track.loop_audio {
            chain.push("aloop=loop=-1:size=2147483647".to_string());
        }

        let start_sec = sanitize_non_neg(track.start);
        let remaining_scene = (scene_dur - start_sec).max(0.01);
        let trim_dur = match track.duration {
            Some(d) => Some(sanitize_non_neg(d).max(0.001)),
            None if track.loop_audio => Some(remaining_scene),
            None => None,
        };

        if let Some(td) = trim_dur {
            chain.push(format!("atrim=0:{td:.4}"));
            chain.push("asetpts=PTS-STARTPTS".to_string());
        }

        let mut fi = sanitize_non_neg(track.fade_in);
        let mut fo = sanitize_non_neg(track.fade_out);
        if let Some(td) = trim_dur {
            if fi + fo > td && fi + fo > 1e-6 {
                let s = td / (fi + fo);
                fi *= s;
                fo *= s;
            }
        }
        if fi > 1e-4 {
            chain.push(format!("afade=t=in:st=0:d={fi:.4}"));
        }
        if fo > 1e-4 {
            if let Some(td) = trim_dur {
                let fade_start = (td - fo).max(0.0);
                chain.push(format!("afade=t=out:st={fade_start:.4}:d={fo:.4}"));
            }
        }

        let vol = sanitize_non_neg(track.volume);
        chain.push(format!("volume={vol:.4}"));

        // Equal-power stereo balance preserving stereo width at center and folding cleanly at hard L/R.
        let p = sanitize_pan(track.pan);
        let (gl, gr) = equal_power_gains(p);
        let stereo_mix = 1.0 - p.abs();
        let ll = gl * (0.5 + 0.5 * stereo_mix);
        let lr = gl * (0.5 - 0.5 * stereo_mix);
        let rl = gr * (0.5 - 0.5 * stereo_mix);
        let rr = gr * (0.5 + 0.5 * stereo_mix);
        chain.push(format!(
            "pan=stereo|c0={ll:.4}*c0+{lr:.4}*c1|c1={rl:.4}*c0+{rr:.4}*c1"
        ));

        let delay_ms = (start_sec * 1000.0).round() as u64;
        if delay_ms > 0 {
            chain.push(format!("adelay={delay_ms}|{delay_ms}"));
        }

        let label = format!("m{input_idx}");
        filter_parts.push(format!("[{input_idx}:a]{}[{label}]", chain.join(",")));
        mix_labels.push(format!("[{label}]"));
        input_idx += 1;
    }

    let mix_count = mix_labels.len();
    filter_parts.push(format!(
        "{}amix=inputs={mix_count}:normalize=0:dropout_transition=0,alimiter=limit={SOFT_LIMIT_HEADROOM}:level=false[outa]",
        mix_labels.join("")
    ));

    let filter_complex = filter_parts.join(";");
    let output = cmd
        .args(["-filter_complex", &filter_complex])
        .args(["-map", "[outa]"])
        .args(["-ar", &DEFAULT_SAMPLE_RATE.to_string()])
        .args(["-ac", "2"])
        .args(["-c:a", "pcm_s16le"])
        .args(["-t", &format!("{scene_dur:.4}")])
        .arg(out_path)
        .output()
        .map_err(|e| format!("failed to execute ffmpeg for audio mixing: {e}"))?;

    drop(temp_synth_guard);

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("ffmpeg audio mix failed: {}", stderr.trim()));
    }

    Ok(true)
}

fn move_or_copy_file(src: &Path, dst: &Path) -> Result<(), String> {
    if src == dst {
        return Ok(());
    }
    ensure_parent_dir(dst)?;
    if fs::rename(src, dst).is_ok() {
        return Ok(());
    }
    fs::copy(src, dst).map_err(|e| {
        format!(
            "failed to copy '{}' to '{}': {e}",
            src.display(),
            dst.display()
        )
    })?;
    let _ = fs::remove_file(src);
    Ok(())
}

/// Muxes mixed scene audio (both Synth and File tracks) onto `video_only_path`, writing to `final_out_path`.
pub fn mux_scene_audio(
    scene: &Scene,
    video_only_path: &Path,
    final_out_path: &Path,
) -> Result<(), String> {
    if scene.audio_tracks.is_empty() {
        return move_or_copy_file(video_only_path, final_out_path);
    }

    let temp_wav = TempFileGuard::new("sonhador_mix", "wav");
    let has_audio = export_scene_audio_wav(scene, temp_wav.path())?;
    if !has_audio {
        return move_or_copy_file(video_only_path, final_out_path);
    }

    ensure_parent_dir(final_out_path)?;

    // Support in-place muxing safely via a temp output path if src == dst.
    let ext = final_out_path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    let in_place = video_only_path == final_out_path;
    let temp_out_guard = if in_place {
        let ext_safe = if ext.is_empty() { "mp4" } else { ext.as_str() };
        Some(TempFileGuard::new("sonhador_muxed", ext_safe))
    } else {
        None
    };
    let mux_target = temp_out_guard
        .as_ref()
        .map(|g| g.path())
        .unwrap_or(final_out_path);

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-y", "-v", "error"])
        .arg("-i")
        .arg(video_only_path)
        .arg("-i")
        .arg(temp_wav.path())
        .args(["-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy"]);

    match ext.as_str() {
        "webm" => {
            cmd.args(["-c:a", "libopus", "-b:a", "160k"]);
        }
        // .mp4 / .mov / .mkv (and fallback)
        _ => {
            cmd.args(["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"]);
        }
    }

    let output = cmd
        .arg("-shortest")
        .arg(mux_target)
        .output()
        .map_err(|e| format!("failed to execute ffmpeg for audio muxing: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("ffmpeg audio mux failed: {}", stderr.trim()));
    }

    if let Some(guard) = temp_out_guard {
        move_or_copy_file(guard.path(), final_out_path)?;
    }

    Ok(())
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synth_track(
        name: &str,
        preset: &str,
        start: f32,
        duration: Option<f32>,
        volume: f32,
        pitch: f32,
        pan: f32,
    ) -> AudioTrack {
        AudioTrack {
            name: name.to_string(),
            source: AudioSource::Synth(preset.to_string()),
            start,
            duration,
            volume,
            pitch,
            pan,
            fade_in: 0.0,
            fade_out: 0.0,
            loop_audio: false,
        }
    }

    fn decode_wav_stereo(bytes: &[u8]) -> (u32, Vec<i16>, Vec<i16>) {
        assert!(bytes.len() >= 44, "wav too short: {}", bytes.len());
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        assert_eq!(&bytes[12..16], b"fmt ");
        assert_eq!(u32::from_le_bytes(bytes[16..20].try_into().unwrap()), 16);
        assert_eq!(u16::from_le_bytes(bytes[20..22].try_into().unwrap()), 1); // PCM
        assert_eq!(u16::from_le_bytes(bytes[22..24].try_into().unwrap()), 2); // stereo
        let sr = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
        assert_eq!(u32::from_le_bytes(bytes[28..32].try_into().unwrap()), sr * 4);
        assert_eq!(u16::from_le_bytes(bytes[32..34].try_into().unwrap()), 4);
        assert_eq!(u16::from_le_bytes(bytes[34..36].try_into().unwrap()), 16);
        assert_eq!(&bytes[36..40], b"data");
        let data_bytes = u32::from_le_bytes(bytes[40..44].try_into().unwrap()) as usize;
        assert_eq!(bytes.len(), 44 + data_bytes);
        assert_eq!(
            u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize,
            36 + data_bytes
        );

        let frames = data_bytes / 4;
        let mut l = Vec::with_capacity(frames);
        let mut r = Vec::with_capacity(frames);
        for i in 0..frames {
            let off = 44 + i * 4;
            l.push(i16::from_le_bytes([bytes[off], bytes[off + 1]]));
            r.push(i16::from_le_bytes([bytes[off + 2], bytes[off + 3]]));
        }
        (sr, l, r)
    }

    fn rms(samples: &[i16]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum: f64 = samples
            .iter()
            .map(|&s| {
                let x = s as f64 / 32767.0;
                x * x
            })
            .sum();
        (sum / samples.len() as f64).sqrt() as f32
    }

    #[test]
    fn returns_none_when_no_synth_tracks() {
        let mut scene = Scene::new();
        scene.duration = 2.0;
        assert!(render_synth_mix_wav(&scene, DEFAULT_SAMPLE_RATE).is_none());

        scene.audio_tracks.push(AudioTrack {
            name: "ext".to_string(),
            source: AudioSource::File("missing.wav".to_string()),
            start: 0.0,
            duration: None,
            volume: 1.0,
            pitch: 1.0,
            pan: 0.0,
            fade_in: 0.0,
            fade_out: 0.0,
            loop_audio: false,
        });
        assert!(render_synth_mix_wav(&scene, DEFAULT_SAMPLE_RATE).is_none());
    }

    #[test]
    fn presets_produce_valid_non_silent_stereo_wav() {
        let presets = [
            "dark_drone",
            "footstep",
            "horror_sting",
            "monster_roar",
            "rain",
            "gasp",
            "wind",
            "heartbeat",
            "whoosh",
            "impact",
            "chime",
            "laser",
            "beep",
            "tone",
        ];

        for preset in presets {
            let mut scene = Scene::new();
            scene.duration = 1.5;
            scene.audio_tracks.push(make_synth_track(
                &format!("track_{preset}"),
                preset,
                0.0,
                None,
                0.9,
                1.0,
                0.0,
            ));

            let wav = render_synth_mix_wav(&scene, DEFAULT_SAMPLE_RATE)
                .expect("synth mix should return Some");
            let expected_frames = (scene.duration * DEFAULT_SAMPLE_RATE as f32).round() as usize;
            assert_eq!(wav.len(), 44 + expected_frames * 4, "preset {preset} length");

            let (sr, l, r) = decode_wav_stereo(&wav);
            assert_eq!(sr, DEFAULT_SAMPLE_RATE);
            assert_eq!(l.len(), expected_frames);
            assert_eq!(r.len(), expected_frames);

            let energy_l = rms(&l);
            let energy_r = rms(&r);
            assert!(energy_l > 0.01, "preset {preset} left channel too quiet: {energy_l}");
            assert!(energy_r > 0.01, "preset {preset} right channel too quiet: {energy_r}");
        }
    }

    #[test]
    fn synthesis_is_deterministic_per_track_name() {
        let mut scene = Scene::new();
        scene.duration = 1.0;
        scene
            .audio_tracks
            .push(make_synth_track("rain_alley", "rain", 0.0, None, 0.8, 1.0, 0.0));
        scene
            .audio_tracks
            .push(make_synth_track("roar_01", "monster_roar", 0.1, None, 0.7, 1.0, 0.0));

        let a = render_synth_mix_wav(&scene, 22_050).unwrap();
        let b = render_synth_mix_wav(&scene, 22_050).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn equal_power_panning_isolates_left_and_right() {
        let mut left_scene = Scene::new();
        left_scene.duration = 0.5;
        left_scene.audio_tracks.push(make_synth_track(
            "left_tone",
            "tone",
            0.0,
            Some(0.4),
            0.8,
            440.0,
            -1.0,
        ));
        let wav_l = render_synth_mix_wav(&left_scene, DEFAULT_SAMPLE_RATE).unwrap();
        let (_, l, r) = decode_wav_stereo(&wav_l);
        assert!(rms(&l) > 0.2);
        assert!(rms(&r) < 1e-4, "right channel should be silent when pan=-1.0, got {}", rms(&r));

        let mut right_scene = Scene::new();
        right_scene.duration = 0.5;
        right_scene.audio_tracks.push(make_synth_track(
            "right_tone",
            "tone",
            0.0,
            Some(0.4),
            0.8,
            440.0,
            1.0,
        ));
        let wav_r = render_synth_mix_wav(&right_scene, DEFAULT_SAMPLE_RATE).unwrap();
        let (_, l, r) = decode_wav_stereo(&wav_r);
        assert!(rms(&r) > 0.2);
        assert!(rms(&l) < 1e-4, "left channel should be silent when pan=1.0, got {}", rms(&l));
    }

    #[test]
    fn soft_limiter_prevents_hard_clipping_and_nan() {
        let mut scene = Scene::new();
        scene.duration = 1.0;
        for i in 0..8 {
            scene.audio_tracks.push(make_synth_track(
                &format!("loud_roar_{i}"),
                "monster_roar",
                0.0,
                Some(1.0),
                5.0,
                1.0 + i as f32 * 0.07,
                0.0,
            ));
            scene.audio_tracks.push(make_synth_track(
                &format!("loud_sting_{i}"),
                "horror_sting",
                0.0,
                Some(1.0),
                5.0,
                1.0,
                0.0,
            ));
        }

        let wav = render_synth_mix_wav(&scene, DEFAULT_SAMPLE_RATE).unwrap();
        let (_, l, r) = decode_wav_stereo(&wav);
        let max_allowed = (SOFT_LIMIT_HEADROOM * 32767.0).round() as i16 + 1;
        let peak_l = l.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
        let peak_r = r.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
        assert!(peak_l > 20_000, "loud mix should approach headroom");
        assert!(
            peak_l <= max_allowed as u16 && peak_r <= max_allowed as u16,
            "samples must remain safely bounded below headroom ({max_allowed}), got L={peak_l}, R={peak_r}"
        );
        assert!(!soft_limit(f32::NAN).is_nan());
        assert!(!soft_limit(f32::INFINITY).is_infinite());
        assert!((soft_limit(1000.0) - SOFT_LIMIT_HEADROOM).abs() < 1e-4);
    }

    #[test]
    fn looping_footstep_repeats_across_duration() {
        let mut scene = Scene::new();
        scene.duration = 1.0;
        let mut step = make_synth_track("steps", "footstep", 0.0, Some(0.95), 0.9, 1.0, 0.0);
        step.loop_audio = true;
        scene.audio_tracks.push(step);

        let wav = render_synth_mix_wav(&scene, DEFAULT_SAMPLE_RATE).unwrap();
        let (sr, l, _) = decode_wav_stereo(&wav);
        // Late window (~0.68s - 0.85s) must contain energy from repeated footsteps (beyond 0.22s single shot)
        let start = (0.68 * sr as f32) as usize;
        let end = (0.85 * sr as f32) as usize;
        assert!(rms(&l[start..end]) > 0.02);
    }

    #[test]
    fn export_synth_only_writes_wav_without_ffmpeg() {
        let mut scene = Scene::new();
        scene.duration = 0.4;
        scene.audio_tracks.push(make_synth_track(
            "cue",
            "chime",
            0.0,
            None,
            0.8,
            1.0,
            0.0,
        ));

        let temp = TempFileGuard::new("sonhador_test_export", "wav");
        let wrote = export_scene_audio_wav(&scene, temp.path()).expect("export should succeed");
        assert!(wrote);
        let bytes = fs::read(temp.path()).expect("exported wav should exist");
        let (sr, l, r) = decode_wav_stereo(&bytes);
        assert_eq!(sr, DEFAULT_SAMPLE_RATE);
        assert!(rms(&l) > 0.01 && rms(&r) > 0.01);

        let empty = Scene::new();
        let temp_empty = TempFileGuard::new("sonhador_test_empty", "wav");
        assert!(!export_scene_audio_wav(&empty, temp_empty.path()).unwrap());
    }
}
