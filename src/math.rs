use glam::{Mat4, Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::f32::consts::PI;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn empty() -> Self {
        Self {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
        }
    }

    pub fn from_points<'a>(pts: impl IntoIterator<Item = Vec3>) -> Self {
        let mut b = Self::empty();
        for p in pts {
            b.expand(p);
        }
        b
    }

    pub fn expand(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    pub fn merge(&mut self, other: Aabb) {
        if other.is_valid() {
            self.min = self.min.min(other.min);
            self.max = self.max.max(other.max);
        }
    }

    pub fn is_valid(&self) -> bool {
        self.min.x <= self.max.x && self.min.y <= self.max.y && self.min.z <= self.max.z
    }

    pub fn size(&self) -> Vec3 {
        if !self.is_valid() {
            Vec3::ZERO
        } else {
            self.max - self.min
        }
    }

    pub fn center(&self) -> Vec3 {
        if !self.is_valid() {
            Vec3::ZERO
        } else {
            (self.min + self.max) * 0.5
        }
    }

    pub fn transformed(&self, m: Mat4) -> Self {
        if !self.is_valid() {
            return Self::empty();
        }
        let corners = [
            Vec3::new(self.min.x, self.min.y, self.min.z),
            Vec3::new(self.max.x, self.min.y, self.min.z),
            Vec3::new(self.min.x, self.max.y, self.min.z),
            Vec3::new(self.max.x, self.max.y, self.min.z),
            Vec3::new(self.min.x, self.min.y, self.max.z),
            Vec3::new(self.max.x, self.min.y, self.max.z),
            Vec3::new(self.min.x, self.max.y, self.max.z),
            Vec3::new(self.max.x, self.max.y, self.max.z),
        ];
        let mut out = Self::empty();
        for c in corners {
            out.expand(m.transform_point3(c));
        }
        out
    }

    /// Signed distance gap between two AABBs:
    /// < 0 means overlapping (penetration depth), 0 means touching, > 0 means separated.
    pub fn signed_gap(&self, other: &Aabb) -> f32 {
        if !self.is_valid() || !other.is_valid() {
            return f32::INFINITY;
        }
        let dx = (self.min.x - other.max.x).max(other.min.x - self.max.x);
        let dy = (self.min.y - other.max.y).max(other.min.y - self.max.y);
        let dz = (self.min.z - other.max.z).max(other.min.z - self.max.z);
        let outside = Vec3::new(dx.max(0.0), dy.max(0.0), dz.max(0.0)).length();
        let inside = dx.max(dy).max(dz).min(0.0);
        outside + inside
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Transform {
    pub position: Vec3,
    /// Rotation in degrees (Euler XYZ) for human & AI readability.
    pub rotation_deg: Vec3,
    pub scale: Vec3,
    pub pivot: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation_deg: Vec3::ZERO,
            scale: Vec3::ONE,
            pivot: Vec3::ZERO,
        }
    }
}

impl Transform {
    pub fn quat(&self) -> Quat {
        euler_deg_to_quat(self.rotation_deg)
    }

    pub fn matrix(&self) -> Mat4 {
        let t_pos = Mat4::from_translation(self.position);
        let t_piv = Mat4::from_translation(self.pivot);
        let t_neg_piv = Mat4::from_translation(-self.pivot);
        let r = Mat4::from_quat(self.quat());
        let s = Mat4::from_scale(self.scale);
        t_pos * t_piv * r * s * t_neg_piv
    }
}

pub fn euler_deg_to_quat(deg: Vec3) -> Quat {
    let rad = deg * (PI / 180.0);
    Quat::from_euler(glam::EulerRot::YXZ, rad.y, rad.x, rad.z)
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub enum Easing {
    Linear,
    Step,
    EaseIn,
    EaseOut,
    EaseInOut,
    CubicBezier(f32, f32, f32, f32),
    Spring,
    Bounce,
    Elastic,
}

impl Default for Easing {
    fn default() -> Self {
        Self::EaseInOut
    }
}

impl Easing {
    pub fn eval(self, t_raw: f32) -> f32 {
        let t = t_raw.clamp(0.0, 1.0);
        match self {
            Easing::Linear => t,
            Easing::Step => {
                if t >= 1.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Easing::EaseIn => t * t * t,
            Easing::EaseOut => {
                let u = 1.0 - t;
                1.0 - u * u * u
            }
            Easing::EaseInOut => {
                if t < 0.5 {
                    4.0 * t * t * t
                } else {
                    1.0 - (-2.0 * t + 2.0).powi(3) * 0.5
                }
            }
            Easing::CubicBezier(x1, y1, x2, y2) => eval_cubic_bezier(t, x1, y1, x2, y2),
            Easing::Spring => {
                // Critically under-damped spring overshoot
                if t == 0.0 || t == 1.0 {
                    t
                } else {
                    1.0 - (-6.5 * t).exp() * (t * 14.0).cos()
                }
            }
            Easing::Bounce => ease_out_bounce(t),
            Easing::Elastic => {
                if t == 0.0 || t == 1.0 {
                    t
                } else {
                    let c4 = (2.0 * PI) / 3.0;
                    2.0_f32.powf(-10.0 * t) * ((t * 10.0 - 0.75) * c4).sin() + 1.0
                }
            }
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_lowercase().as_str() {
            "linear" => Some(Self::Linear),
            "step" | "hold" => Some(Self::Step),
            "ease_in" | "easein" | "in" => Some(Self::EaseIn),
            "ease_out" | "easeout" | "out" => Some(Self::EaseOut),
            "ease_in_out" | "easeinout" | "smooth" | "ease" => Some(Self::EaseInOut),
            "spring" | "overshoot" => Some(Self::Spring),
            "bounce" => Some(Self::Bounce),
            "elastic" => Some(Self::Elastic),
            _ => None,
        }
    }
}

fn ease_out_bounce(mut x: f32) -> f32 {
    let n1 = 7.5625;
    let d1 = 2.75;
    if x < 1.0 / d1 {
        n1 * x * x
    } else if x < 2.0 / d1 {
        x -= 1.5 / d1;
        n1 * x * x + 0.75
    } else if x < 2.5 / d1 {
        x -= 2.25 / d1;
        n1 * x * x + 0.9375
    } else {
        x -= 2.625 / d1;
        n1 * x * x + 0.984375
    }
}

fn eval_cubic_bezier(x: f32, x1: f32, y1: f32, x2: f32, y2: f32) -> f32 {
    let mut u = x;
    for _ in 0..8 {
        let bx = sample_bezier(u, x1, x2) - x;
        let dx = sample_bezier_deriv(u, x1, x2);
        if dx.abs() < 1e-6 {
            break;
        }
        u = (u - bx / dx).clamp(0.0, 1.0);
    }
    sample_bezier(u, y1, y2)
}

fn sample_bezier(u: f32, p1: f32, p2: f32) -> f32 {
    let inv = 1.0 - u;
    3.0 * inv * inv * u * p1 + 3.0 * inv * u * u * p2 + u * u * u
}

fn sample_bezier_deriv(u: f32, p1: f32, p2: f32) -> f32 {
    let inv = 1.0 - u;
    3.0 * inv * inv * p1 + 6.0 * inv * u * (p2 - p1) + 3.0 * u * u * (1.0 - p2)
}

/// Evaluates a smooth Catmull-Rom spline through 3D control points for t in [0, 1].
pub fn eval_catmull_rom(points: &[Vec3], t: f32, closed: bool) -> (Vec3, Vec3) {
    if points.is_empty() {
        return (Vec3::ZERO, Vec3::Z);
    }
    if points.len() == 1 {
        return (points[0], Vec3::Z);
    }
    let n = points.len();
    let seg_count = if closed { n } else { n - 1 };
    let scaled = t.clamp(0.0, 1.0) * seg_count as f32;
    let seg = (scaled.floor() as usize).min(seg_count - 1);
    let u = scaled - seg as f32;

    let get_pt = |idx: isize| -> Vec3 {
        if closed {
            let m = ((idx % n as isize) + n as isize) as usize % n;
            points[m]
        } else {
            points[idx.clamp(0, (n - 1) as isize) as usize]
        }
    };

    let p0 = get_pt(seg as isize - 1);
    let p1 = get_pt(seg as isize);
    let p2 = get_pt(seg as isize + 1);
    let p3 = get_pt(seg as isize + 2);

    let u2 = u * u;
    let u3 = u2 * u;

    let pos = 0.5
        * ((2.0 * p1)
            + (-p0 + p2) * u
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3);

    let deriv = 0.5
        * ((-p0 + p2)
            + (4.0 * p0 - 10.0 * p1 + 8.0 * p2 - 2.0 * p3) * u
            + (-3.0 * p0 + 9.0 * p1 - 9.0 * p2 + 3.0 * p3) * u2);

    let tangent = if deriv.length_squared() > 1e-8 {
        deriv.normalize()
    } else {
        (p2 - p1).normalize_or_zero()
    };
    (pos, tangent)
}

/// Deterministic fast 3D value noise in [-1, 1] for procedural geometry & textures.
pub fn value_noise3(p: Vec3, seed: u32) -> f32 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * (Vec3::splat(3.0) - 2.0 * f);

    let hash = |x: i32, y: i32, z: i32| -> f32 {
        let mut h = (x as u32)
            .wrapping_mul(374761393)
            .wrapping_add((y as u32).wrapping_mul(668265263))
            .wrapping_add((z as u32).wrapping_mul(2147483647))
            .wrapping_add(seed.wrapping_mul(1597334677));
        h = (h ^ (h >> 13)).wrapping_mul(1274126177);
        h ^= h >> 16;
        (h as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    let ix = i.x as i32;
    let iy = i.y as i32;
    let iz = i.z as i32;

    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;

    let c000 = hash(ix, iy, iz);
    let c100 = hash(ix + 1, iy, iz);
    let c010 = hash(ix, iy + 1, iz);
    let c110 = hash(ix + 1, iy + 1, iz);
    let c001 = hash(ix, iy, iz + 1);
    let c101 = hash(ix + 1, iy, iz + 1);
    let c011 = hash(ix, iy + 1, iz + 1);
    let c111 = hash(ix + 1, iy + 1, iz + 1);

    let x00 = lerp(c000, c100, u.x);
    let x10 = lerp(c010, c110, u.x);
    let x01 = lerp(c001, c101, u.x);
    let x11 = lerp(c011, c111, u.x);
    let y0 = lerp(x00, x10, u.y);
    let y1 = lerp(x01, x11, u.y);
    lerp(y0, y1, u.z)
}

pub fn fbm3(p: Vec3, seed: u32, octaves: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    for o in 0..octaves {
        sum += amp * value_noise3(p * freq, seed.wrapping_add(o * 97));
        freq *= 2.02;
        amp *= 0.5;
    }
    sum
}

pub fn point_in_poly_2d(p: Vec2, poly: &[Vec2]) -> bool {
    let mut inside = false;
    let n = poly.len();
    let mut j = n.saturating_sub(1);
    for i in 0..n {
        let pi = poly[i];
        let pj = poly[j];
        if ((pi.y > p.y) != (pj.y > p.y))
            && (p.x < (pj.x - pi.x) * (p.y - pi.y) / (pj.y - pi.y + 1e-12) + pi.x)
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}
