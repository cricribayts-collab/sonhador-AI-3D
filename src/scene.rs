use crate::math::{euler_deg_to_quat, eval_catmull_rom, Aabb, Easing, Transform};
use crate::mesh::{Material, Mesh, MeshStats, ProceduralPattern};
use glam::{Mat3, Mat4, Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f32::consts::TAU;

// ============================================================================
// 1. Animation & Motion Types
// ============================================================================

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub enum LoopMode {
    Once,
    Loop,
    PingPong,
}

impl Default for LoopMode {
    fn default() -> Self {
        Self::Once
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Keyframe<T> {
    pub time: f32,
    pub value: T,
    pub easing: Easing,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct NodeAnimation {
    pub loop_mode: LoopMode,
    pub pos: Vec<Keyframe<Vec3>>,
    pub rot_deg: Vec<Keyframe<Vec3>>,
    pub scale: Vec<Keyframe<Vec3>>,
    pub color: Vec<Keyframe<[f32; 3]>>,
    pub emissive: Vec<Keyframe<[f32; 3]>>,
    pub opacity: Vec<Keyframe<f32>>,
    #[serde(default)]
    pub visible_keys: Vec<Keyframe<f32>>,
    pub morphs: HashMap<String, Vec<Keyframe<f32>>>,
    pub modifiers: Vec<MotionModifier>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum MotionModifier {
    Spin {
        axis: Vec3,
        deg_per_sec: f32,
    },
    Orbit {
        center: Vec3,
        radius: f32,
        deg_per_sec: f32,
        phase_deg: f32,
        axis: Vec3,
    },
    Oscillate {
        /// Property to modulate: "pos", "rot", or "scale".
        prop: String,
        axis: Vec3,
        amplitude: f32,
        freq_hz: f32,
        phase_deg: f32,
    },
    FollowPath {
        points: Vec<Vec3>,
        duration: f32,
        closed: bool,
        orient: bool,
    },
    LookAt {
        target: String,
    },
    /// Deterministic substepped physics bounce against `floor_y`.
    BouncePhysics {
        gravity: f32,
        restitution: f32,
        floor_y: f32,
        initial_vel: Vec3,
    },
}

fn remap_time(t: f32, start: f32, end: f32, loop_mode: LoopMode) -> f32 {
    let span = end - start;
    if span <= 1e-6 {
        return start;
    }
    match loop_mode {
        LoopMode::Once => t.clamp(start, end),
        LoopMode::Loop => start + (t - start).rem_euclid(span),
        LoopMode::PingPong => {
            let cycle = (t - start).rem_euclid(2.0 * span);
            if cycle <= span {
                start + cycle
            } else {
                start + (2.0 * span - cycle)
            }
        }
    }
}

/// Evaluates the active segment `(k0, k1, eased_u)` for a slice of keyframes.
/// Handles unsorted keyframe slices without allocating in the already-sorted fast path.
fn sample_segment<T>(keys: &[Keyframe<T>], t: f32, loop_mode: LoopMode) -> (usize, usize, f32) {
    let n = keys.len();
    debug_assert!(n >= 2);

    let sorted = keys.windows(2).all(|w| w[0].time <= w[1].time);
    if sorted {
        let start = keys[0].time;
        let end = keys[n - 1].time;
        let te = remap_time(t, start, end, loop_mode);
        if te <= start {
            return (0, 0, 0.0);
        }
        if te >= end {
            return (n - 1, n - 1, 0.0);
        }
        for i in 0..(n - 1) {
            let t0 = keys[i].time;
            let t1 = keys[i + 1].time;
            if te >= t0 && te <= t1 {
                let dt = t1 - t0;
                if dt <= 1e-6 {
                    return (i + 1, i + 1, 0.0);
                }
                if keys[i].easing == Easing::Step {
                    return if te >= t1 {
                        (i + 1, i + 1, 0.0)
                    } else {
                        (i, i, 0.0)
                    };
                }
                let u = ((te - t0) / dt).clamp(0.0, 1.0);
                // Outgoing interpolation stored on k0 (Blender/CSS/glTF convention).
                let w = keys[i].easing.eval(u);
                return (i, i + 1, w);
            }
        }
        (n - 1, n - 1, 0.0)
    } else {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| keys[a].time.total_cmp(&keys[b].time));
        let start = keys[order[0]].time;
        let end = keys[order[n - 1]].time;
        let te = remap_time(t, start, end, loop_mode);
        if te <= start {
            return (order[0], order[0], 0.0);
        }
        if te >= end {
            return (order[n - 1], order[n - 1], 0.0);
        }
        for i in 0..(n - 1) {
            let i0 = order[i];
            let i1 = order[i + 1];
            let t0 = keys[i0].time;
            let t1 = keys[i1].time;
            if te >= t0 && te <= t1 {
                let dt = t1 - t0;
                if dt <= 1e-6 {
                    return (i1, i1, 0.0);
                }
                if keys[i0].easing == Easing::Step {
                    return if te >= t1 {
                        (i1, i1, 0.0)
                    } else {
                        (i0, i0, 0.0)
                    };
                }
                let u = ((te - t0) / dt).clamp(0.0, 1.0);
                let w = keys[i0].easing.eval(u);
                return (i0, i1, w);
            }
        }
        (order[n - 1], order[n - 1], 0.0)
    }
}

pub fn sample_track_vec3(
    keys: &[Keyframe<Vec3>],
    t: f32,
    default: Vec3,
    loop_mode: LoopMode,
) -> Vec3 {
    match keys.len() {
        0 => default,
        1 => keys[0].value,
        _ => {
            let (i0, i1, w) = sample_segment(keys, t, loop_mode);
            if i0 == i1 {
                keys[i0].value
            } else {
                keys[i0].value.lerp(keys[i1].value, w)
            }
        }
    }
}

pub fn sample_track_f32(
    keys: &[Keyframe<f32>],
    t: f32,
    default: f32,
    loop_mode: LoopMode,
) -> f32 {
    match keys.len() {
        0 => default,
        1 => keys[0].value,
        _ => {
            let (i0, i1, w) = sample_segment(keys, t, loop_mode);
            if i0 == i1 {
                keys[i0].value
            } else {
                let a = keys[i0].value;
                let b = keys[i1].value;
                a + (b - a) * w
            }
        }
    }
}

pub fn sample_track_quat(
    rot_keys: &[Keyframe<Vec3>],
    t: f32,
    default_deg: Vec3,
    loop_mode: LoopMode,
) -> Quat {
    match rot_keys.len() {
        0 => euler_deg_to_quat(default_deg).normalize(),
        1 => euler_deg_to_quat(rot_keys[0].value).normalize(),
        _ => {
            let (i0, i1, w) = sample_segment(rot_keys, t, loop_mode);
            if i0 == i1 {
                euler_deg_to_quat(rot_keys[i0].value).normalize()
            } else {
                let q0 = euler_deg_to_quat(rot_keys[i0].value).normalize();
                let mut q1 = euler_deg_to_quat(rot_keys[i1].value).normalize();
                if q0.dot(q1) < 0.0 {
                    q1 = -q1;
                }
                q0.slerp(q1, w).normalize()
            }
        }
    }
}

fn sample_track_rgb(
    keys: &[Keyframe<[f32; 3]>],
    t: f32,
    default: [f32; 3],
    loop_mode: LoopMode,
) -> [f32; 3] {
    match keys.len() {
        0 => default,
        1 => keys[0].value,
        _ => {
            let (i0, i1, w) = sample_segment(keys, t, loop_mode);
            if i0 == i1 {
                keys[i0].value
            } else {
                let a = Vec3::from(keys[i0].value);
                let b = Vec3::from(keys[i1].value);
                a.lerp(b, w).to_array()
            }
        }
    }
}

fn look_rotation(forward: Vec3, up_hint: Vec3) -> Quat {
    let f = forward.normalize_or_zero();
    if f.length_squared() < 1e-8 {
        return Quat::IDENTITY;
    }
    let hint = up_hint.normalize_or_zero();
    let up = if hint.length_squared() < 1e-8 || f.dot(hint).abs() > 0.999 {
        if f.y.abs() < 0.9 {
            Vec3::Y
        } else {
            Vec3::Z
        }
    } else {
        hint
    };
    let right = up.cross(f).normalize_or_zero();
    let true_up = f.cross(right).normalize_or_zero();
    Quat::from_mat3(&Mat3::from_cols(right, true_up, f)).normalize()
}

fn simulate_bounce_physics(
    initial_pos: Vec3,
    initial_vel: Vec3,
    gravity: f32,
    restitution: f32,
    floor_y: f32,
    t: f32,
) -> Vec3 {
    let t_sim = t.max(0.0);
    if t_sim <= 0.0 {
        return initial_pos;
    }
    // Accept both positive (9.81) and negative (-9.81) gravity as downward pull.
    let g = -gravity.abs();
    let e = restitution.clamp(0.0, 1.0);
    let mut pos = initial_pos;
    let mut vel = initial_vel;

    const FIXED_DT: f32 = 1.0 / 240.0;
    const MAX_STEPS: usize = 24_000;
    let raw_steps = (t_sim / FIXED_DT).floor() as usize;
    let steps = raw_steps.min(MAX_STEPS);
    let dt = if raw_steps > MAX_STEPS {
        t_sim / MAX_STEPS as f32
    } else {
        FIXED_DT
    };

    let mut step_once = |h: f32| {
        vel.y += g * h;
        pos += vel * h;
        if pos.y < floor_y {
            let pen = floor_y - pos.y;
            pos.y = floor_y + pen * e;
            if vel.y < 0.0 {
                vel.y = -vel.y * e;
            }
            if vel.y.abs() < 0.05 && (pos.y - floor_y).abs() < 1e-3 && g < 0.0 {
                vel.y = 0.0;
                pos.y = floor_y;
            }
        }
    };

    for _ in 0..steps {
        step_once(dt);
    }
    if raw_steps <= MAX_STEPS {
        let rem = t_sim - steps as f32 * FIXED_DT;
        if rem > 1e-6 {
            step_once(rem);
        }
    }
    pos
}

/// Evaluates local TRS and records any `LookAt` target requested for the second pass.
fn eval_anim_trs(
    base_pos: Vec3,
    base_rot_deg: Vec3,
    base_scale: Vec3,
    anim: &NodeAnimation,
    t: f32,
) -> (Vec3, Quat, Vec3, Option<String>) {
    let lm = anim.loop_mode;
    let mut pos = sample_track_vec3(&anim.pos, t, base_pos, lm);
    let mut rot = sample_track_quat(&anim.rot_deg, t, base_rot_deg, lm);
    let mut scale = sample_track_vec3(&anim.scale, t, base_scale, lm);
    let mut look_at_target = None;

    for m in &anim.modifiers {
        match m {
            MotionModifier::Spin { axis, deg_per_sec } => {
                let ax = axis.normalize_or_zero();
                if ax.length_squared() > 1e-8 {
                    let angle = (deg_per_sec * t).to_radians();
                    rot = (rot * Quat::from_axis_angle(ax, angle)).normalize();
                }
            }
            MotionModifier::Orbit {
                center,
                radius,
                deg_per_sec,
                phase_deg,
                axis,
            } => {
                let ax = if axis.length_squared() > 1e-8 {
                    axis.normalize()
                } else {
                    Vec3::Y
                };
                let ref_v = if ax.cross(Vec3::X).length_squared() > 1e-4 {
                    Vec3::X
                } else {
                    Vec3::Z
                };
                let start_dir = (ref_v - ax * ref_v.dot(ax)).normalize();
                let angle = (phase_deg + deg_per_sec * t).to_radians();
                pos = *center + Quat::from_axis_angle(ax, angle) * (start_dir * *radius);
            }
            MotionModifier::Oscillate {
                prop,
                axis,
                amplitude,
                freq_hz,
                phase_deg,
            } => {
                let wave = (t * freq_hz * TAU + phase_deg.to_radians()).sin() * *amplitude;
                match prop.to_lowercase().as_str() {
                    "pos" | "position" | "translate" => {
                        let ax = if axis.length_squared() > 1e-8 {
                            axis.normalize()
                        } else {
                            Vec3::Y
                        };
                        pos += ax * wave;
                    }
                    "rot" | "rotation" | "rot_deg" => {
                        let ax = if axis.length_squared() > 1e-8 {
                            axis.normalize()
                        } else {
                            Vec3::Y
                        };
                        rot = (rot * Quat::from_axis_angle(ax, wave.to_radians())).normalize();
                    }
                    "scale" => {
                        scale = (scale + *axis * wave).max(Vec3::splat(1e-4));
                    }
                    _ => {}
                }
            }
            MotionModifier::FollowPath {
                points,
                duration,
                closed,
                orient,
            } => {
                if points.len() >= 2 {
                    let dur = duration.max(1e-4);
                    let u = if *closed {
                        (t / dur).rem_euclid(1.0)
                    } else {
                        match lm {
                            LoopMode::Once => (t / dur).clamp(0.0, 1.0),
                            LoopMode::Loop => (t / dur).rem_euclid(1.0),
                            LoopMode::PingPong => {
                                let c = (t / dur).rem_euclid(2.0);
                                if c <= 1.0 {
                                    c
                                } else {
                                    2.0 - c
                                }
                            }
                        }
                    };
                    let (p, tangent) = eval_catmull_rom(points, u, *closed);
                    pos = p;
                    if *orient && tangent.length_squared() > 1e-6 {
                        rot = look_rotation(tangent, Vec3::Y);
                    }
                }
            }
            MotionModifier::LookAt { target } => {
                look_at_target = Some(target.clone());
            }
            MotionModifier::BouncePhysics {
                gravity,
                restitution,
                floor_y,
                initial_vel,
            } => {
                let start_pos = sample_track_vec3(&anim.pos, 0.0, base_pos, lm);
                pos = simulate_bounce_physics(
                    start_pos,
                    *initial_vel,
                    *gravity,
                    *restitution,
                    *floor_y,
                    t,
                );
            }
        }
    }

    (pos, rot, scale, look_at_target)
}

fn compose_pivot_matrix(pos: Vec3, rot: Quat, scale: Vec3, pivot: Vec3) -> Mat4 {
    Mat4::from_translation(pos)
        * Mat4::from_translation(pivot)
        * Mat4::from_quat(rot)
        * Mat4::from_scale(scale)
        * Mat4::from_translation(-pivot)
}

/// Computes a cycle-safe topological ordering (parents before children).
fn topological_order(parent_indices: &[Option<usize>]) -> Vec<usize> {
    fn visit(
        i: usize,
        parents: &[Option<usize>],
        state: &mut [u8],
        out: &mut Vec<usize>,
    ) {
        if state[i] != 0 {
            return;
        }
        state[i] = 1; // visiting
        if let Some(p) = parents[i] {
            if state[p] == 0 {
                visit(p, parents, state, out);
            }
        }
        state[i] = 2; // visited
        out.push(i);
    }

    let n = parent_indices.len();
    let mut state = vec![0u8; n];
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        if state[i] == 0 {
            visit(i, parent_indices, &mut state, &mut out);
        }
    }
    out
}

// ============================================================================
// 2. Rigging & Armature (FK + 2-Bone Analytic IK)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Bone {
    pub name: String,
    pub parent: Option<String>,
    pub rest_pos: Vec3,
    pub rest_rot_deg: Vec3,
    pub length: f32,
    pub anim: NodeAnimation,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IkConstraint {
    /// The 2nd bone in the 2-bone chain; its parent is the 1st bone.
    pub end_bone: String,
    pub target_node: Option<String>,
    pub target_pos: Vec3,
    pub target_track: Vec<Keyframe<Vec3>>,
    /// Pole direction vector controlling the bend plane of the 2-bone chain.
    pub pole: Vec3,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Armature {
    pub name: String,
    pub bones: Vec<Bone>,
    pub ik_constraints: Vec<IkConstraint>,
}

impl Armature {
    fn build_hierarchy(&self) -> (Vec<Option<usize>>, Vec<usize>, HashMap<&str, usize>) {
        let index_by_name: HashMap<&str, usize> = self
            .bones
            .iter()
            .enumerate()
            .map(|(i, b)| (b.name.as_str(), i))
            .collect();
        let parent_indices: Vec<Option<usize>> = self
            .bones
            .iter()
            .map(|b| {
                b.parent
                    .as_deref()
                    .and_then(|pname| index_by_name.get(pname).copied())
            })
            .collect();
        let order = topological_order(&parent_indices);
        (parent_indices, order, index_by_name)
    }

    fn compute_bind_world(&self, parent_indices: &[Option<usize>], order: &[usize]) -> Vec<Mat4> {
        let mut bind_world = vec![Mat4::IDENTITY; self.bones.len()];
        for &i in order {
            let b = &self.bones[i];
            let local = Mat4::from_rotation_translation(
                euler_deg_to_quat(b.rest_rot_deg).normalize(),
                b.rest_pos,
            );
            bind_world[i] = match parent_indices[i] {
                Some(p) => bind_world[p] * local,
                None => local,
            };
        }
        bind_world
    }

    /// Computes `(bone_world_mats, skin_delta_mats)` at time `t`, where
    /// `skin_delta_mats[i] = bone_world_mats[i] * inv_bind_pose[i]`.
    /// Solves any attached 2-bone analytic IK constraints after FK evaluation.
    pub fn compute_skin_matrices(
        &self,
        t: f32,
        node_world_positions: &HashMap<String, Vec3>,
    ) -> (Vec<Mat4>, Vec<Mat4>) {
        let n = self.bones.len();
        if n == 0 {
            return (Vec::new(), Vec::new());
        }

        let (parent_indices, order, index_by_name) = self.build_hierarchy();
        let bind_world = self.compute_bind_world(&parent_indices, &order);
        let inv_bind: Vec<Mat4> = bind_world.iter().map(|m| m.inverse()).collect();

        // FK pass
        let mut pose_local = vec![Mat4::IDENTITY; n];
        let mut pose_world = vec![Mat4::IDENTITY; n];
        for &i in &order {
            let b = &self.bones[i];
            let (pos, rot, scale, _) =
                eval_anim_trs(b.rest_pos, b.rest_rot_deg, Vec3::ONE, &b.anim, t);
            pose_local[i] = Mat4::from_scale_rotation_translation(scale, rot, pos);
            pose_world[i] = match parent_indices[i] {
                Some(p) => pose_world[p] * pose_local[i],
                None => pose_local[i],
            };
        }

        // Analytic 2-Bone IK pass
        for ik in &self.ik_constraints {
            let Some(&b2_idx) = index_by_name.get(ik.end_bone.as_str()) else {
                continue;
            };
            let Some(b1_idx) = parent_indices[b2_idx] else {
                continue;
            };

            let target = ik
                .target_node
                .as_deref()
                .and_then(|name| node_world_positions.get(name).copied())
                .unwrap_or_else(|| {
                    sample_track_vec3(&ik.target_track, t, ik.target_pos, LoopMode::Once)
                });

            let a_pos = pose_world[b1_idx].transform_point3(Vec3::ZERO);
            let b_cur = pose_world[b2_idx].transform_point3(Vec3::ZERO);
            let l1_vec = b_cur - a_pos;
            let l1 = if l1_vec.length() > 1e-4 {
                l1_vec.length()
            } else {
                self.bones[b1_idx].length.max(1e-4)
            };
            let l2 = self.bones[b2_idx].length.max(1e-4);

            let to_target = target - a_pos;
            let raw_dist = to_target.length();
            let dir = if raw_dist > 1e-6 {
                to_target / raw_dist
            } else {
                Vec3::Y
            };
            let min_reach = (l1 - l2).abs() + 1e-4;
            let max_reach = (l1 + l2 - 1e-4).max(min_reach);
            let d = raw_dist.clamp(min_reach, max_reach);

            // Project pole vector perpendicular to the target direction.
            let pole_raw = if ik.pole.length_squared() > 1e-8 {
                ik.pole.normalize()
            } else {
                Vec3::Z
            };
            let mut pole_ortho = pole_raw - dir * pole_raw.dot(dir);
            if pole_ortho.length_squared() < 1e-6 {
                let fallback = if dir.x.abs() < 0.9 { Vec3::X } else { Vec3::Z };
                pole_ortho = fallback - dir * fallback.dot(dir);
            }
            pole_ortho = pole_ortho.normalize_or_zero();

            // Law of cosines for triangle (A, B, C).
            let cos_angle = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)).clamp(-1.0, 1.0);
            let sin_angle = (1.0 - cos_angle * cos_angle).max(0.0).sqrt();
            let b_pos = a_pos + dir * (l1 * cos_angle) + pole_ortho * (l1 * sin_angle);
            let c_pos = a_pos + dir * d;

            // Rotate bone 1 minimally so its segment aligns with (b_pos - a_pos).
            let (s1, r1_cur, t1_cur) = pose_world[b1_idx].to_scale_rotation_translation();
            let cur_b1_dir = if l1_vec.length_squared() > 1e-8 {
                l1_vec.normalize()
            } else {
                (r1_cur * Vec3::Y).normalize_or_zero()
            };
            let new_b1_dir = (b_pos - a_pos).normalize_or_zero();
            if cur_b1_dir.length_squared() > 1e-8 && new_b1_dir.length_squared() > 1e-8 {
                let delta_r1 = Quat::from_rotation_arc(cur_b1_dir, new_b1_dir);
                let r1_new = (delta_r1 * r1_cur).normalize();
                pose_world[b1_idx] = Mat4::from_scale_rotation_translation(s1, r1_new, t1_cur);
            }

            // Recompute joint B world transform and rotate bone 2 minimally to reach c_pos.
            let b2_fk = pose_world[b1_idx] * pose_local[b2_idx];
            let (s2, r2_cur, t2_new) = b2_fk.to_scale_rotation_translation();
            let cur_b2_dir = (r2_cur * Vec3::Y).normalize_or_zero();
            let new_b2_dir = (c_pos - t2_new).normalize_or_zero();
            if cur_b2_dir.length_squared() > 1e-8 && new_b2_dir.length_squared() > 1e-8 {
                let delta_r2 = Quat::from_rotation_arc(cur_b2_dir, new_b2_dir);
                let r2_new = (delta_r2 * r2_cur).normalize();
                pose_world[b2_idx] = Mat4::from_scale_rotation_translation(s2, r2_new, t2_new);
            } else {
                pose_world[b2_idx] = b2_fk;
            }

            // Re-propagate descendants of the solved IK chain.
            let mut dirty = vec![false; n];
            dirty[b1_idx] = true;
            dirty[b2_idx] = true;
            for &k in &order {
                if k == b1_idx || k == b2_idx {
                    continue;
                }
                if let Some(p) = parent_indices[k] {
                    if dirty[p] {
                        pose_world[k] = pose_world[p] * pose_local[k];
                        dirty[k] = true;
                    }
                }
            }
        }

        let skin_delta: Vec<Mat4> = pose_world
            .iter()
            .zip(inv_bind.iter())
            .map(|(w, ib)| *w * *ib)
            .collect();

        (pose_world, skin_delta)
    }
}

fn point_to_segment_distance(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-10 {
        return (p - a).length();
    }
    let proj = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    (p - (a + ab * proj)).length()
}

// ============================================================================
// 3. Deterministic Particles
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ParticleKind {
    Sparks,
    Fountain,
    Snow,
    Explosion,
    OrbitSwarm,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParticleEmitter {
    pub name: String,
    pub kind: ParticleKind,
    pub origin: Vec3,
    pub count: usize,
    pub size: f32,
    pub speed: f32,
    pub spread: f32,
    pub gravity: f32,
    pub lifetime: f32,
    pub color: [f32; 3],
    pub emissive: [f32; 3],
}

fn hash_u32(mut x: u32) -> u32 {
    x = x.wrapping_mul(747796405).wrapping_add(2891336453);
    let word = ((x >> ((x >> 28).wrapping_add(4))) ^ x).wrapping_mul(277803737);
    (word >> 22) ^ word
}

fn hash_f32(seed: u32) -> f32 {
    (hash_u32(seed) as f32) / (u32::MAX as f32)
}

fn push_octahedron(mesh: &mut Mesh, center: Vec3, radius: f32) {
    let r = radius;
    let base = mesh.positions.len() as u32;
    let dirs = [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ];
    for d in dirs {
        mesh.push_vertex(center + d * r, d, Vec2::new(0.5, 0.5));
    }
    // +X=0, -X=1, +Y=2, -Y=3, +Z=4, -Z=5 (CCW outward winding)
    let faces = [
        [0, 2, 4],
        [4, 2, 1],
        [1, 2, 5],
        [5, 2, 0],
        [4, 3, 0],
        [1, 3, 4],
        [5, 3, 1],
        [0, 3, 5],
    ];
    for [a, b, c] in faces {
        mesh.push_tri(base + a, base + b, base + c);
    }
}

fn evaluate_emitter(emitter: &ParticleEmitter, emitter_idx: usize, t: f32) -> Option<Mesh> {
    if emitter.count == 0 || emitter.size <= 0.0 {
        return None;
    }
    let life = emitter.lifetime.max(0.05);
    let g_vec = Vec3::new(0.0, -emitter.gravity.abs(), 0.0);

    let mut mesh = Mesh::new();
    mesh.material = Material {
        name: format!("{}_mat", emitter.name),
        color: emitter.color,
        metallic: 0.1,
        roughness: 0.3,
        emissive: emitter.emissive,
        opacity: 1.0,
        pattern: ProceduralPattern::Solid,
        voxel_seam: false,
    };

    let base_seed = (emitter_idx as u32).wrapping_mul(1973).wrapping_add(9277);
    for i in 0..emitter.count {
        let s = base_seed.wrapping_add((i as u32).wrapping_mul(7919));
        let r0 = hash_f32(s);
        let r1 = hash_f32(s.wrapping_add(1));
        let r2 = hash_f32(s.wrapping_add(2));
        let r3 = hash_f32(s.wrapping_add(3));
        let r4 = hash_f32(s.wrapping_add(4));

        let (pos, scale) = match emitter.kind {
            ParticleKind::Sparks => {
                let age = (t + r0 * life).rem_euclid(life);
                let u = (age / life).clamp(0.0, 1.0);
                let azimuth = r1 * TAU;
                let cone = emitter.spread.clamp(0.0, 1.5) * r2.sqrt();
                let dir = Vec3::new(
                    azimuth.cos() * cone.sin(),
                    cone.cos().max(0.05),
                    azimuth.sin() * cone.sin(),
                )
                .normalize();
                let spd = (0.5 + 0.7 * r3) * emitter.speed;
                let vel = dir * spd;
                let p = emitter.origin + vel * age + 0.5 * g_vec * (age * age);
                (p, emitter.size * (1.0 - u))
            }
            ParticleKind::Fountain => {
                let age = (t + r0 * life).rem_euclid(life);
                let u = (age / life).clamp(0.0, 1.0);
                let azimuth = r1 * TAU;
                let cone = emitter.spread.clamp(0.0, 1.2) * r2.sqrt();
                let dir = Vec3::new(
                    azimuth.cos() * cone.sin(),
                    cone.cos().max(0.2),
                    azimuth.sin() * cone.sin(),
                )
                .normalize();
                let spd = (0.75 + 0.35 * r3) * emitter.speed;
                let vel = dir * spd;
                let p = emitter.origin + vel * age + 0.5 * g_vec * (age * age);
                (p, emitter.size * (0.4 + 0.6 * (1.0 - u)))
            }
            ParticleKind::Snow => {
                let area = emitter.spread.max(1.0);
                let height = area * 1.5;
                let fall_speed = emitter.speed.max(0.2) * (0.7 + 0.6 * r1);
                let y_off = (r0 * height - t * fall_speed).rem_euclid(height);
                let sway_x = (t * 1.3 + r3 * TAU).sin() * 0.25;
                let sway_z = (t * 1.1 + r4 * TAU).cos() * 0.25;
                let p = emitter.origin
                    + Vec3::new(
                        (r2 * 2.0 - 1.0) * area + sway_x,
                        y_off,
                        (r4 * 2.0 - 1.0) * area + sway_z,
                    );
                (p, emitter.size * (0.65 + 0.5 * r3))
            }
            ParticleKind::Explosion => {
                if t < 0.0 || t >= life {
                    continue;
                }
                let age = t;
                let u = (age / life).clamp(0.0, 1.0);
                let azimuth = r1 * TAU;
                let cos_phi = r2 * 2.0 - 1.0;
                let sin_phi = (1.0 - cos_phi * cos_phi).max(0.0).sqrt();
                let dir = Vec3::new(azimuth.cos() * sin_phi, cos_phi, azimuth.sin() * sin_phi);
                let spd = (0.3 + 0.9 * r3) * emitter.speed * emitter.spread.max(0.5);
                let drag = 1.0 - 0.35 * u;
                let p = emitter.origin + dir * (spd * age * drag) + 0.5 * g_vec * (age * age);
                (p, emitter.size * (1.0 - u * u))
            }
            ParticleKind::OrbitSwarm => {
                let radius = (0.3 + 0.7 * r1) * emitter.spread.max(0.5);
                let ang_speed = (0.6 + 0.8 * r2) * emitter.speed;
                let angle = r0 * TAU + t * ang_speed;
                let tilt = (r3 - 0.5) * 1.2;
                let bob = (t * 2.0 + r4 * TAU).sin() * (radius * 0.2);
                let local = Vec3::new(angle.cos() * radius, bob, angle.sin() * radius);
                let tilted = Quat::from_rotation_x(tilt) * local;
                let twinkle = 0.75 + 0.25 * (t * 4.0 + r4 * TAU).sin();
                (emitter.origin + tilted, emitter.size * twinkle)
            }
        };

        if scale > 1e-4 {
            push_octahedron(&mut mesh, pos, scale);
        }
    }

    if mesh.positions.is_empty() {
        None
    } else {
        Some(mesh)
    }
}

// ============================================================================
// 4. Camera & Lights
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Camera {
    pub position: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub fov_deg: f32,
    #[serde(default)]
    pub roll_deg: f32,
    pub pos_keys: Vec<Keyframe<Vec3>>,
    pub target_keys: Vec<Keyframe<Vec3>>,
    pub fov_keys: Vec<Keyframe<f32>>,
    #[serde(default)]
    pub roll_keys: Vec<Keyframe<f32>>,
    pub orbit_deg_per_sec: f32,
    pub track_node: Option<String>,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            position: Vec3::new(4.5, 3.0, 6.0),
            target: Vec3::new(0.0, 0.8, 0.0),
            up: Vec3::Y,
            fov_deg: 45.0,
            roll_deg: 0.0,
            pos_keys: Vec::new(),
            target_keys: Vec::new(),
            fov_keys: Vec::new(),
            roll_keys: Vec::new(),
            orbit_deg_per_sec: 0.0,
            track_node: None,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct EvaluatedCamera {
    pub position: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub fov_deg: f32,
    pub roll_deg: f32,
}

impl Camera {
    pub fn evaluate(&self, t: f32, node_positions: &HashMap<String, Vec3>) -> EvaluatedCamera {
        let mut position = sample_track_vec3(&self.pos_keys, t, self.position, LoopMode::Once);
        let mut target = sample_track_vec3(&self.target_keys, t, self.target, LoopMode::Once);
        if let Some(node_name) = &self.track_node {
            if let Some(&np) = node_positions.get(node_name) {
                target = np;
            }
        }
        let up = if self.up.length_squared() > 1e-6 {
            self.up.normalize()
        } else {
            Vec3::Y
        };
        if self.orbit_deg_per_sec.abs() > 1e-6 {
            let angle = (self.orbit_deg_per_sec * t).to_radians();
            let offset = position - target;
            position = target + Quat::from_axis_angle(up, angle) * offset;
        }
        let fov_deg = sample_track_f32(&self.fov_keys, t, self.fov_deg, LoopMode::Once)
            .clamp(5.0, 150.0);
        let roll_deg = sample_track_f32(&self.roll_keys, t, self.roll_deg, LoopMode::Once);
        EvaluatedCamera {
            position,
            target,
            up,
            fov_deg,
            roll_deg,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub enum LightKind {
    Directional,
    Point,
    Spot,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Light {
    pub name: String,
    pub kind: LightKind,
    pub position: Vec3,
    pub direction: Vec3,
    pub color: [f32; 3],
    pub intensity: f32,
    pub cast_shadow: bool,
    pub pos_keys: Vec<Keyframe<Vec3>>,
    pub intensity_keys: Vec<Keyframe<f32>>,
}

// ============================================================================
// 5. Scene Graph, Evaluation, Inspection & Temporal Audit
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneNode {
    pub name: String,
    pub parent: Option<String>,
    pub transform: Transform,
    pub mesh: Option<Mesh>,
    pub armature: Option<String>,
    pub anim: NodeAnimation,
    pub visible: bool,
}

fn default_fog_color() -> [f32; 3] {
    [0.015, 0.03, 0.07]
}
fn default_fog_start() -> f32 {
    10.0
}
fn default_bloom_threshold() -> f32 {
    1.0
}
fn default_exposure() -> f32 {
    1.0
}
fn default_ambient_color() -> [f32; 3] {
    [0.16, 0.22, 0.34]
}
fn default_ambient_intensity() -> f32 {
    0.35
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum AudioSource {
    File(String),
    Synth(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioTrack {
    pub name: String,
    pub source: AudioSource,
    pub start: f32,
    pub duration: Option<f32>,
    pub volume: f32,
    pub pitch: f32,
    pub pan: f32,
    pub fade_in: f32,
    pub fade_out: f32,
    pub loop_audio: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Scene {
    pub duration: f32,
    pub fps: u32,
    pub background: [f32; 3],
    pub show_floor: bool,
    #[serde(default = "default_fog_color")]
    pub fog_color: [f32; 3],
    #[serde(default = "default_fog_start")]
    pub fog_start: f32,
    #[serde(default)]
    pub fog_end: f32,
    #[serde(default)]
    pub bloom_strength: f32,
    #[serde(default = "default_bloom_threshold")]
    pub bloom_threshold: f32,
    #[serde(default = "default_exposure")]
    pub exposure: f32,
    #[serde(default = "default_ambient_color")]
    pub ambient_color: [f32; 3],
    #[serde(default = "default_ambient_intensity")]
    pub ambient_intensity: f32,
    pub nodes: Vec<SceneNode>,
    pub armatures: Vec<Armature>,
    pub emitters: Vec<ParticleEmitter>,
    #[serde(default)]
    pub audio_tracks: Vec<AudioTrack>,
    pub camera: Camera,
    pub lights: Vec<Light>,
}

impl Default for Scene {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone)]
pub struct EvaluatedInstance {
    pub name: String,
    pub mesh: Mesh,
    pub world_matrix: Mat4,
    pub material: Material,
    pub world_bbox: Aabb,
}

#[derive(Debug, Clone)]
pub struct EvaluatedLight {
    pub kind: LightKind,
    pub position: Vec3,
    pub direction: Vec3,
    pub color: Vec3,
    pub intensity: f32,
    pub cast_shadow: bool,
}

#[derive(Debug, Clone)]
pub struct EvaluatedScene {
    pub time: f32,
    pub background: Vec3,
    pub show_floor: bool,
    pub fog_color: Vec3,
    pub fog_start: f32,
    pub fog_end: f32,
    pub bloom_strength: f32,
    pub bloom_threshold: f32,
    pub exposure: f32,
    pub ambient_color: Vec3,
    pub ambient_intensity: f32,
    pub camera: EvaluatedCamera,
    pub lights: Vec<EvaluatedLight>,
    pub instances: Vec<EvaluatedInstance>,
    pub bounds: Aabb,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum ContactKind {
    Intersecting,
    Contact,
    NearGap,
    Disjoint,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContactPair {
    pub a: String,
    pub b: String,
    pub gap: f32,
    pub kind: ContactKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeReport {
    pub name: String,
    pub stats: MeshStats,
    pub world_bbox: Aabb,
    pub world_position: Vec3,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneReport {
    pub time: f32,
    pub node_count: usize,
    pub total_vertices: usize,
    pub total_triangles: usize,
    pub all_watertight: bool,
    pub bounds: Aabb,
    pub nodes: Vec<NodeReport>,
    pub contacts: Vec<ContactPair>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemporalAudit {
    pub duration: f32,
    pub samples: usize,
    pub overall_bounds: Aabb,
    pub floor_penetrations: Vec<String>,
    pub teleport_jumps: Vec<String>,
    pub collisions: Vec<String>,
    pub clean: bool,
}

fn default_studio_lights() -> Vec<Light> {
    vec![
        Light {
            name: "key".to_string(),
            kind: LightKind::Directional,
            position: Vec3::new(6.0, 9.0, 6.0),
            direction: Vec3::new(-0.5, -0.8, -0.45).normalize(),
            color: [1.0, 0.95, 0.88],
            intensity: 2.2,
            cast_shadow: true,
            pos_keys: Vec::new(),
            intensity_keys: Vec::new(),
        },
        Light {
            name: "fill".to_string(),
            kind: LightKind::Directional,
            position: Vec3::new(-6.0, 4.0, 3.0),
            direction: Vec3::new(0.7, -0.3, -0.4).normalize(),
            color: [0.65, 0.8, 1.0],
            intensity: 0.75,
            cast_shadow: false,
            pos_keys: Vec::new(),
            intensity_keys: Vec::new(),
        },
        Light {
            name: "rim".to_string(),
            kind: LightKind::Directional,
            position: Vec3::new(-2.0, 5.0, -7.0),
            direction: Vec3::new(0.25, -0.35, 0.9).normalize(),
            color: [0.9, 0.92, 1.0],
            intensity: 0.9,
            cast_shadow: false,
            pos_keys: Vec::new(),
            intensity_keys: Vec::new(),
        },
    ]
}

impl Scene {
    pub fn new() -> Self {
        Self {
            duration: 4.0,
            fps: 24,
            background: [0.06, 0.08, 0.12],
            show_floor: true,
            fog_color: default_fog_color(),
            fog_start: default_fog_start(),
            fog_end: 0.0,
            bloom_strength: 0.0,
            bloom_threshold: default_bloom_threshold(),
            exposure: default_exposure(),
            ambient_color: default_ambient_color(),
            ambient_intensity: default_ambient_intensity(),
            nodes: Vec::new(),
            armatures: Vec::new(),
            emitters: Vec::new(),
            audio_tracks: Vec::new(),
            camera: Camera::default(),
            lights: default_studio_lights(),
        }
    }

    pub fn get_node(&self, name: &str) -> Option<&SceneNode> {
        self.nodes.iter().find(|n| n.name == name)
    }

    pub fn get_node_mut(&mut self, name: &str) -> Option<&mut SceneNode> {
        self.nodes.iter_mut().find(|n| n.name == name)
    }

    pub fn upsert_node(&mut self, node: SceneNode) {
        if let Some(existing) = self.nodes.iter_mut().find(|n| n.name == node.name) {
            *existing = node;
        } else {
            self.nodes.push(node);
        }
    }

    /// Automatically computes smooth capsule-distance bone weights (up to 4 bones per vertex)
    /// for `node_name` bound to `armature_name`.
    pub fn auto_skin_node(&mut self, node_name: &str, armature_name: &str) {
        let segments: Option<Vec<(Vec3, Vec3)>> = self
            .armatures
            .iter()
            .find(|a| a.name == armature_name)
            .map(|arm| {
                let (parents, order, _) = arm.build_hierarchy();
                let bind = arm.compute_bind_world(&parents, &order);
                arm.bones
                    .iter()
                    .enumerate()
                    .map(|(i, b)| {
                        let head = bind[i].transform_point3(Vec3::ZERO);
                        let tail = bind[i].transform_point3(Vec3::new(0.0, b.length.max(1e-4), 0.0));
                        (head, tail)
                    })
                    .collect()
            });

        let Some(segments) = segments else {
            return;
        };
        let Some(node) = self.get_node_mut(node_name) else {
            return;
        };
        node.armature = Some(armature_name.to_string());

        let Some(mesh) = node.mesh.as_mut() else {
            return;
        };
        if segments.is_empty() || mesh.positions.is_empty() {
            return;
        }

        let vcount = mesh.positions.len();
        mesh.joints = Vec::with_capacity(vcount);
        mesh.weights = Vec::with_capacity(vcount);

        const EPS: f32 = 1e-4;
        for &p in &mesh.positions {
            let mut influences: Vec<(u16, f32)> = segments
                .iter()
                .enumerate()
                .map(|(bi, &(a, b))| {
                    let d = point_to_segment_distance(p, a, b);
                    let w = 1.0 / (d * d * d * d + EPS);
                    (bi as u16, w)
                })
                .collect();

            influences.sort_by(|a, b| b.1.total_cmp(&a.1));
            influences.truncate(4);

            let sum: f32 = influences.iter().map(|(_, w)| *w).sum();
            let inv_sum = if sum > 1e-8 { 1.0 / sum } else { 0.0 };

            let mut j = [0u16; 4];
            let mut w = [0.0f32; 4];
            for (k, &(bi, raw_w)) in influences.iter().enumerate() {
                j[k] = bi;
                w[k] = if inv_sum > 0.0 {
                    raw_w * inv_sum
                } else if k == 0 {
                    1.0
                } else {
                    0.0
                };
            }
            mesh.joints.push(j);
            mesh.weights.push(w);
        }
    }

    pub fn evaluate(&self, t: f32) -> EvaluatedScene {
        let n = self.nodes.len();
        let index_by_name: HashMap<&str, usize> = self
            .nodes
            .iter()
            .enumerate()
            .map(|(i, node)| (node.name.as_str(), i))
            .collect();
        let parent_indices: Vec<Option<usize>> = self
            .nodes
            .iter()
            .map(|node| {
                node.parent
                    .as_deref()
                    .and_then(|p| index_by_name.get(p).copied())
            })
            .collect();
        let order = topological_order(&parent_indices);

        // Pass 1: evaluate local TRS and topological world matrices
        let mut local_trs: Vec<(Vec3, Quat, Vec3)> = vec![(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE); n];
        let mut local_mats = vec![Mat4::IDENTITY; n];
        let mut world_mats = vec![Mat4::IDENTITY; n];
        let mut look_ats: Vec<Option<String>> = vec![None; n];
        let mut effective_visible = vec![true; n];

        for &i in &order {
            let node = &self.nodes[i];
            let tr = &node.transform;
            let (pos, rot, scale, look_at) =
                eval_anim_trs(tr.position, tr.rotation_deg, tr.scale, &node.anim, t);
            local_trs[i] = (pos, rot, scale);
            local_mats[i] = compose_pivot_matrix(pos, rot, scale, tr.pivot);
            look_ats[i] = look_at;

            let (p_world, p_vis) = match parent_indices[i] {
                Some(p) => (world_mats[p], effective_visible[p]),
                None => (Mat4::IDENTITY, true),
            };
            world_mats[i] = p_world * local_mats[i];
            let anim_visible = if node.anim.visible_keys.is_empty() {
                true
            } else {
                sample_track_f32(&node.anim.visible_keys, t, 1.0, node.anim.loop_mode) >= 0.5
            };
            effective_visible[i] = node.visible && anim_visible && p_vis;
        }

        // Pass 2: resolve LookAt modifiers in topological order using world positions
        let mut node_world_positions: HashMap<String, Vec3> = self
            .nodes
            .iter()
            .enumerate()
            .map(|(i, node)| (node.name.clone(), world_mats[i].w_axis.truncate()))
            .collect();

        if look_ats.iter().any(|l| l.is_some()) {
            let cam_pos_est =
                sample_track_vec3(&self.camera.pos_keys, t, self.camera.position, LoopMode::Once);
            let mut dirty = vec![false; n];
            for &i in &order {
                let mut need_recompute = parent_indices[i].map(|p| dirty[p]).unwrap_or(false);
                if need_recompute {
                    let p_world = parent_indices[i].map(|p| world_mats[p]).unwrap_or(Mat4::IDENTITY);
                    world_mats[i] = p_world * local_mats[i];
                }
                if let Some(target_name) = &look_ats[i] {
                    let target_pos = node_world_positions.get(target_name).copied().or_else(|| {
                        if target_name.eq_ignore_ascii_case("camera") {
                            Some(cam_pos_est)
                        } else {
                            None
                        }
                    });
                    if let Some(tp) = target_pos {
                        let node_pos = world_mats[i].w_axis.truncate();
                        let dir = tp - node_pos;
                        if dir.length_squared() > 1e-8 {
                            let desired_world_rot = look_rotation(dir, Vec3::Y);
                            let local_rot = match parent_indices[i] {
                                Some(p) => {
                                    let (_, p_rot, _) = world_mats[p].to_scale_rotation_translation();
                                    (p_rot.inverse() * desired_world_rot).normalize()
                                }
                                None => desired_world_rot,
                            };
                            let (pos, _, scale) = local_trs[i];
                            local_trs[i].1 = local_rot;
                            local_mats[i] =
                                compose_pivot_matrix(pos, local_rot, scale, self.nodes[i].transform.pivot);
                            let p_world =
                                parent_indices[i].map(|p| world_mats[p]).unwrap_or(Mat4::IDENTITY);
                            world_mats[i] = p_world * local_mats[i];
                            need_recompute = true;
                        }
                    }
                }
                if need_recompute {
                    dirty[i] = true;
                    node_world_positions.insert(
                        self.nodes[i].name.clone(),
                        world_mats[i].w_axis.truncate(),
                    );
                }
            }
        }

        // Pass 3: compute skin delta matrices for all armatures (transforming world IK targets
        // into owner-node local space when applicable).
        let mut skin_mats_by_armature: HashMap<&str, Vec<Mat4>> = HashMap::new();
        for arm in &self.armatures {
            let owner_world = self
                .nodes
                .iter()
                .enumerate()
                .find(|(_, node)| node.armature.as_deref() == Some(arm.name.as_str()))
                .map(|(i, _)| world_mats[i]);

            let (_bones, delta) = if let Some(ow) = owner_world {
                if ow.determinant().abs() > 1e-8 && ow != Mat4::IDENTITY {
                    let inv_ow = ow.inverse();
                    let local_targets: HashMap<String, Vec3> = node_world_positions
                        .iter()
                        .map(|(k, &v)| (k.clone(), inv_ow.transform_point3(v)))
                        .collect();
                    arm.compute_skin_matrices(t, &local_targets)
                } else {
                    arm.compute_skin_matrices(t, &node_world_positions)
                }
            } else {
                arm.compute_skin_matrices(t, &node_world_positions)
            };
            skin_mats_by_armature.insert(arm.name.as_str(), delta);
        }

        // Pass 4: build evaluated mesh instances
        let mut instances = Vec::with_capacity(n + self.emitters.len());
        let mut bounds = Aabb::empty();

        for (i, node) in self.nodes.iter().enumerate() {
            if !effective_visible[i] {
                continue;
            }
            let Some(base_mesh) = &node.mesh else {
                continue;
            };

            let lm = node.anim.loop_mode;
            let mut material = base_mesh.material.clone();
            if !node.anim.color.is_empty() {
                material.color = sample_track_rgb(&node.anim.color, t, material.color, lm);
            }
            if !node.anim.emissive.is_empty() {
                material.emissive = sample_track_rgb(&node.anim.emissive, t, material.emissive, lm);
            }
            if !node.anim.opacity.is_empty() {
                material.opacity =
                    sample_track_f32(&node.anim.opacity, t, material.opacity, lm).clamp(0.0, 1.0);
            }

            let mut morph_weights = HashMap::new();
            for (mname, keys) in &node.anim.morphs {
                let w = sample_track_f32(keys, t, 0.0, lm);
                if w.abs() > 1e-5 {
                    morph_weights.insert(mname.clone(), w);
                }
            }

            let bone_mats = node
                .armature
                .as_deref()
                .and_then(|aname| skin_mats_by_armature.get(aname))
                .map(Vec::as_slice)
                .unwrap_or(&[]);

            let has_skin = !bone_mats.is_empty() && base_mesh.joints.len() == base_mesh.positions.len();
            let has_morphs = !morph_weights.is_empty() && !base_mesh.morph_targets.is_empty();

            let mut mesh = if has_skin || has_morphs {
                base_mesh.evaluate_deformed(&morph_weights, bone_mats)
            } else {
                base_mesh.clone()
            };
            mesh.material = material.clone();

            let world_matrix = world_mats[i];
            let world_bbox = Aabb::from_points(
                mesh.positions
                    .iter()
                    .map(|&p| world_matrix.transform_point3(p)),
            );
            bounds.merge(world_bbox);

            instances.push(EvaluatedInstance {
                name: node.name.clone(),
                mesh,
                world_matrix,
                material,
                world_bbox,
            });
        }

        // Pass 5: deterministic particle emitters
        for (ei, emitter) in self.emitters.iter().enumerate() {
            if let Some(pmesh) = evaluate_emitter(emitter, ei, t) {
                let world_bbox = pmesh.bbox();
                bounds.merge(world_bbox);
                let material = pmesh.material.clone();
                instances.push(EvaluatedInstance {
                    name: format!("__particles_{}", emitter.name),
                    mesh: pmesh,
                    world_matrix: Mat4::IDENTITY,
                    material,
                    world_bbox,
                });
            }
        }

        // Pass 6: camera and lights
        let camera = self.camera.evaluate(t, &node_world_positions);
        let lights = self
            .lights
            .iter()
            .map(|l| EvaluatedLight {
                kind: l.kind,
                position: sample_track_vec3(&l.pos_keys, t, l.position, LoopMode::Once),
                direction: l.direction.normalize_or_zero(),
                color: Vec3::from(l.color),
                intensity: sample_track_f32(&l.intensity_keys, t, l.intensity, LoopMode::Once)
                    .max(0.0),
                cast_shadow: l.cast_shadow,
            })
            .collect();

        EvaluatedScene {
            time: t,
            background: Vec3::from(self.background),
            show_floor: self.show_floor,
            fog_color: Vec3::from(self.fog_color),
            fog_start: self.fog_start,
            fog_end: self.fog_end,
            bloom_strength: self.bloom_strength,
            bloom_threshold: self.bloom_threshold,
            exposure: self.exposure,
            ambient_color: Vec3::from(self.ambient_color),
            ambient_intensity: self.ambient_intensity,
            camera,
            lights,
            instances,
            bounds,
        }
    }

    pub fn inspect(&self, t: f32) -> SceneReport {
        let eval = self.evaluate(t);
        let mut nodes = Vec::new();
        let mut total_vertices = 0usize;
        let mut total_triangles = 0usize;
        let mut all_watertight = true;

        for inst in &eval.instances {
            if inst.name.starts_with("__particles_") {
                continue;
            }
            let stats = inst.mesh.analyze();
            total_vertices += stats.vertices;
            total_triangles += stats.triangles;
            if !stats.watertight {
                all_watertight = false;
            }
            nodes.push(NodeReport {
                name: inst.name.clone(),
                stats,
                world_bbox: inst.world_bbox,
                world_position: inst.world_matrix.w_axis.truncate(),
            });
        }

        let mut contacts = Vec::new();
        for i in 0..nodes.len() {
            for j in (i + 1)..nodes.len() {
                let gap = nodes[i].world_bbox.signed_gap(&nodes[j].world_bbox);
                let kind = if gap < -0.005 {
                    ContactKind::Intersecting
                } else if gap <= 0.02 {
                    ContactKind::Contact
                } else if gap <= 0.15 {
                    ContactKind::NearGap
                } else {
                    ContactKind::Disjoint
                };
                contacts.push(ContactPair {
                    a: nodes[i].name.clone(),
                    b: nodes[j].name.clone(),
                    gap,
                    kind,
                });
            }
        }

        if nodes.is_empty() {
            all_watertight = false;
        }

        SceneReport {
            time: t,
            node_count: nodes.len(),
            total_vertices,
            total_triangles,
            all_watertight,
            bounds: eval.bounds,
            nodes,
            contacts,
        }
    }

    pub fn audit_animation(&self, samples: usize) -> TemporalAudit {
        let sample_count = samples.max(2);
        let duration = self.duration.max(0.0);
        let dt = if sample_count > 1 {
            duration / (sample_count - 1) as f32
        } else {
            0.0
        };

        let mut overall_bounds = Aabb::empty();
        let mut worst_floor_pen: HashMap<String, (f32, f32)> = HashMap::new(); // (min_y, time)
        let mut teleport_jumps = Vec::new();
        let mut worst_collisions: HashMap<(String, String), (f32, f32)> = HashMap::new(); // (gap, time)

        let mut prev_centers: HashMap<String, Vec3> = HashMap::new();
        let mut prev_steps: HashMap<String, f32> = HashMap::new();
        let mut jump_flagged: HashMap<String, bool> = HashMap::new();

        // Build direct parent-child lookup to avoid flagging articulated attachments as collisions.
        let is_parent_child = |a: &str, b: &str| -> bool {
            let pa = self.get_node(a).and_then(|n| n.parent.as_deref());
            let pb = self.get_node(b).and_then(|n| n.parent.as_deref());
            pa == Some(b) || pb == Some(a)
        };

        for s in 0..sample_count {
            let t = if sample_count == 1 {
                0.0
            } else {
                duration * (s as f32 / (sample_count - 1) as f32)
            };
            let eval = self.evaluate(t);
            overall_bounds.merge(eval.bounds);

            let mesh_instances: Vec<&EvaluatedInstance> = eval
                .instances
                .iter()
                .filter(|inst| !inst.name.starts_with("__particles_"))
                .collect();

            for inst in &mesh_instances {
                // 1. Floor penetration check
                if self.show_floor && inst.world_bbox.is_valid() && inst.world_bbox.min.y < -0.02 {
                    let entry = worst_floor_pen
                        .entry(inst.name.clone())
                        .or_insert((inst.world_bbox.min.y, t));
                    if inst.world_bbox.min.y < entry.0 {
                        *entry = (inst.world_bbox.min.y, t);
                    }
                }

                // 2. Teleport jump check
                if inst.world_bbox.is_valid() {
                    let center = inst.world_bbox.center();
                    if let Some(&prev_c) = prev_centers.get(&inst.name) {
                        let step = (center - prev_c).length();
                        if let Some(&prev_step) = prev_steps.get(&inst.name) {
                            let speed_ok = dt <= 1e-6 || (step / dt) > 1.0;
                            if speed_ok
                                && step > 0.5
                                && step > prev_step * 5.0 + 1.0
                                && !jump_flagged.get(&inst.name).copied().unwrap_or(false)
                            {
                                teleport_jumps.push(format!(
                                    "Node '{}' jumped {:.3}m at t={:.2}s (prev step {:.3}m)",
                                    inst.name, step, t, prev_step
                                ));
                                jump_flagged.insert(inst.name.clone(), true);
                            }
                        }
                        prev_steps.insert(inst.name.clone(), step);
                    }
                    prev_centers.insert(inst.name.clone(), center);
                }
            }

            // 3. Pairwise collision check (excluding direct parent-child joints)
            for i in 0..mesh_instances.len() {
                for j in (i + 1)..mesh_instances.len() {
                    let a = mesh_instances[i];
                    let b = mesh_instances[j];
                    if is_parent_child(&a.name, &b.name) {
                        continue;
                    }
                    let gap = a.world_bbox.signed_gap(&b.world_bbox);
                    if gap < -0.02 {
                        let key = if a.name <= b.name {
                            (a.name.clone(), b.name.clone())
                        } else {
                            (b.name.clone(), a.name.clone())
                        };
                        let entry = worst_collisions.entry(key).or_insert((gap, t));
                        if gap < entry.0 {
                            *entry = (gap, t);
                        }
                    }
                }
            }
        }

        let mut floor_penetrations: Vec<String> = worst_floor_pen
            .into_iter()
            .map(|(name, (min_y, t))| {
                format!(
                    "Node '{}' penetrates floor (min_y={:.3}) at t={:.2}s",
                    name, min_y, t
                )
            })
            .collect();
        floor_penetrations.sort();

        let mut collisions: Vec<String> = worst_collisions
            .into_iter()
            .map(|((a, b), (gap, t))| {
                format!(
                    "Collision between '{}' and '{}' (depth={:.3}m) at t={:.2}s",
                    a, b, -gap, t
                )
            })
            .collect();
        collisions.sort();

        let clean =
            floor_penetrations.is_empty() && teleport_jumps.is_empty() && collisions.is_empty();

        TemporalAudit {
            duration,
            samples: sample_count,
            overall_bounds,
            floor_penetrations,
            teleport_jumps,
            collisions,
            clean,
        }
    }

    pub fn auto_frame_camera(&self, t: f32) -> EvaluatedCamera {
        let eval = self.evaluate(t);
        if !eval.bounds.is_valid() {
            return eval.camera;
        }
        let center = eval.bounds.center();
        let radius = (eval.bounds.size().length() * 0.5).max(0.5);
        let fov_deg = self.camera.fov_deg.clamp(20.0, 90.0);
        let half_fov = (fov_deg * 0.5).to_radians();
        let dist = (radius / half_fov.sin()) * 1.25;

        let dir_raw = self.camera.position - self.camera.target;
        let view_dir = if dir_raw.length_squared() > 1e-6 {
            dir_raw.normalize()
        } else {
            Vec3::new(0.65, 0.42, 0.85).normalize()
        };
        let up = if self.camera.up.length_squared() > 1e-6 {
            self.camera.up.normalize()
        } else {
            Vec3::Y
        };

        EvaluatedCamera {
            position: center + view_dir * dist,
            target: center,
            up,
            fov_deg,
            roll_deg: 0.0,
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::MorphTarget;

    fn make_unit_cube(material: Material) -> Mesh {
        let mut m = Mesh::new();
        m.material = material;
        let h = 0.5_f32;
        let verts = [
            Vec3::new(-h, -h, h),
            Vec3::new(h, -h, h),
            Vec3::new(h, h, h),
            Vec3::new(-h, h, h),
            Vec3::new(-h, -h, -h),
            Vec3::new(h, -h, -h),
            Vec3::new(h, h, -h),
            Vec3::new(-h, h, -h),
        ];
        for v in verts {
            m.push_vertex(v, v.normalize(), Vec2::ZERO);
        }
        // CCW outward faces
        m.push_quad(0, 1, 2, 3); // front +Z
        m.push_quad(5, 4, 7, 6); // back -Z
        m.push_quad(4, 0, 3, 7); // left -X
        m.push_quad(1, 5, 6, 2); // right +X
        m.push_quad(3, 2, 6, 7); // top +Y
        m.push_quad(4, 5, 1, 0); // bottom -Y
        m.recompute_normals();
        m
    }

    fn approx(a: f32, b: f32, eps: f32) {
        assert!(
            (a - b).abs() <= eps,
            "expected {a} ≈ {b} (diff {}, eps {eps})",
            (a - b).abs()
        );
    }

    #[test]
    fn keyframe_easing_and_loop_modes() {
        let keys = vec![
            Keyframe {
                time: 0.0,
                value: 0.0,
                easing: Easing::Linear,
            },
            Keyframe {
                time: 2.0,
                value: 10.0,
                easing: Easing::EaseIn,
            },
            Keyframe {
                time: 4.0,
                value: 20.0,
                easing: Easing::Linear,
            },
        ];

        // Once
        approx(sample_track_f32(&keys, -1.0, -9.0, LoopMode::Once), 0.0, 1e-5);
        approx(sample_track_f32(&keys, 1.0, 0.0, LoopMode::Once), 5.0, 1e-5);
        // EaseIn cubic at u=0.5 is 0.125
        approx(sample_track_f32(&keys, 3.0, 0.0, LoopMode::Once), 11.25, 1e-5);
        approx(sample_track_f32(&keys, 9.0, 0.0, LoopMode::Once), 20.0, 1e-5);

        // Loop wraps t=5.0 -> t=1.0
        approx(sample_track_f32(&keys, 5.0, 0.0, LoopMode::Loop), 5.0, 1e-5);

        // PingPong mirrors t=5.0 -> t=3.0 (value 11.25) and t=7.0 -> t=1.0 (value 5.0)
        approx(sample_track_f32(&keys, 5.0, 0.0, LoopMode::PingPong), 11.25, 1e-5);
        approx(sample_track_f32(&keys, 7.0, 0.0, LoopMode::PingPong), 5.0, 1e-5);

        // Vec3 and Quaternion SLERP
        let vkeys = vec![
            Keyframe {
                time: 0.0,
                value: Vec3::ZERO,
                easing: Easing::EaseInOut,
            },
            Keyframe {
                time: 1.0,
                value: Vec3::new(0.0, 90.0, 0.0),
                easing: Easing::Linear,
            },
        ];
        let q_mid = sample_track_quat(&vkeys, 0.5, Vec3::ZERO, LoopMode::Once);
        let fwd = q_mid * Vec3::Z;
        // At 45 deg around +Y, +Z rotates halfway toward +X
        approx(fwd.x, std::f32::consts::FRAC_1_SQRT_2, 1e-4);
        approx(fwd.z, std::f32::consts::FRAC_1_SQRT_2, 1e-4);
    }

    #[test]
    fn parent_child_hierarchy_and_look_at() {
        let mut scene = Scene::new();
        scene.upsert_node(SceneNode {
            name: "parent".to_string(),
            parent: None,
            transform: Transform {
                position: Vec3::new(2.0, 0.0, 0.0),
                rotation_deg: Vec3::new(0.0, 90.0, 0.0),
                scale: Vec3::ONE,
                pivot: Vec3::ZERO,
            },
            mesh: Some(make_unit_cube(Material::default())),
            armature: None,
            anim: NodeAnimation::default(),
            visible: true,
        });
        // Add child before parent to verify topological sorting
        let mut child_scene = Scene::new();
        child_scene.upsert_node(SceneNode {
            name: "child".to_string(),
            parent: Some("parent".to_string()),
            transform: Transform {
                position: Vec3::new(0.0, 0.0, 3.0),
                ..Default::default()
            },
            mesh: Some(make_unit_cube(Material::default())),
            armature: None,
            anim: NodeAnimation::default(),
            visible: true,
        });
        child_scene.upsert_node(scene.nodes[0].clone());
        child_scene.upsert_node(SceneNode {
            name: "watcher".to_string(),
            parent: None,
            transform: Transform {
                position: Vec3::new(0.0, 0.0, 0.0),
                ..Default::default()
            },
            mesh: Some(make_unit_cube(Material::default())),
            armature: None,
            anim: NodeAnimation {
                modifiers: vec![MotionModifier::LookAt {
                    target: "child".to_string(),
                }],
                ..Default::default()
            },
            visible: true,
        });

        let eval = child_scene.evaluate(0.0);
        let child = eval.instances.iter().find(|i| i.name == "child").unwrap();
        let child_pos = child.world_matrix.w_axis.truncate();
        // Parent at (2,0,0) rotated +90 deg around Y maps local (0,0,3) to (+3,0,0) => world (5,0,0)
        approx(child_pos.x, 5.0, 1e-4);
        approx(child_pos.y, 0.0, 1e-4);
        approx(child_pos.z, 0.0, 1e-4);

        let watcher = eval.instances.iter().find(|i| i.name == "watcher").unwrap();
        let watcher_fwd = watcher.world_matrix.transform_vector3(Vec3::Z).normalize();
        approx(watcher_fwd.x, 1.0, 1e-4);
        approx(watcher_fwd.z, 0.0, 1e-4);
    }

    #[test]
    fn two_bone_analytic_ik_and_auto_skin() {
        let arm = Armature {
            name: "arm".to_string(),
            bones: vec![
                Bone {
                    name: "upper".to_string(),
                    parent: None,
                    rest_pos: Vec3::ZERO,
                    rest_rot_deg: Vec3::ZERO,
                    length: 1.0,
                    anim: NodeAnimation::default(),
                },
                Bone {
                    name: "lower".to_string(),
                    parent: Some("upper".to_string()),
                    rest_pos: Vec3::new(0.0, 1.0, 0.0),
                    rest_rot_deg: Vec3::ZERO,
                    length: 1.0,
                    anim: NodeAnimation::default(),
                },
            ],
            ik_constraints: vec![IkConstraint {
                end_bone: "lower".to_string(),
                target_node: None,
                target_pos: Vec3::new(1.0, 1.0, 0.0),
                target_track: Vec::new(),
                pole: Vec3::new(0.0, 0.0, 1.0),
            }],
        };

        let (world_mats, skin_deltas) = arm.compute_skin_matrices(0.0, &HashMap::new());
        assert_eq!(world_mats.len(), 2);
        assert_eq!(skin_deltas.len(), 2);

        let shoulder = world_mats[0].transform_point3(Vec3::ZERO);
        let elbow = world_mats[1].transform_point3(Vec3::ZERO);
        let wrist = world_mats[1].transform_point3(Vec3::new(0.0, 1.0, 0.0));

        approx((elbow - shoulder).length(), 1.0, 1e-3);
        approx((wrist - elbow).length(), 1.0, 1e-3);
        approx((wrist - Vec3::new(1.0, 1.0, 0.0)).length(), 0.0, 1e-3);
        assert!(elbow.z > 0.0, "elbow should bend toward +Z pole, got {elbow:?}");

        // Verify auto skinning produces normalized weights summing to 1.0
        let mut scene = Scene::new();
        scene.armatures.push(arm);
        scene.upsert_node(SceneNode {
            name: "limb".to_string(),
            parent: None,
            transform: Transform::default(),
            mesh: Some(make_unit_cube(Material::default())),
            armature: None,
            anim: NodeAnimation::default(),
            visible: true,
        });
        scene.auto_skin_node("limb", "arm");
        let skinned = scene.get_node("limb").unwrap().mesh.as_ref().unwrap();
        assert_eq!(skinned.joints.len(), skinned.positions.len());
        for w in &skinned.weights {
            let sum: f32 = w.iter().sum();
            approx(sum, 1.0, 1e-4);
        }
    }

    #[test]
    fn bounce_physics_stays_above_floor_and_is_deterministic() {
        let mut scene = Scene::new();
        scene.upsert_node(SceneNode {
            name: "ball".to_string(),
            parent: None,
            transform: Transform {
                position: Vec3::new(0.0, 3.0, 0.0),
                ..Default::default()
            },
            mesh: Some(make_unit_cube(Material::default())),
            armature: None,
            anim: NodeAnimation {
                modifiers: vec![MotionModifier::BouncePhysics {
                    gravity: 9.81,
                    restitution: 0.75,
                    floor_y: 0.5,
                    initial_vel: Vec3::new(0.5, 0.0, 0.0),
                }],
                ..Default::default()
            },
            visible: true,
        });

        let eval_a = scene.evaluate(1.3);
        let eval_b = scene.evaluate(1.3);
        let pa = eval_a.instances[0].world_matrix.w_axis.truncate();
        let pb = eval_b.instances[0].world_matrix.w_axis.truncate();
        assert_eq!(pa, pb);
        assert!(pa.x > 0.6, "ball should drift along +X with initial vel");

        for step in 0..=40 {
            let t = step as f32 * 0.1;
            let p = scene.evaluate(t).instances[0].world_matrix.w_axis.truncate();
            assert!(p.y >= 0.5 - 1e-4, "ball penetrated floor_y at t={t}: {p:?}");
        }
    }

    #[test]
    fn inspect_contact_graph_and_audit() {
        let mut scene = Scene::new();
        scene.duration = 2.0;

        let make_at = |name: &str, pos: Vec3| SceneNode {
            name: name.to_string(),
            parent: None,
            transform: Transform {
                position: pos,
                ..Default::default()
            },
            mesh: Some(make_unit_cube(Material::default())),
            armature: None,
            anim: NodeAnimation::default(),
            visible: true,
        };

        // Unit cubes span [-0.5, 0.5] around their position
        scene.upsert_node(make_at("a", Vec3::new(0.0, 0.5, 0.0)));
        scene.upsert_node(make_at("b", Vec3::new(0.5, 0.5, 0.0))); // overlaps a by 0.5
        scene.upsert_node(make_at("c", Vec3::new(1.5, 0.5, 0.0))); // touches b (gap 0.0)
        scene.upsert_node(make_at("d", Vec3::new(2.6, 0.5, 0.0))); // near gap to c (gap 0.1)
        scene.upsert_node(make_at("e", Vec3::new(10.0, 0.5, 0.0))); // disjoint from all

        let report = scene.inspect(0.0);
        assert_eq!(report.node_count, 5);
        assert!(report.all_watertight);

        let kind_of = |x: &str, y: &str| {
            report
                .contacts
                .iter()
                .find(|p| (p.a == x && p.b == y) || (p.a == y && p.b == x))
                .unwrap()
                .kind
        };

        assert_eq!(kind_of("a", "b"), ContactKind::Intersecting);
        assert_eq!(kind_of("b", "c"), ContactKind::Contact);
        assert_eq!(kind_of("c", "d"), ContactKind::NearGap);
        assert_eq!(kind_of("a", "e"), ContactKind::Disjoint);

        let audit = scene.audit_animation(5);
        assert!(!audit.clean);
        assert!(!audit.collisions.is_empty());

        // Particles evaluate deterministically and morph targets deform meshes
        let mut morph_cube = make_unit_cube(Material::default());
        let deltas = vec![Vec3::new(0.0, 0.5, 0.0); morph_cube.positions.len()];
        morph_cube.morph_targets.push(MorphTarget {
            name: "lift".to_string(),
            deltas,
        });
        let mut anim = NodeAnimation::default();
        anim.morphs.insert(
            "lift".to_string(),
            vec![
                Keyframe {
                    time: 0.0,
                    value: 0.0,
                    easing: Easing::Linear,
                },
                Keyframe {
                    time: 1.0,
                    value: 1.0,
                    easing: Easing::Linear,
                },
            ],
        );
        scene.upsert_node(SceneNode {
            name: "morphed".to_string(),
            parent: None,
            transform: Transform {
                position: Vec3::new(0.0, 0.5, 5.0),
                ..Default::default()
            },
            mesh: Some(morph_cube),
            armature: None,
            anim,
            visible: true,
        });
        scene.emitters.push(ParticleEmitter {
            name: "sparks".to_string(),
            kind: ParticleKind::Sparks,
            origin: Vec3::new(0.0, 1.0, 0.0),
            count: 16,
            size: 0.05,
            speed: 3.0,
            spread: 0.6,
            gravity: 9.81,
            lifetime: 1.0,
            color: [1.0, 0.6, 0.2],
            emissive: [2.0, 1.0, 0.2],
        });
        let eval1 = scene.evaluate(1.0);
        let morphed = eval1.instances.iter().find(|i| i.name == "morphed").unwrap();
        approx(morphed.world_bbox.max.y, 1.5, 1e-4);
        assert!(eval1
            .instances
            .iter()
            .any(|i| i.name == "__particles_sparks"));

        let framed = scene.auto_frame_camera(0.0);
        assert!(framed.position.distance(framed.target) > 5.0);
        approx(framed.roll_deg, 0.0, 1e-6);
    }

    #[test]
    fn step_easing_roll_and_visible_keys() {
        let keys = vec![
            Keyframe {
                time: 0.0,
                value: Vec3::new(0.0, 0.0, 5.0),
                easing: Easing::Step,
            },
            Keyframe {
                time: 2.0,
                value: Vec3::new(5.0, 1.0, 0.0),
                easing: Easing::Linear,
            },
            Keyframe {
                time: 4.0,
                value: Vec3::new(10.0, 1.0, 0.0),
                easing: Easing::Linear,
            },
        ];
        assert_eq!(
            sample_track_vec3(&keys, 1.99999, Vec3::ZERO, LoopMode::Once),
            Vec3::new(0.0, 0.0, 5.0)
        );
        assert_eq!(
            sample_track_vec3(&keys, 2.0, Vec3::ZERO, LoopMode::Once),
            Vec3::new(5.0, 1.0, 0.0)
        );
        // Unsorted order still obeys strict step hold until k1.time
        let unsorted = vec![keys[2].clone(), keys[0].clone(), keys[1].clone()];
        assert_eq!(
            sample_track_vec3(&unsorted, 1.999, Vec3::ZERO, LoopMode::Once),
            Vec3::new(0.0, 0.0, 5.0)
        );
        assert_eq!(
            sample_track_vec3(&unsorted, 2.0, Vec3::ZERO, LoopMode::Once),
            Vec3::new(5.0, 1.0, 0.0)
        );

        let mut scene = Scene::new();
        scene.camera.roll_deg = 2.0;
        scene.camera.roll_keys = vec![
            Keyframe {
                time: 0.0,
                value: -4.0,
                easing: Easing::Step,
            },
            Keyframe {
                time: 2.0,
                value: 6.0,
                easing: Easing::Linear,
            },
        ];
        scene.upsert_node(SceneNode {
            name: "ghost".to_string(),
            parent: None,
            transform: Transform::default(),
            mesh: Some(make_unit_cube(Material::default())),
            armature: None,
            anim: NodeAnimation {
                visible_keys: vec![
                    Keyframe {
                        time: 0.0,
                        value: 1.0,
                        easing: Easing::Step,
                    },
                    Keyframe {
                        time: 1.0,
                        value: 0.0,
                        easing: Easing::Step,
                    },
                    Keyframe {
                        time: 2.0,
                        value: 1.0,
                        easing: Easing::Step,
                    },
                ],
                ..Default::default()
            },
            visible: true,
        });
        scene.upsert_node(SceneNode {
            name: "ghost_child".to_string(),
            parent: Some("ghost".to_string()),
            transform: Transform::default(),
            mesh: Some(make_unit_cube(Material::default())),
            armature: None,
            anim: NodeAnimation::default(),
            visible: true,
        });

        let e0 = scene.evaluate(0.5);
        approx(e0.camera.roll_deg, -4.0, 1e-5);
        assert_eq!(e0.instances.len(), 2);

        let e1 = scene.evaluate(1.5);
        approx(e1.camera.roll_deg, -4.0, 1e-5);
        assert!(e1.instances.is_empty());

        let e2 = scene.evaluate(2.0);
        approx(e2.camera.roll_deg, 6.0, 1e-5);
        assert_eq!(e2.instances.len(), 2);

        // Verify v0.2 atmosphere defaults match spec
        approx(e0.fog_start, 10.0, 1e-5);
        approx(e0.fog_end, 0.0, 1e-5);
        approx(e0.bloom_strength, 0.0, 1e-5);
        approx(e0.bloom_threshold, 1.0, 1e-5);
        approx(e0.exposure, 1.0, 1e-5);
        approx(e0.ambient_intensity, 0.35, 1e-5);
    }
}
