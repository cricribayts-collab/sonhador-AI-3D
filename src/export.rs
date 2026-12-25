use crate::math::{euler_deg_to_quat, eval_catmull_rom, Aabb};
use crate::mesh::{Material, Mesh};
use crate::scene::{
    sample_track_f32, sample_track_quat, sample_track_vec3, LoopMode, MotionModifier,
    NodeAnimation, Scene,
};
use glam::{Mat3, Mat4, Quat, Vec2, Vec3};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::Write;
use std::path::Path;

// ============================================================================
// 1. glTF 2.0 Binary (.glb) Exporter with Full Animation & Skinning Support
// ============================================================================

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_VERSION: u32 = 2;
const CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"

const COMP_UNSIGNED_SHORT: u32 = 5123;
const COMP_UNSIGNED_INT: u32 = 5125;
const COMP_FLOAT: u32 = 5126;

const TARGET_ARRAY_BUFFER: u32 = 34962;
const TARGET_ELEMENT_ARRAY_BUFFER: u32 = 34963;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GltfRoot {
    asset: GltfAsset,
    #[serde(skip_serializing_if = "Option::is_none")]
    scene: Option<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    scenes: Vec<GltfScene>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    nodes: Vec<GltfNode>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    meshes: Vec<GltfMesh>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    materials: Vec<GltfMaterial>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    skins: Vec<GltfSkin>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    animations: Vec<GltfAnimation>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    accessors: Vec<GltfAccessor>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    buffer_views: Vec<GltfBufferView>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    buffers: Vec<GltfBuffer>,
}

#[derive(Serialize)]
struct GltfAsset {
    version: &'static str,
    generator: &'static str,
}

#[derive(Serialize)]
struct GltfScene {
    nodes: Vec<usize>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GltfNode {
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    children: Vec<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mesh: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    skin: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    translation: Option<[f32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rotation: Option<[f32; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    scale: Option<[f32; 3]>,
}

#[derive(Serialize)]
struct GltfMesh {
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    primitives: Vec<GltfPrimitive>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    weights: Vec<f32>,
}

#[derive(Serialize)]
struct GltfPrimitive {
    attributes: BTreeMap<String, usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    indices: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    material: Option<usize>,
    mode: u32,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    targets: Vec<BTreeMap<String, usize>>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GltfMaterial {
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    pbr_metallic_roughness: GltfPbrMetallicRoughness,
    #[serde(skip_serializing_if = "Option::is_none")]
    emissive_factor: Option<[f32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    alpha_mode: Option<&'static str>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GltfPbrMetallicRoughness {
    base_color_factor: [f32; 4],
    metallic_factor: f32,
    roughness_factor: f32,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GltfSkin {
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    inverse_bind_matrices: Option<usize>,
    joints: Vec<usize>,
}

#[derive(Serialize)]
struct GltfAnimation {
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    channels: Vec<GltfAnimationChannel>,
    samplers: Vec<GltfAnimationSampler>,
}

#[derive(Serialize)]
struct GltfAnimationChannel {
    sampler: usize,
    target: GltfAnimationTarget,
}

#[derive(Serialize)]
struct GltfAnimationTarget {
    node: usize,
    path: &'static str,
}

#[derive(Serialize)]
struct GltfAnimationSampler {
    input: usize,
    interpolation: &'static str,
    output: usize,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GltfAccessor {
    buffer_view: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    byte_offset: Option<usize>,
    component_type: u32,
    count: usize,
    #[serde(rename = "type")]
    accessor_type: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    min: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max: Option<Vec<f32>>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GltfBufferView {
    buffer: usize,
    byte_offset: usize,
    byte_length: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    target: Option<u32>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GltfBuffer {
    byte_length: usize,
}

struct BinBuilder {
    data: Vec<u8>,
    buffer_views: Vec<GltfBufferView>,
    accessors: Vec<GltfAccessor>,
}

impl BinBuilder {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            buffer_views: Vec::new(),
            accessors: Vec::new(),
        }
    }

    fn pad4(&mut self) {
        while self.data.len() % 4 != 0 {
            self.data.push(0);
        }
    }

    fn push_bytes_view(&mut self, bytes: &[u8], target: Option<u32>) -> usize {
        self.pad4();
        let byte_offset = self.data.len();
        self.data.extend_from_slice(bytes);
        let byte_length = bytes.len();
        self.pad4();
        let idx = self.buffer_views.len();
        self.buffer_views.push(GltfBufferView {
            buffer: 0,
            byte_offset,
            byte_length,
            target,
        });
        idx
    }

    fn push_f32_scalar(&mut self, values: &[f32], with_bounds: bool) -> usize {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &v in values {
            let fv = finite_f32(v, 0.0);
            min_v = min_v.min(fv);
            max_v = max_v.max(fv);
            bytes.extend_from_slice(&fv.to_le_bytes());
        }
        let view = self.push_bytes_view(&bytes, None);
        let idx = self.accessors.len();
        self.accessors.push(GltfAccessor {
            buffer_view: view,
            byte_offset: None,
            component_type: COMP_FLOAT,
            count: values.len(),
            accessor_type: "SCALAR",
            min: if with_bounds && !values.is_empty() {
                Some(vec![min_v])
            } else {
                None
            },
            max: if with_bounds && !values.is_empty() {
                Some(vec![max_v])
            } else {
                None
            },
        });
        idx
    }

    fn push_vec2(&mut self, values: &[[f32; 2]], target: Option<u32>) -> usize {
        let mut bytes = Vec::with_capacity(values.len() * 8);
        for &[x, y] in values {
            bytes.extend_from_slice(&finite_f32(x, 0.0).to_le_bytes());
            bytes.extend_from_slice(&finite_f32(y, 0.0).to_le_bytes());
        }
        let view = self.push_bytes_view(&bytes, target);
        let idx = self.accessors.len();
        self.accessors.push(GltfAccessor {
            buffer_view: view,
            byte_offset: None,
            component_type: COMP_FLOAT,
            count: values.len(),
            accessor_type: "VEC2",
            min: None,
            max: None,
        });
        idx
    }

    fn push_vec3(&mut self, values: &[[f32; 3]], target: Option<u32>, with_bounds: bool) -> usize {
        let mut bytes = Vec::with_capacity(values.len() * 12);
        let mut min_v = [f32::INFINITY; 3];
        let mut max_v = [f32::NEG_INFINITY; 3];
        for &[x, y, z] in values {
            let fx = finite_f32(x, 0.0);
            let fy = finite_f32(y, 0.0);
            let fz = finite_f32(z, 0.0);
            min_v[0] = min_v[0].min(fx);
            min_v[1] = min_v[1].min(fy);
            min_v[2] = min_v[2].min(fz);
            max_v[0] = max_v[0].max(fx);
            max_v[1] = max_v[1].max(fy);
            max_v[2] = max_v[2].max(fz);
            bytes.extend_from_slice(&fx.to_le_bytes());
            bytes.extend_from_slice(&fy.to_le_bytes());
            bytes.extend_from_slice(&fz.to_le_bytes());
        }
        let view = self.push_bytes_view(&bytes, target);
        let idx = self.accessors.len();
        self.accessors.push(GltfAccessor {
            buffer_view: view,
            byte_offset: None,
            component_type: COMP_FLOAT,
            count: values.len(),
            accessor_type: "VEC3",
            min: if with_bounds && !values.is_empty() {
                Some(min_v.to_vec())
            } else {
                None
            },
            max: if with_bounds && !values.is_empty() {
                Some(max_v.to_vec())
            } else {
                None
            },
        });
        idx
    }

    fn push_vec4_f32(&mut self, values: &[[f32; 4]], target: Option<u32>) -> usize {
        let mut bytes = Vec::with_capacity(values.len() * 16);
        for &[x, y, z, w] in values {
            bytes.extend_from_slice(&finite_f32(x, 0.0).to_le_bytes());
            bytes.extend_from_slice(&finite_f32(y, 0.0).to_le_bytes());
            bytes.extend_from_slice(&finite_f32(z, 0.0).to_le_bytes());
            bytes.extend_from_slice(&finite_f32(w, 0.0).to_le_bytes());
        }
        let view = self.push_bytes_view(&bytes, target);
        let idx = self.accessors.len();
        self.accessors.push(GltfAccessor {
            buffer_view: view,
            byte_offset: None,
            component_type: COMP_FLOAT,
            count: values.len(),
            accessor_type: "VEC4",
            min: None,
            max: None,
        });
        idx
    }

    fn push_vec4_u16(&mut self, values: &[[u16; 4]], target: Option<u32>) -> usize {
        let mut bytes = Vec::with_capacity(values.len() * 8);
        for &[a, b, c, d] in values {
            bytes.extend_from_slice(&a.to_le_bytes());
            bytes.extend_from_slice(&b.to_le_bytes());
            bytes.extend_from_slice(&c.to_le_bytes());
            bytes.extend_from_slice(&d.to_le_bytes());
        }
        let view = self.push_bytes_view(&bytes, target);
        let idx = self.accessors.len();
        self.accessors.push(GltfAccessor {
            buffer_view: view,
            byte_offset: None,
            component_type: COMP_UNSIGNED_SHORT,
            count: values.len(),
            accessor_type: "VEC4",
            min: None,
            max: None,
        });
        idx
    }

    fn push_u32_indices(&mut self, indices: &[[u32; 3]]) -> usize {
        let mut bytes = Vec::with_capacity(indices.len() * 12);
        for &[a, b, c] in indices {
            bytes.extend_from_slice(&a.to_le_bytes());
            bytes.extend_from_slice(&b.to_le_bytes());
            bytes.extend_from_slice(&c.to_le_bytes());
        }
        let view = self.push_bytes_view(&bytes, Some(TARGET_ELEMENT_ARRAY_BUFFER));
        let idx = self.accessors.len();
        self.accessors.push(GltfAccessor {
            buffer_view: view,
            byte_offset: None,
            component_type: COMP_UNSIGNED_INT,
            count: indices.len() * 3,
            accessor_type: "SCALAR",
            min: None,
            max: None,
        });
        idx
    }

    fn push_mat4(&mut self, mats: &[Mat4]) -> usize {
        let mut bytes = Vec::with_capacity(mats.len() * 64);
        for m in mats {
            for f in m.to_cols_array() {
                bytes.extend_from_slice(&finite_f32(f, 0.0).to_le_bytes());
            }
        }
        let view = self.push_bytes_view(&bytes, None);
        let idx = self.accessors.len();
        self.accessors.push(GltfAccessor {
            buffer_view: view,
            byte_offset: None,
            component_type: COMP_FLOAT,
            count: mats.len(),
            accessor_type: "MAT4",
            min: None,
            max: None,
        });
        idx
    }
}

#[inline]
fn finite_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

fn sanitize_vec3(v: Vec3, fallback: Vec3) -> [f32; 3] {
    [
        finite_f32(v.x, fallback.x),
        finite_f32(v.y, fallback.y),
        finite_f32(v.z, fallback.z),
    ]
}

fn sanitize_quat(q: Quat) -> [f32; 4] {
    let n = if q.is_finite() && q.length_squared() > 1e-12 {
        q.normalize()
    } else {
        Quat::IDENTITY
    };
    [n.x, n.y, n.z, n.w]
}

fn pivot_adjusted_trs(pos: Vec3, rot: Quat, scale: Vec3, pivot: Vec3) -> (Vec3, Quat, Vec3) {
    let r = if rot.is_finite() && rot.length_squared() > 1e-12 {
        rot.normalize()
    } else {
        Quat::IDENTITY
    };
    let s = Vec3::new(
        finite_f32(scale.x, 1.0),
        finite_f32(scale.y, 1.0),
        finite_f32(scale.z, 1.0),
    );
    let p = Vec3::new(
        finite_f32(pos.x, 0.0),
        finite_f32(pos.y, 0.0),
        finite_f32(pos.z, 0.0),
    );
    let t = if pivot.length_squared() > 1e-12 {
        p + pivot - (r * (s * pivot))
    } else {
        p
    };
    (t, r, s)
}

fn look_rotation_export(forward: Vec3, up_hint: Vec3) -> Quat {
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

fn simulate_bounce_export(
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

fn eval_local_anim_trs(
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
                let wave =
                    (t * freq_hz * std::f32::consts::TAU + phase_deg.to_radians()).sin() * *amplitude;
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
                        rot = look_rotation_export(tangent, Vec3::Y);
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
                pos = simulate_bounce_export(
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

fn topo_order(parents: &[Option<usize>]) -> Vec<usize> {
    fn visit(i: usize, parents: &[Option<usize>], state: &mut [u8], out: &mut Vec<usize>) {
        if state[i] != 0 {
            return;
        }
        state[i] = 1;
        if let Some(p) = parents[i] {
            if state[p] == 0 {
                visit(p, parents, state, out);
            }
        }
        state[i] = 2;
        out.push(i);
    }

    let n = parents.len();
    let mut state = vec![0u8; n];
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        if state[i] == 0 {
            visit(i, parents, &mut state, &mut out);
        }
    }
    out
}

struct EvaluatedNodeHierarchy {
    local_trs: Vec<(Vec3, Quat, Vec3)>,
    world_mats: Vec<Mat4>,
    world_positions: HashMap<String, Vec3>,
    effective_visible: Vec<bool>,
}

fn evaluate_scene_hierarchy(
    scene: &Scene,
    parent_indices: &[Option<usize>],
    order: &[usize],
    t: f32,
) -> EvaluatedNodeHierarchy {
    let n = scene.nodes.len();
    let mut raw_trs = vec![(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE); n];
    let mut local_trs = vec![(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE); n];
    let mut local_mats = vec![Mat4::IDENTITY; n];
    let mut world_mats = vec![Mat4::IDENTITY; n];
    let mut look_ats: Vec<Option<String>> = vec![None; n];
    let mut effective_visible = vec![true; n];

    for &i in order {
        let node = &scene.nodes[i];
        let tr = &node.transform;
        let (pos, rot, scale, look_at) =
            eval_local_anim_trs(tr.position, tr.rotation_deg, tr.scale, &node.anim, t);
        raw_trs[i] = (pos, rot, scale);
        let adj = pivot_adjusted_trs(pos, rot, scale, tr.pivot);
        local_trs[i] = adj;
        local_mats[i] = Mat4::from_scale_rotation_translation(adj.2, adj.1, adj.0);
        look_ats[i] = look_at;

        let (p_world, p_vis) = match parent_indices[i] {
            Some(p) => (world_mats[p], effective_visible[p]),
            None => (Mat4::IDENTITY, true),
        };
        world_mats[i] = p_world * local_mats[i];
        effective_visible[i] = node.visible && p_vis;
    }

    let mut world_positions: HashMap<String, Vec3> = scene
        .nodes
        .iter()
        .enumerate()
        .map(|(i, node)| (node.name.clone(), world_mats[i].w_axis.truncate()))
        .collect();

    if look_ats.iter().any(|l| l.is_some()) {
        let cam_pos =
            sample_track_vec3(&scene.camera.pos_keys, t, scene.camera.position, LoopMode::Once);
        let mut dirty = vec![false; n];
        for &i in order {
            let mut need_recompute = parent_indices[i].map(|p| dirty[p]).unwrap_or(false);
            if need_recompute {
                let p_world = parent_indices[i].map(|p| world_mats[p]).unwrap_or(Mat4::IDENTITY);
                world_mats[i] = p_world * local_mats[i];
            }
            if let Some(target_name) = &look_ats[i] {
                let target_pos = world_positions.get(target_name).copied().or_else(|| {
                    if target_name.eq_ignore_ascii_case("camera") {
                        Some(cam_pos)
                    } else {
                        None
                    }
                });
                if let Some(tp) = target_pos {
                    let node_pos = world_mats[i].w_axis.truncate();
                    let dir = tp - node_pos;
                    if dir.length_squared() > 1e-8 {
                        let desired_world_rot = look_rotation_export(dir, Vec3::Y);
                        let local_rot = match parent_indices[i] {
                            Some(p) => {
                                let (_, p_rot, _) = world_mats[p].to_scale_rotation_translation();
                                (p_rot.inverse() * desired_world_rot).normalize()
                            }
                            None => desired_world_rot,
                        };
                        let (pos, _, scale) = raw_trs[i];
                        let adj =
                            pivot_adjusted_trs(pos, local_rot, scale, scene.nodes[i].transform.pivot);
                        local_trs[i] = adj;
                        local_mats[i] = Mat4::from_scale_rotation_translation(adj.2, adj.1, adj.0);
                        let p_world =
                            parent_indices[i].map(|p| world_mats[p]).unwrap_or(Mat4::IDENTITY);
                        world_mats[i] = p_world * local_mats[i];
                        need_recompute = true;
                    }
                }
            }
            if need_recompute {
                dirty[i] = true;
                world_positions.insert(
                    scene.nodes[i].name.clone(),
                    world_mats[i].w_axis.truncate(),
                );
            }
        }
    }

    EvaluatedNodeHierarchy {
        local_trs,
        world_mats,
        world_positions,
        effective_visible,
    }
}

fn node_is_animated(anim: &NodeAnimation) -> bool {
    !anim.pos.is_empty()
        || !anim.rot_deg.is_empty()
        || !anim.scale.is_empty()
        || !anim.modifiers.is_empty()
}

fn build_gltf_material(mat: &Material) -> GltfMaterial {
    let alpha = finite_f32(mat.opacity, 1.0).clamp(0.0, 1.0);
    let color = [
        finite_f32(mat.color[0], 0.8).clamp(0.0, 1.0),
        finite_f32(mat.color[1], 0.8).clamp(0.0, 1.0),
        finite_f32(mat.color[2], 0.8).clamp(0.0, 1.0),
        alpha,
    ];
    let emissive = [
        finite_f32(mat.emissive[0], 0.0).clamp(0.0, 1.0),
        finite_f32(mat.emissive[1], 0.0).clamp(0.0, 1.0),
        finite_f32(mat.emissive[2], 0.0).clamp(0.0, 1.0),
    ];
    let has_emissive = emissive[0] > 0.0 || emissive[1] > 0.0 || emissive[2] > 0.0;
    GltfMaterial {
        name: if mat.name.is_empty() {
            None
        } else {
            Some(mat.name.clone())
        },
        pbr_metallic_roughness: GltfPbrMetallicRoughness {
            base_color_factor: color,
            metallic_factor: finite_f32(mat.metallic, 0.0).clamp(0.0, 1.0),
            roughness_factor: finite_f32(mat.roughness, 0.5).clamp(0.0, 1.0),
        },
        emissive_factor: if has_emissive { Some(emissive) } else { None },
        alpha_mode: if alpha < 0.999 { Some("BLEND") } else { None },
    }
}

fn append_mesh_to_gltf(
    mesh: &Mesh,
    name: &str,
    joint_count: usize,
    bin: &mut BinBuilder,
    materials: &mut Vec<GltfMaterial>,
    meshes: &mut Vec<GltfMesh>,
) -> Option<usize> {
    if mesh.positions.is_empty() || mesh.indices.is_empty() {
        return None;
    }

    let vcount = mesh.positions.len();
    let positions: Vec<[f32; 3]> = mesh
        .positions
        .iter()
        .map(|&p| sanitize_vec3(p, Vec3::ZERO))
        .collect();
    let normals: Vec<[f32; 3]> = (0..vcount)
        .map(|i| {
            let n = mesh.normals.get(i).copied().unwrap_or(Vec3::Y);
            let nn = if n.is_finite() && n.length_squared() > 1e-12 {
                n.normalize()
            } else {
                Vec3::Y
            };
            [nn.x, nn.y, nn.z]
        })
        .collect();
    let uvs: Vec<[f32; 2]> = (0..vcount)
        .map(|i| {
            let uv = mesh.uvs.get(i).copied().unwrap_or(Vec2::ZERO);
            [finite_f32(uv.x, 0.0), finite_f32(uv.y, 0.0)]
        })
        .collect();

    let pos_acc = bin.push_vec3(&positions, Some(TARGET_ARRAY_BUFFER), true);
    let nrm_acc = bin.push_vec3(&normals, Some(TARGET_ARRAY_BUFFER), false);
    let uv_acc = bin.push_vec2(&uvs, Some(TARGET_ARRAY_BUFFER));
    let idx_acc = bin.push_u32_indices(&mesh.indices);

    let mut attributes = BTreeMap::new();
    attributes.insert("POSITION".to_string(), pos_acc);
    attributes.insert("NORMAL".to_string(), nrm_acc);
    attributes.insert("TEXCOORD_0".to_string(), uv_acc);

    if mesh.colors.len() == vcount {
        let colors: Vec<[f32; 3]> = mesh
            .colors
            .iter()
            .map(|&c| {
                [
                    finite_f32(c[0], 1.0).clamp(0.0, 1.0),
                    finite_f32(c[1], 1.0).clamp(0.0, 1.0),
                    finite_f32(c[2], 1.0).clamp(0.0, 1.0),
                ]
            })
            .collect();
        let col_acc = bin.push_vec3(&colors, Some(TARGET_ARRAY_BUFFER), false);
        attributes.insert("COLOR_0".to_string(), col_acc);
    }

    if joint_count > 0 && mesh.joints.len() == vcount && mesh.weights.len() == vcount {
        let max_j = (joint_count - 1) as u16;
        let joints: Vec<[u16; 4]> = mesh
            .joints
            .iter()
            .map(|j| [j[0].min(max_j), j[1].min(max_j), j[2].min(max_j), j[3].min(max_j)])
            .collect();
        let weights: Vec<[f32; 4]> = mesh
            .weights
            .iter()
            .map(|w| {
                let c = [
                    finite_f32(w[0], 0.0).max(0.0),
                    finite_f32(w[1], 0.0).max(0.0),
                    finite_f32(w[2], 0.0).max(0.0),
                    finite_f32(w[3], 0.0).max(0.0),
                ];
                let sum = c[0] + c[1] + c[2] + c[3];
                if sum > 1e-6 {
                    [c[0] / sum, c[1] / sum, c[2] / sum, c[3] / sum]
                } else {
                    [1.0, 0.0, 0.0, 0.0]
                }
            })
            .collect();
        let j_acc = bin.push_vec4_u16(&joints, Some(TARGET_ARRAY_BUFFER));
        let w_acc = bin.push_vec4_f32(&weights, Some(TARGET_ARRAY_BUFFER));
        attributes.insert("JOINTS_0".to_string(), j_acc);
        attributes.insert("WEIGHTS_0".to_string(), w_acc);
    }

    let mut targets = Vec::new();
    let mut initial_weights = Vec::new();
    for mt in &mesh.morph_targets {
        if mt.deltas.len() == vcount {
            let deltas: Vec<[f32; 3]> = mt
                .deltas
                .iter()
                .map(|&d| sanitize_vec3(d, Vec3::ZERO))
                .collect();
            let d_acc = bin.push_vec3(&deltas, Some(TARGET_ARRAY_BUFFER), true);
            let mut tmap = BTreeMap::new();
            tmap.insert("POSITION".to_string(), d_acc);
            targets.push(tmap);
            initial_weights.push(0.0);
        }
    }

    let mat_idx = materials.len();
    materials.push(build_gltf_material(&mesh.material));

    let mesh_idx = meshes.len();
    meshes.push(GltfMesh {
        name: Some(name.to_string()),
        primitives: vec![GltfPrimitive {
            attributes,
            indices: Some(idx_acc),
            material: Some(mat_idx),
            mode: 4, // TRIANGLES
            targets,
        }],
        weights: initial_weights,
    });
    Some(mesh_idx)
}

/// Encodes a `Scene` into a valid glTF 2.0 Binary (`.glb`) byte buffer with full hierarchy,
/// PBR materials, skeletal skins, morph targets, and sampled animations.
pub fn encode_glb_bytes(scene: &Scene) -> Result<Vec<u8>, String> {
    let n = scene.nodes.len();
    let index_by_name: HashMap<&str, usize> = scene
        .nodes
        .iter()
        .enumerate()
        .map(|(i, node)| (node.name.as_str(), i))
        .collect();
    let parent_indices: Vec<Option<usize>> = scene
        .nodes
        .iter()
        .map(|node| {
            node.parent
                .as_deref()
                .and_then(|p| index_by_name.get(p).copied())
        })
        .collect();
    let order = topo_order(&parent_indices);
    let mut rank = vec![0usize; n];
    for (r, &idx) in order.iter().enumerate() {
        rank[idx] = r;
    }
    // Cycle-safe parent links for glTF node tree
    let tree_parents: Vec<Option<usize>> = (0..n)
        .map(|i| match parent_indices[i] {
            Some(p) if rank[p] < rank[i] => Some(p),
            _ => None,
        })
        .collect();

    let eval0 = evaluate_scene_hierarchy(scene, &parent_indices, &order, 0.0);

    let mut bin = BinBuilder::new();
    let mut gltf_nodes: Vec<GltfNode> = Vec::with_capacity(n);
    let mut root_node_indices: Vec<usize> = Vec::new();
    let mut meshes: Vec<GltfMesh> = Vec::new();
    let mut materials: Vec<GltfMaterial> = Vec::new();
    let mut skins: Vec<GltfSkin> = Vec::new();

    // 1. Create glTF nodes for all SceneNodes
    for (i, node) in scene.nodes.iter().enumerate() {
        let (t0, r0, s0) = eval0.local_trs[i];
        gltf_nodes.push(GltfNode {
            name: Some(node.name.clone()),
            children: Vec::new(),
            mesh: None,
            skin: None,
            translation: Some(sanitize_vec3(t0, Vec3::ZERO)),
            rotation: Some(sanitize_quat(r0)),
            scale: Some(sanitize_vec3(s0, Vec3::ONE)),
        });
    }

    for i in 0..n {
        if let Some(p) = tree_parents[i] {
            gltf_nodes[p].children.push(i);
        } else {
            root_node_indices.push(i);
        }
    }

    // Track skinned armatures attached to nodes: (owner_node_idx, armature_idx, bone_gltf_nodes, bone_parents, bone_order)
    struct ExportedArmature {
        owner_node: usize,
        armature_idx: usize,
        bone_gltf_nodes: Vec<usize>,
        bone_parents: Vec<Option<usize>>,
        bone_order: Vec<usize>,
    }
    let mut exported_armatures: Vec<ExportedArmature> = Vec::new();

    // 2. Attach meshes & skins
    for (i, node) in scene.nodes.iter().enumerate() {
        if !eval0.effective_visible[i] {
            continue;
        }
        let Some(mesh) = &node.mesh else {
            continue;
        };

        let mut attached_skin: Option<usize> = None;
        let mut joint_count = 0usize;

        if let Some(arm_name) = &node.armature {
            if let Some((arm_idx, arm)) = scene
                .armatures
                .iter()
                .enumerate()
                .find(|(_, a)| &a.name == arm_name)
            {
                let has_skin_weights = !arm.bones.is_empty()
                    && mesh.joints.len() == mesh.positions.len()
                    && mesh.weights.len() == mesh.positions.len();

                if has_skin_weights {
                    let b_count = arm.bones.len();
                    let b_name_map: HashMap<&str, usize> = arm
                        .bones
                        .iter()
                        .enumerate()
                        .map(|(bi, b)| (b.name.as_str(), bi))
                        .collect();
                    let b_parents: Vec<Option<usize>> = arm
                        .bones
                        .iter()
                        .map(|b| {
                            b.parent
                                .as_deref()
                                .and_then(|pn| b_name_map.get(pn).copied())
                        })
                        .collect();
                    let b_order = topo_order(&b_parents);

                    // Compute bind-pose inverse matrices
                    let mut bind_world = vec![Mat4::IDENTITY; b_count];
                    for &bi in &b_order {
                        let b = &arm.bones[bi];
                        let local = Mat4::from_rotation_translation(
                            euler_deg_to_quat(b.rest_rot_deg).normalize(),
                            b.rest_pos,
                        );
                        bind_world[bi] = match b_parents[bi] {
                            Some(p) => bind_world[p] * local,
                            None => local,
                        };
                    }
                    let inv_bind: Vec<Mat4> = bind_world.iter().map(|m| m.inverse()).collect();
                    let ibm_acc = bin.push_mat4(&inv_bind);

                    // Compute t=0 pose in owner-local space
                    let owner_world = eval0.world_mats[i];
                    let local_targets = compute_armature_local_targets(
                        owner_world,
                        &eval0.world_positions,
                    );
                    let (pose_world, _) = arm.compute_skin_matrices(0.0, &local_targets);

                    let base_gltf_idx = gltf_nodes.len();
                    let mut bone_gltf_nodes = Vec::with_capacity(b_count);
                    for bi in 0..b_count {
                        let local_mat = match b_parents[bi] {
                            Some(p) => pose_world[p].inverse() * pose_world[bi],
                            None => pose_world[bi],
                        };
                        let (bs, br, bt) = local_mat.to_scale_rotation_translation();
                        let g_idx = gltf_nodes.len();
                        bone_gltf_nodes.push(g_idx);
                        gltf_nodes.push(GltfNode {
                            name: Some(format!("{}_{}", arm.name, arm.bones[bi].name)),
                            children: Vec::new(),
                            mesh: None,
                            skin: None,
                            translation: Some(sanitize_vec3(bt, Vec3::ZERO)),
                            rotation: Some(sanitize_quat(br)),
                            scale: Some(sanitize_vec3(bs, Vec3::ONE)),
                        });
                    }
                    for bi in 0..b_count {
                        let g_idx = base_gltf_idx + bi;
                        if let Some(bp) = b_parents[bi] {
                            gltf_nodes[base_gltf_idx + bp].children.push(g_idx);
                        } else {
                            // Root bone attached as child of mesh node so skin local space matches
                            gltf_nodes[i].children.push(g_idx);
                        }
                    }

                    let skin_idx = skins.len();
                    skins.push(GltfSkin {
                        name: Some(arm.name.clone()),
                        inverse_bind_matrices: Some(ibm_acc),
                        joints: bone_gltf_nodes.clone(),
                    });
                    attached_skin = Some(skin_idx);
                    joint_count = b_count;

                    exported_armatures.push(ExportedArmature {
                        owner_node: i,
                        armature_idx: arm_idx,
                        bone_gltf_nodes,
                        bone_parents: b_parents,
                        bone_order: b_order,
                    });
                }
            }
        }

        if let Some(mesh_idx) = append_mesh_to_gltf(
            mesh,
            &node.name,
            joint_count,
            &mut bin,
            &mut materials,
            &mut meshes,
        ) {
            gltf_nodes[i].mesh = Some(mesh_idx);
            gltf_nodes[i].skin = attached_skin;
        }
    }

    // 3. Animations across [0, scene.duration] at scene.fps
    let mut animations: Vec<GltfAnimation> = Vec::new();
    let animated_nodes: Vec<usize> = (0..n)
        .filter(|&i| node_is_animated(&scene.nodes[i].anim))
        .collect();
    let animated_morph_nodes: Vec<usize> = (0..n)
        .filter(|&i| {
            gltf_nodes[i].mesh.is_some()
                && !scene.nodes[i].anim.morphs.is_empty()
                && scene.nodes[i]
                    .mesh
                    .as_ref()
                    .map(|m| !m.morph_targets.is_empty())
                    .unwrap_or(false)
        })
        .collect();

    let has_any_anim = !animated_nodes.is_empty()
        || !animated_morph_nodes.is_empty()
        || !exported_armatures.is_empty();

    if has_any_anim && scene.duration > 1e-5 {
        let fps = scene.fps.max(1) as f32;
        let steps = ((scene.duration * fps).ceil() as usize).max(2);
        let times: Vec<f32> = (0..steps)
            .map(|k| scene.duration * (k as f32 / (steps - 1) as f32))
            .collect();

        // Pre-sample scene hierarchy at every time step
        let eval_frames: Vec<EvaluatedNodeHierarchy> = times
            .iter()
            .map(|&t| evaluate_scene_hierarchy(scene, &parent_indices, &order, t))
            .collect();

        let time_acc = bin.push_f32_scalar(&times, true);
        let mut samplers: Vec<GltfAnimationSampler> = Vec::new();
        let mut channels: Vec<GltfAnimationChannel> = Vec::new();

        // 3a. Node TRS channels
        for &ni in &animated_nodes {
            let mut trans_data = Vec::with_capacity(steps);
            let mut rot_data = Vec::with_capacity(steps);
            let mut scale_data = Vec::with_capacity(steps);
            let mut prev_q = Quat::IDENTITY;

            for (fi, frame) in eval_frames.iter().enumerate() {
                let (t_v, mut r_v, s_v) = frame.local_trs[ni];
                if fi > 0 && r_v.dot(prev_q) < 0.0 {
                    r_v = -r_v;
                }
                prev_q = r_v;
                trans_data.push(sanitize_vec3(t_v, Vec3::ZERO));
                rot_data.push(sanitize_quat(r_v));
                scale_data.push(sanitize_vec3(s_v, Vec3::ONE));
            }

            let t_acc = bin.push_vec3(&trans_data, None, false);
            let r_acc = bin.push_vec4_f32(&rot_data, None);
            let s_acc = bin.push_vec3(&scale_data, None, false);

            let s_t = samplers.len();
            samplers.push(GltfAnimationSampler {
                input: time_acc,
                interpolation: "LINEAR",
                output: t_acc,
            });
            channels.push(GltfAnimationChannel {
                sampler: s_t,
                target: GltfAnimationTarget {
                    node: ni,
                    path: "translation",
                },
            });

            let s_r = samplers.len();
            samplers.push(GltfAnimationSampler {
                input: time_acc,
                interpolation: "LINEAR",
                output: r_acc,
            });
            channels.push(GltfAnimationChannel {
                sampler: s_r,
                target: GltfAnimationTarget {
                    node: ni,
                    path: "rotation",
                },
            });

            let s_s = samplers.len();
            samplers.push(GltfAnimationSampler {
                input: time_acc,
                interpolation: "LINEAR",
                output: s_acc,
            });
            channels.push(GltfAnimationChannel {
                sampler: s_s,
                target: GltfAnimationTarget {
                    node: ni,
                    path: "scale",
                },
            });
        }

        // 3b. Morph target weight channels
        for &ni in &animated_morph_nodes {
            let node = &scene.nodes[ni];
            let Some(mesh) = &node.mesh else { continue };
            let m_count = mesh.morph_targets.len();
            let mut weights_flat = Vec::with_capacity(steps * m_count);
            for &t in &times {
                for mt in &mesh.morph_targets {
                    let w = node
                        .anim
                        .morphs
                        .get(&mt.name)
                        .map(|keys| sample_track_f32(keys, t, 0.0, node.anim.loop_mode))
                        .unwrap_or(0.0);
                    weights_flat.push(finite_f32(w, 0.0));
                }
            }
            let w_acc = bin.push_f32_scalar(&weights_flat, false);
            let s_w = samplers.len();
            samplers.push(GltfAnimationSampler {
                input: time_acc,
                interpolation: "LINEAR",
                output: w_acc,
            });
            channels.push(GltfAnimationChannel {
                sampler: s_w,
                target: GltfAnimationTarget {
                    node: ni,
                    path: "weights",
                },
            });
        }

        // 3c. Skeletal bone TRS channels (captures FK + 2-bone analytic IK)
        for ea in &exported_armatures {
            let arm = &scene.armatures[ea.armature_idx];
            let arm_animated = !arm.ik_constraints.is_empty()
                || arm.bones.iter().any(|b| node_is_animated(&b.anim));
            if !arm_animated {
                continue;
            }
            let b_count = arm.bones.len();
            let mut bone_trans: Vec<Vec<[f32; 3]>> = vec![Vec::with_capacity(steps); b_count];
            let mut bone_rots: Vec<Vec<[f32; 4]>> = vec![Vec::with_capacity(steps); b_count];
            let mut bone_scales: Vec<Vec<[f32; 3]>> = vec![Vec::with_capacity(steps); b_count];
            let mut prev_quats = vec![Quat::IDENTITY; b_count];

            for (fi, &t) in times.iter().enumerate() {
                let frame = &eval_frames[fi];
                let local_targets = compute_armature_local_targets(
                    frame.world_mats[ea.owner_node],
                    &frame.world_positions,
                );
                let (pose_world, _) = arm.compute_skin_matrices(t, &local_targets);

                for &bi in &ea.bone_order {
                    let local_mat = match ea.bone_parents[bi] {
                        Some(p) => pose_world[p].inverse() * pose_world[bi],
                        None => pose_world[bi],
                    };
                    let (bs, mut br, bt) = local_mat.to_scale_rotation_translation();
                    if fi > 0 && br.dot(prev_quats[bi]) < 0.0 {
                        br = -br;
                    }
                    prev_quats[bi] = br;
                    bone_trans[bi].push(sanitize_vec3(bt, Vec3::ZERO));
                    bone_rots[bi].push(sanitize_quat(br));
                    bone_scales[bi].push(sanitize_vec3(bs, Vec3::ONE));
                }
            }

            for bi in 0..b_count {
                let g_node = ea.bone_gltf_nodes[bi];
                let t_acc = bin.push_vec3(&bone_trans[bi], None, false);
                let r_acc = bin.push_vec4_f32(&bone_rots[bi], None);
                let s_acc = bin.push_vec3(&bone_scales[bi], None, false);

                let st = samplers.len();
                samplers.push(GltfAnimationSampler {
                    input: time_acc,
                    interpolation: "LINEAR",
                    output: t_acc,
                });
                channels.push(GltfAnimationChannel {
                    sampler: st,
                    target: GltfAnimationTarget {
                        node: g_node,
                        path: "translation",
                    },
                });

                let sr = samplers.len();
                samplers.push(GltfAnimationSampler {
                    input: time_acc,
                    interpolation: "LINEAR",
                    output: r_acc,
                });
                channels.push(GltfAnimationChannel {
                    sampler: sr,
                    target: GltfAnimationTarget {
                        node: g_node,
                        path: "rotation",
                    },
                });

                let ss = samplers.len();
                samplers.push(GltfAnimationSampler {
                    input: time_acc,
                    interpolation: "LINEAR",
                    output: s_acc,
                });
                channels.push(GltfAnimationChannel {
                    sampler: ss,
                    target: GltfAnimationTarget {
                        node: g_node,
                        path: "scale",
                    },
                });
            }
        }

        if !channels.is_empty() {
            animations.push(GltfAnimation {
                name: Some("Animation".to_string()),
                channels,
                samplers,
            });
        }
    }

    bin.pad4();
    let has_bin = !bin.data.is_empty();
    let buffers = if has_bin {
        vec![GltfBuffer {
            byte_length: bin.data.len(),
        }]
    } else {
        Vec::new()
    };

    let scenes = if root_node_indices.is_empty() {
        Vec::new()
    } else {
        vec![GltfScene {
            nodes: root_node_indices,
        }]
    };

    let root = GltfRoot {
        asset: GltfAsset {
            version: "2.0",
            generator: "Sonhador 0.1.0",
        },
        scene: if scenes.is_empty() { None } else { Some(0) },
        scenes,
        nodes: gltf_nodes,
        meshes,
        materials,
        skins,
        animations,
        accessors: bin.accessors,
        buffer_views: bin.buffer_views,
        buffers,
    };

    let mut json_bytes = serde_json::to_vec(&root)
        .map_err(|e| format!("Failed to serialize glTF JSON: {e}"))?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(0x20); // space padding required by GLB spec
    }

    let json_chunk_len = json_bytes.len() as u32;
    let bin_chunk_len = bin.data.len() as u32;
    let total_len: u32 =
        12 + 8 + json_chunk_len + if has_bin { 8 + bin_chunk_len } else { 0 };

    let mut out = Vec::with_capacity(total_len as usize);
    out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    out.extend_from_slice(&GLB_VERSION.to_le_bytes());
    out.extend_from_slice(&total_len.to_le_bytes());

    out.extend_from_slice(&json_chunk_len.to_le_bytes());
    out.extend_from_slice(&CHUNK_JSON.to_le_bytes());
    out.extend_from_slice(&json_bytes);

    if has_bin {
        out.extend_from_slice(&bin_chunk_len.to_le_bytes());
        out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
        out.extend_from_slice(&bin.data);
    }

    Ok(out)
}

fn compute_armature_local_targets(
    owner_world: Mat4,
    world_positions: &HashMap<String, Vec3>,
) -> HashMap<String, Vec3> {
    if owner_world.determinant().abs() > 1e-8 && owner_world != Mat4::IDENTITY {
        let inv_ow = owner_world.inverse();
        world_positions
            .iter()
            .map(|(k, &v)| (k.clone(), inv_ow.transform_point3(v)))
            .collect()
    } else {
        world_positions.clone()
    }
}

/// Evaluates and exports a `Scene` as a glTF 2.0 Binary (`.glb`) file with animations.
pub fn export_glb(scene: &Scene, path: &Path) -> Result<(), String> {
    let bytes = encode_glb_bytes(scene)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory {}: {e}", parent.display()))?;
        }
    }
    std::fs::write(path, &bytes)
        .map_err(|e| format!("Failed to write GLB file {}: {e}", path.display()))
}

// ============================================================================
// 2. Wavefront OBJ + Companion MTL Exporter
// ============================================================================

fn sanitize_ident(raw: &str, fallback: &str) -> String {
    let s: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() {
        fallback.to_string()
    } else {
        s
    }
}

/// Evaluates the scene at `time` and exports a Wavefront `.obj` mesh + companion `.mtl` file.
pub fn export_obj(scene: &Scene, time: f32, path: &Path) -> Result<(), String> {
    let eval = scene.evaluate(time);
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory {}: {e}", parent.display()))?;
        }
    }

    let mtl_path = path.with_extension("mtl");
    let mtl_filename = mtl_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("materials.mtl");

    let mut obj = String::with_capacity(4096);
    let mut mtl = String::with_capacity(1024);

    let _ = writeln!(obj, "# Sonhador Wavefront OBJ Export (t = {:.4}s)", time);
    let _ = writeln!(obj, "mtllib {}", mtl_filename);
    let _ = writeln!(mtl, "# Sonhador Companion MTL Export (t = {:.4}s)", time);

    let mut v_offset = 1usize;
    let mut vt_offset = 1usize;
    let mut vn_offset = 1usize;
    let mut used_mat_names: HashMap<String, usize> = HashMap::new();

    for (inst_idx, inst) in eval.instances.iter().enumerate() {
        let world_mesh = inst.mesh.transformed(inst.world_matrix);
        if world_mesh.positions.is_empty() || world_mesh.indices.is_empty() {
            continue;
        }

        let obj_name = sanitize_ident(&inst.name, &format!("object_{inst_idx}"));
        let base_mat = sanitize_ident(&inst.material.name, &format!("mat_{inst_idx}"));
        let count = used_mat_names.entry(base_mat.clone()).or_insert(0);
        let mat_name = if *count == 0 {
            base_mat.clone()
        } else {
            format!("{}_{}", base_mat, *count)
        };
        *count += 1;

        // Write companion MTL entry
        let mat = &inst.material;
        let f0 = Vec3::splat(0.04).lerp(Vec3::from(mat.color), mat.metallic.clamp(0.0, 1.0));
        let ks = f0 * (1.0 - mat.roughness.clamp(0.0, 1.0) * 0.7);
        let ns = ((1.0 - mat.roughness.clamp(0.0, 0.98)) * 200.0).max(2.0);
        let _ = writeln!(mtl, "\nnewmtl {}", mat_name);
        let _ = writeln!(
            mtl,
            "Kd {:.6} {:.6} {:.6}",
            mat.color[0], mat.color[1], mat.color[2]
        );
        let _ = writeln!(mtl, "Ks {:.6} {:.6} {:.6}", ks.x, ks.y, ks.z);
        let _ = writeln!(
            mtl,
            "Ke {:.6} {:.6} {:.6}",
            mat.emissive[0], mat.emissive[1], mat.emissive[2]
        );
        let _ = writeln!(mtl, "Ns {:.2}", ns);
        let _ = writeln!(mtl, "d {:.6}", mat.opacity.clamp(0.0, 1.0));
        let _ = writeln!(mtl, "illum 2");

        // Write OBJ object
        let _ = writeln!(obj, "\no {}", obj_name);
        let _ = writeln!(obj, "usemtl {}", mat_name);

        let vcount = world_mesh.positions.len();
        for p in &world_mesh.positions {
            let _ = writeln!(
                obj,
                "v {:.6} {:.6} {:.6}",
                finite_f32(p.x, 0.0),
                finite_f32(p.y, 0.0),
                finite_f32(p.z, 0.0)
            );
        }
        for i in 0..vcount {
            let uv = world_mesh.uvs.get(i).copied().unwrap_or(Vec2::ZERO);
            let _ = writeln!(
                obj,
                "vt {:.6} {:.6}",
                finite_f32(uv.x, 0.0),
                finite_f32(uv.y, 0.0)
            );
        }
        for i in 0..vcount {
            let n = world_mesh
                .normals
                .get(i)
                .copied()
                .unwrap_or(Vec3::Y)
                .normalize_or_zero();
            let nn = if n.length_squared() > 1e-12 {
                n
            } else {
                Vec3::Y
            };
            let _ = writeln!(obj, "vn {:.6} {:.6} {:.6}", nn.x, nn.y, nn.z);
        }

        for &[a, b, c] in &world_mesh.indices {
            let ia = a as usize;
            let ib = b as usize;
            let ic = c as usize;
            if ia < vcount && ib < vcount && ic < vcount {
                let _ = writeln!(
                    obj,
                    "f {}/{}/{} {}/{}/{} {}/{}/{}",
                    v_offset + ia,
                    vt_offset + ia,
                    vn_offset + ia,
                    v_offset + ib,
                    vt_offset + ib,
                    vn_offset + ib,
                    v_offset + ic,
                    vt_offset + ic,
                    vn_offset + ic,
                );
            }
        }

        v_offset += vcount;
        vt_offset += vcount;
        vn_offset += vcount;
    }

    std::fs::write(&mtl_path, mtl.as_bytes())
        .map_err(|e| format!("Failed to write MTL file {}: {e}", mtl_path.display()))?;
    std::fs::write(path, obj.as_bytes())
        .map_err(|e| format!("Failed to write OBJ file {}: {e}", path.display()))
}

// ============================================================================
// 3. Binary STL Exporter (3D-Print Ready)
// ============================================================================

/// Evaluates the scene at `time` and writes a binary STL file (80-byte header + u32 count + 50B/tri).
pub fn export_stl(scene: &Scene, time: f32, path: &Path) -> Result<(), String> {
    let eval = scene.evaluate(time);
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory {}: {e}", parent.display()))?;
        }
    }

    let mut tris: Vec<[Vec3; 4]> = Vec::new();
    for inst in &eval.instances {
        let world_mesh = inst.mesh.transformed(inst.world_matrix);
        let vcount = world_mesh.positions.len();
        for &[a, b, c] in &world_mesh.indices {
            let (ia, ib, ic) = (a as usize, b as usize, c as usize);
            if ia < vcount && ib < vcount && ic < vcount {
                let p0 = world_mesh.positions[ia];
                let p1 = world_mesh.positions[ib];
                let p2 = world_mesh.positions[ic];
                let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
                tris.push([n, p0, p1, p2]);
            }
        }
    }

    let tri_count: u32 = tris
        .len()
        .try_into()
        .map_err(|_| "Triangle count exceeds u32::MAX for binary STL".to_string())?;

    let mut bytes = Vec::with_capacity(84 + tris.len() * 50);
    let mut header = [0u8; 80];
    let title = format!("Sonhador Binary STL (t={:.3}s)", time);
    let title_bytes = title.as_bytes();
    let copy_len = title_bytes.len().min(80);
    header[..copy_len].copy_from_slice(&title_bytes[..copy_len]);
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(&tri_count.to_le_bytes());

    for [n, p0, p1, p2] in tris {
        for v in [n, p0, p1, p2] {
            bytes.extend_from_slice(&finite_f32(v.x, 0.0).to_le_bytes());
            bytes.extend_from_slice(&finite_f32(v.y, 0.0).to_le_bytes());
            bytes.extend_from_slice(&finite_f32(v.z, 0.0).to_le_bytes());
        }
        bytes.extend_from_slice(&0u16.to_le_bytes());
    }

    let mut file = File::create(path)
        .map_err(|e| format!("Failed to create STL file {}: {e}", path.display()))?;
    file.write_all(&bytes)
        .map_err(|e| format!("Failed to write STL file {}: {e}", path.display()))
}

// ============================================================================
// 4. Technical Engineering SVG Blueprint Exporter (1200x900)
// ============================================================================

#[derive(Clone, Copy)]
enum ViewKind {
    FrontXY,
    SideZY,
    TopXZ,
    Isometric,
}

impl ViewKind {
    fn title(self) -> &'static str {
        match self {
            ViewKind::FrontXY => "FRONT (XY)",
            ViewKind::SideZY => "SIDE (ZY)",
            ViewKind::TopXZ => "TOP (XZ)",
            ViewKind::Isometric => "ISOMETRIC 3D",
        }
    }

    /// Direction pointing toward the viewer (opposite camera look direction).
    fn view_dir(self) -> Vec3 {
        match self {
            ViewKind::FrontXY => Vec3::Z,
            ViewKind::SideZY => Vec3::X,
            ViewKind::TopXZ => Vec3::Y,
            ViewKind::Isometric => Vec3::new(1.0, 0.72, 1.0).normalize(),
        }
    }

    /// Projects a 3D world point to `(u, v_svg_up_down, depth)` in view coordinates.
    /// Higher `depth` means closer to the viewer.
    fn project(self, p: Vec3) -> (f32, f32, f32) {
        match self {
            ViewKind::FrontXY => (p.x, -p.y, p.z),
            ViewKind::SideZY => (-p.z, -p.y, p.x),
            ViewKind::TopXZ => (p.x, p.z, p.y),
            ViewKind::Isometric => {
                let view_dir = self.view_dir();
                let fwd = -view_dir;
                let right = fwd.cross(Vec3::Y).normalize();
                let up = right.cross(fwd).normalize();
                (p.dot(right), -p.dot(up), p.dot(view_dir))
            }
        }
    }
}

struct BlueprintTri {
    pts: [(f32, f32); 3],
    depth: f32,
    fill_hex: String,
    edges: [((f32, f32), (f32, f32), bool); 3], // (p0, p1, draw)
}

fn quant_key(p: Vec3) -> (i64, i64, i64) {
    const INV: f32 = 10_000.0;
    (
        (p.x * INV).round() as i64,
        (p.y * INV).round() as i64,
        (p.z * INV).round() as i64,
    )
}

fn edge_key(a: (i64, i64, i64), b: (i64, i64, i64)) -> ((i64, i64, i64), (i64, i64, i64)) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

fn escape_xml(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(c),
        }
    }
    out
}

fn shade_blueprint_color(mat: &Material, normal: Vec3, view_dir: Vec3) -> String {
    let ndotv = normal.dot(view_dir).abs().clamp(0.15, 1.0);
    let shade = 0.35 + 0.65 * ndotv;
    let base = Vec3::new(0.05, 0.16, 0.30);
    let tint = Vec3::from(mat.color).clamp(Vec3::ZERO, Vec3::ONE);
    let mixed = base.lerp(tint * 0.45 + Vec3::new(0.04, 0.18, 0.34), 0.55) * shade;
    let r = (mixed.x.clamp(0.0, 1.0) * 255.0).round() as u8;
    let g = (mixed.y.clamp(0.0, 1.0) * 255.0).round() as u8;
    let b = (mixed.z.clamp(0.0, 1.0) * 255.0).round() as u8;
    format!("#{:02x}{:02x}{:02x}", r, g, b)
}

fn compute_animated_trajectories(scene: &Scene) -> Vec<(String, Vec<Vec3>)> {
    if scene.duration <= 1e-5 || scene.nodes.is_empty() {
        return Vec::new();
    }
    let n = scene.nodes.len();
    let index_by_name: HashMap<&str, usize> = scene
        .nodes
        .iter()
        .enumerate()
        .map(|(i, node)| (node.name.as_str(), i))
        .collect();
    let parent_indices: Vec<Option<usize>> = scene
        .nodes
        .iter()
        .map(|node| {
            node.parent
                .as_deref()
                .and_then(|p| index_by_name.get(p).copied())
        })
        .collect();
    let order = topo_order(&parent_indices);

    // A node is effectively animated if it or any ancestor is animated
    let mut eff_anim = vec![false; n];
    for &i in &order {
        let self_anim = node_is_animated(&scene.nodes[i].anim);
        let parent_anim = parent_indices[i].map(|p| eff_anim[p]).unwrap_or(false);
        eff_anim[i] = self_anim || parent_anim;
    }

    let animated_indices: Vec<usize> = (0..n).filter(|&i| eff_anim[i]).collect();
    if animated_indices.is_empty() {
        return Vec::new();
    }

    let steps = ((scene.duration * scene.fps.max(12) as f32).ceil() as usize).clamp(24, 96);
    let mut tracks: Vec<Vec<Vec3>> = vec![Vec::with_capacity(steps); animated_indices.len()];

    for k in 0..steps {
        let t = scene.duration * (k as f32 / (steps - 1) as f32);
        let h = evaluate_scene_hierarchy(scene, &parent_indices, &order, t);
        for (slot, &ni) in animated_indices.iter().enumerate() {
            if !h.effective_visible[ni] {
                continue;
            }
            let pos = if let Some(mesh) = &scene.nodes[ni].mesh {
                let bb = Aabb::from_points(
                    mesh.positions
                        .iter()
                        .map(|&p| h.world_mats[ni].transform_point3(p)),
                );
                if bb.is_valid() {
                    bb.center()
                } else {
                    h.world_mats[ni].w_axis.truncate()
                }
            } else {
                h.world_mats[ni].w_axis.truncate()
            };
            tracks[slot].push(pos);
        }
    }

    let mut out = Vec::new();
    for (slot, &ni) in animated_indices.iter().enumerate() {
        let pts = &tracks[slot];
        if pts.len() >= 2 {
            let total_len: f32 = pts.windows(2).map(|w| w[0].distance(w[1])).sum();
            if total_len > 1e-3 {
                out.push((scene.nodes[ni].name.clone(), pts.clone()));
            }
        }
    }
    out
}

fn draw_dimension_arrow(
    svg: &mut String,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    ext_a: (f32, f32),
    ext_b: (f32, f32),
    label: &str,
) {
    // Extension lines
    let _ = writeln!(
        svg,
        r##"  <line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="#ffd166" stroke-width="0.9" stroke-opacity="0.55" stroke-dasharray="3,2"/>"##,
        ext_a.0, ext_a.1, x1, y1
    );
    let _ = writeln!(
        svg,
        r##"  <line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="#ffd166" stroke-width="0.9" stroke-opacity="0.55" stroke-dasharray="3,2"/>"##,
        ext_b.0, ext_b.1, x2, y2
    );
    // Main arrow line
    let _ = writeln!(
        svg,
        r##"  <line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="#ffd166" stroke-width="1.3" marker-start="url(#dim-arrow-start)" marker-end="url(#dim-arrow-end)"/>"##,
        x1, y1, x2, y2
    );
    let mx = (x1 + x2) * 0.5;
    let my = (y1 + y2) * 0.5;
    let horizontal = (y2 - y1).abs() < (x2 - x1).abs();
    let (lx, ly) = if horizontal { (mx, my - 5.0) } else { (mx + 6.0, my + 3.0) };
    let anchor = if horizontal { "middle" } else { "start" };
    let _ = writeln!(
        svg,
        r##"  <rect x="{:.2}" y="{:.2}" width="{:.2}" height="14" rx="2" fill="#061224" fill-opacity="0.85"/>"##,
        if horizontal { lx - 28.0 } else { lx - 2.0 },
        ly - 10.5,
        56.0
    );
    let _ = writeln!(
        svg,
        r##"  <text x="{:.2}" y="{:.2}" fill="#ffd166" font-family="Consolas, 'Courier New', monospace" font-size="11" font-weight="bold" text-anchor="{}">{}</text>"##,
        lx,
        ly,
        anchor,
        escape_xml(label)
    );
}

/// Generates a 1200x900 4-quadrant technical SVG blueprint (Front XY, Side ZY, Top XZ, Isometric 3D)
/// with depth-sorted shaded faces, silhouette/feature edges, bounding box dimension arrows,
/// and dashed cyan motion trajectory curves over `[0, scene.duration]`.
pub fn export_svg_blueprint(scene: &Scene, time: f32, path: &Path) -> Result<(), String> {
    let eval = scene.evaluate(time);
    let trajectories = compute_animated_trajectories(scene);

    let geom_bounds = if eval.bounds.is_valid() {
        eval.bounds
    } else {
        Aabb {
            min: Vec3::splat(-1.0),
            max: Vec3::splat(1.0),
        }
    };
    let mut view_bounds = geom_bounds;
    for (_, pts) in &trajectories {
        for &p in pts {
            view_bounds.expand(p);
        }
    }

    // Transform all evaluated mesh instances to world space once
    let mut world_meshes: Vec<Mesh> = Vec::with_capacity(eval.instances.len());
    let mut total_tris = 0usize;
    for inst in &eval.instances {
        let mut m = inst.mesh.transformed(inst.world_matrix);
        m.material = inst.material.clone();
        total_tris += m.indices.len();
        world_meshes.push(m);
    }

    let mut svg = String::with_capacity(32_768);
    let _ = writeln!(
        svg,
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="900" viewBox="0 0 1200 900">"##
    );
    let _ = writeln!(
        svg,
        r##"  <defs>
    <pattern id="bp-minor" width="20" height="20" patternUnits="userSpaceOnUse">
      <path d="M 20 0 L 0 0 0 20" fill="none" stroke="#0e2542" stroke-width="0.7"/>
    </pattern>
    <pattern id="bp-major" width="100" height="100" patternUnits="userSpaceOnUse">
      <rect width="100" height="100" fill="url(#bp-minor)"/>
      <path d="M 100 0 L 0 0 0 100" fill="none" stroke="#16375f" stroke-width="1.1"/>
    </pattern>
    <marker id="dim-arrow-start" viewBox="0 0 10 10" refX="2" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 10 2 L 2 5 L 10 8 z" fill="#ffd166"/>
    </marker>
    <marker id="dim-arrow-end" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 2 L 8 5 L 0 8 z" fill="#ffd166"/>
    </marker>
    <marker id="traj-arrow" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 2 L 8 5 L 0 8 z" fill="#00f5d4"/>
    </marker>
  </defs>"##
    );

    // Background & blueprint border
    let _ = writeln!(
        svg,
        r##"  <rect width="1200" height="900" fill="#061224"/>"##
    );
    let _ = writeln!(
        svg,
        r##"  <rect x="12" y="12" width="1176" height="876" fill="url(#bp-major)" stroke="#235789" stroke-width="2"/>"##
    );

    // Header title block
    let sz = geom_bounds.size();
    let _ = writeln!(
        svg,
        r##"  <rect x="12" y="12" width="1176" height="36" fill="#081a33" stroke="#235789" stroke-width="1.5"/>"##
    );
    let _ = writeln!(
        svg,
        r##"  <text x="26" y="35" fill="#64dfdf" font-family="Consolas, 'Courier New', monospace" font-size="15" font-weight="bold" letter-spacing="1.2">SONHADOR // TECHNICAL ENGINEERING BLUEPRINT</text>"##
    );
    let _ = writeln!(
        svg,
        r##"  <text x="1172" y="35" fill="#a8dadc" font-family="Consolas, 'Courier New', monospace" font-size="12" text-anchor="end">t={:.2}s / {:.2}s | W:{:.2} H:{:.2} D:{:.2} | {} nodes | {} tris</text>"##,
        time,
        scene.duration,
        sz.x,
        sz.y,
        sz.z,
        eval.instances.len(),
        total_tris
    );

    // 4 Quadrants: (ViewKind, qx, qy, qw, qh)
    let quadrants = [
        (ViewKind::FrontXY, 20.0_f32, 56.0_f32, 574.0_f32, 404.0_f32),
        (ViewKind::SideZY, 606.0_f32, 56.0_f32, 574.0_f32, 404.0_f32),
        (ViewKind::TopXZ, 20.0_f32, 472.0_f32, 574.0_f32, 404.0_f32),
        (ViewKind::Isometric, 606.0_f32, 472.0_f32, 574.0_f32, 404.0_f32),
    ];

    let view_corners = [
        Vec3::new(view_bounds.min.x, view_bounds.min.y, view_bounds.min.z),
        Vec3::new(view_bounds.max.x, view_bounds.min.y, view_bounds.min.z),
        Vec3::new(view_bounds.min.x, view_bounds.max.y, view_bounds.min.z),
        Vec3::new(view_bounds.max.x, view_bounds.max.y, view_bounds.min.z),
        Vec3::new(view_bounds.min.x, view_bounds.min.y, view_bounds.max.z),
        Vec3::new(view_bounds.max.x, view_bounds.min.y, view_bounds.max.z),
        Vec3::new(view_bounds.min.x, view_bounds.max.y, view_bounds.max.z),
        Vec3::new(view_bounds.max.x, view_bounds.max.y, view_bounds.max.z),
    ];

    let geom_corners = [
        Vec3::new(geom_bounds.min.x, geom_bounds.min.y, geom_bounds.min.z),
        Vec3::new(geom_bounds.max.x, geom_bounds.min.y, geom_bounds.min.z),
        Vec3::new(geom_bounds.min.x, geom_bounds.max.y, geom_bounds.min.z),
        Vec3::new(geom_bounds.max.x, geom_bounds.max.y, geom_bounds.min.z),
        Vec3::new(geom_bounds.min.x, geom_bounds.min.y, geom_bounds.max.z),
        Vec3::new(geom_bounds.max.x, geom_bounds.min.y, geom_bounds.max.z),
        Vec3::new(geom_bounds.min.x, geom_bounds.max.y, geom_bounds.max.z),
        Vec3::new(geom_bounds.max.x, geom_bounds.max.y, geom_bounds.max.z),
    ];

    for (q_idx, &(view, qx, qy, qw, qh)) in quadrants.iter().enumerate() {
        let clip_id = format!("clip-q{q_idx}");
        let _ = writeln!(
            svg,
            r##"  <clipPath id="{}"><rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}"/></clipPath>"##,
            clip_id, qx, qy, qw, qh
        );
        let _ = writeln!(
            svg,
            r##"  <rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" fill="#07162b" fill-opacity="0.72" stroke="#1f5080" stroke-width="1.3"/>"##,
            qx, qy, qw, qh
        );

        // Compute projected 2D bounds for uniform scale
        let mut min_u = f32::INFINITY;
        let mut max_u = f32::NEG_INFINITY;
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &c in &view_corners {
            let (u, v, _) = view.project(c);
            min_u = min_u.min(u);
            max_u = max_u.max(u);
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        let span_u = (max_u - min_u).max(1e-3);
        let span_v = (max_v - min_v).max(1e-3);
        let pad_x = 68.0_f32;
        let pad_top = 42.0_f32;
        let pad_bot = 52.0_f32;
        let avail_w = (qw - pad_x * 2.0).max(40.0);
        let avail_h = (qh - pad_top - pad_bot).max(40.0);
        let scale = (avail_w / span_u).min(avail_h / span_v);
        let cx_screen = qx + qw * 0.5 - 10.0;
        let cy_screen = qy + pad_top + avail_h * 0.5;
        let cu = (min_u + max_u) * 0.5;
        let cv = (min_v + max_v) * 0.5;

        let map_pt = |p: Vec3| -> (f32, f32, f32) {
            let (u, v, d) = view.project(p);
            let sx = cx_screen + (u - cu) * scale;
            let sy = cy_screen + (v - cv) * scale;
            (sx, sy, d)
        };

        let _ = writeln!(svg, r##"  <g clip-path="url(#{})">"##, clip_id);

        // Origin crosshair
        let (ox, oy, _) = map_pt(Vec3::ZERO);
        let _ = writeln!(
            svg,
            r##"  <line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="#19446e" stroke-width="0.9" stroke-dasharray="6,4"/>"##,
            qx + 8.0,
            oy,
            qx + qw - 8.0,
            oy
        );
        let _ = writeln!(
            svg,
            r##"  <line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="#19446e" stroke-width="0.9" stroke-dasharray="6,4"/>"##,
            ox,
            qy + 8.0,
            ox,
            qy + qh - 8.0
        );

        // Collect triangles & feature/silhouette edges per mesh
        let view_dir = view.view_dir();
        let mut bp_tris: Vec<BlueprintTri> = Vec::with_capacity(total_tris);

        for mesh in &world_meshes {
            let vcount = mesh.positions.len();
            if vcount == 0 || mesh.indices.is_empty() {
                continue;
            }
            let tcount = mesh.indices.len();
            let mut tri_normals = Vec::with_capacity(tcount);
            let mut tri_facing = Vec::with_capacity(tcount);
            let mut edge_tris: HashMap<((i64, i64, i64), (i64, i64, i64)), Vec<usize>> =
                HashMap::new();

            for (ti, &[a, b, c]) in mesh.indices.iter().enumerate() {
                let (ia, ib, ic) = (a as usize, b as usize, c as usize);
                if ia >= vcount || ib >= vcount || ic >= vcount {
                    tri_normals.push(Vec3::Y);
                    tri_facing.push(false);
                    continue;
                }
                let p0 = mesh.positions[ia];
                let p1 = mesh.positions[ib];
                let p2 = mesh.positions[ic];
                let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
                let facing = n.dot(view_dir) > 1e-5;
                tri_normals.push(n);
                tri_facing.push(facing);

                let q0 = quant_key(p0);
                let q1 = quant_key(p1);
                let q2 = quant_key(p2);
                edge_tris.entry(edge_key(q0, q1)).or_default().push(ti);
                edge_tris.entry(edge_key(q1, q2)).or_default().push(ti);
                edge_tris.entry(edge_key(q2, q0)).or_default().push(ti);
            }

            for (ti, &[a, b, c]) in mesh.indices.iter().enumerate() {
                let (ia, ib, ic) = (a as usize, b as usize, c as usize);
                if ia >= vcount || ib >= vcount || ic >= vcount {
                    continue;
                }
                let p0 = mesh.positions[ia];
                let p1 = mesh.positions[ib];
                let p2 = mesh.positions[ic];
                let s0 = map_pt(p0);
                let s1 = map_pt(p1);
                let s2 = map_pt(p2);
                let depth = (s0.2 + s1.2 + s2.2) / 3.0;
                let n = tri_normals[ti];
                let facing = tri_facing[ti];

                let q = [quant_key(p0), quant_key(p1), quant_key(p2)];
                let sp = [(s0.0, s0.1), (s1.0, s1.1), (s2.0, s2.1)];
                let mut edges = [((0.0, 0.0), (0.0, 0.0), false); 3];

                for ei in 0..3 {
                    let ej = (ei + 1) % 3;
                    let ek = edge_key(q[ei], q[ej]);
                    let adj = &edge_tris[&ek];
                    let is_feature = if adj.len() == 1 {
                        true
                    } else {
                        let mut sil_or_crease = false;
                        for &oti in adj {
                            if oti == ti {
                                continue;
                            }
                            if tri_facing[oti] != facing
                                || tri_normals[oti].dot(n) < 0.88
                            {
                                sil_or_crease = true;
                                break;
                            }
                        }
                        sil_or_crease
                    };
                    // Draw edges owned by front-facing triangles (or boundary edges) to get
                    // clean hidden-line occlusion during back-to-front Painter's pass.
                    let draw = is_feature && (facing || adj.len() == 1);
                    edges[ei] = (sp[ei], sp[ej], draw);
                }

                bp_tris.push(BlueprintTri {
                    pts: sp,
                    depth,
                    fill_hex: shade_blueprint_color(&mesh.material, n, view_dir),
                    edges,
                });
            }
        }

        // Back-to-front depth sort
        bp_tris.sort_by(|a, b| a.depth.total_cmp(&b.depth));

        for tri in &bp_tris {
            let _ = writeln!(
                svg,
                r##"  <polygon points="{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}" fill="{}" stroke="{}" stroke-width="0.4" stroke-linejoin="round"/>"##,
                tri.pts[0].0,
                tri.pts[0].1,
                tri.pts[1].0,
                tri.pts[1].1,
                tri.pts[2].0,
                tri.pts[2].1,
                tri.fill_hex,
                tri.fill_hex
            );
            for &(ep0, ep1, draw) in &tri.edges {
                if draw {
                    let _ = writeln!(
                        svg,
                        r##"  <line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="#64dfdf" stroke-width="1.15" stroke-linecap="round"/>"##,
                        ep0.0, ep0.1, ep1.0, ep1.1
                    );
                }
            }
        }

        // Motion trajectory curves (Sonhador extra)
        for (_name, pts) in &trajectories {
            let mut poly = String::new();
            let mut first_pt = (0.0_f32, 0.0_f32);
            let mut last_pt = (0.0_f32, 0.0_f32);
            for (idx, &p) in pts.iter().enumerate() {
                let (sx, sy, _) = map_pt(p);
                if idx == 0 {
                    first_pt = (sx, sy);
                }
                last_pt = (sx, sy);
                if idx > 0 {
                    poly.push(' ');
                }
                let _ = write!(poly, "{:.2},{:.2}", sx, sy);
            }
            let _ = writeln!(
                svg,
                r##"  <polyline points="{}" fill="none" stroke="#00f5d4" stroke-width="1.6" stroke-dasharray="5,4" stroke-opacity="0.9" marker-end="url(#traj-arrow)"/>"##,
                poly
            );
            let _ = writeln!(
                svg,
                r##"  <circle cx="{:.2}" cy="{:.2}" r="3.2" fill="#061224" stroke="#00f5d4" stroke-width="1.4"/>"##,
                first_pt.0, first_pt.1
            );
            let _ = writeln!(
                svg,
                r##"  <circle cx="{:.2}" cy="{:.2}" r="2.6" fill="#00f5d4"/>"##,
                last_pt.0, last_pt.1
            );
            let _ = last_pt;
        }

        // Bounding box dimension arrows & labels
        if eval.bounds.is_valid() {
            let mut g_min_x = f32::INFINITY;
            let mut g_max_x = f32::NEG_INFINITY;
            let mut g_min_y = f32::INFINITY;
            let mut g_max_y = f32::NEG_INFINITY;
            for &c in &geom_corners {
                let (sx, sy, _) = map_pt(c);
                g_min_x = g_min_x.min(sx);
                g_max_x = g_max_x.max(sx);
                g_min_y = g_min_y.min(sy);
                g_max_y = g_max_y.max(sy);
            }

            match view {
                ViewKind::FrontXY => {
                    let dim_y = (g_max_y + 20.0).min(qy + qh - 14.0);
                    let dim_x = (g_max_x + 20.0).min(qx + qw - 58.0);
                    draw_dimension_arrow(
                        &mut svg,
                        g_min_x,
                        dim_y,
                        g_max_x,
                        dim_y,
                        (g_min_x, g_max_y),
                        (g_max_x, g_max_y),
                        &format!("W: {:.2}", sz.x),
                    );
                    draw_dimension_arrow(
                        &mut svg,
                        dim_x,
                        g_min_y,
                        dim_x,
                        g_max_y,
                        (g_max_x, g_min_y),
                        (g_max_x, g_max_y),
                        &format!("H: {:.2}", sz.y),
                    );
                }
                ViewKind::SideZY => {
                    let dim_y = (g_max_y + 20.0).min(qy + qh - 14.0);
                    let dim_x = (g_max_x + 20.0).min(qx + qw - 58.0);
                    draw_dimension_arrow(
                        &mut svg,
                        g_min_x,
                        dim_y,
                        g_max_x,
                        dim_y,
                        (g_min_x, g_max_y),
                        (g_max_x, g_max_y),
                        &format!("D: {:.2}", sz.z),
                    );
                    draw_dimension_arrow(
                        &mut svg,
                        dim_x,
                        g_min_y,
                        dim_x,
                        g_max_y,
                        (g_max_x, g_min_y),
                        (g_max_x, g_max_y),
                        &format!("H: {:.2}", sz.y),
                    );
                }
                ViewKind::TopXZ => {
                    let dim_y = (g_max_y + 20.0).min(qy + qh - 14.0);
                    let dim_x = (g_max_x + 20.0).min(qx + qw - 58.0);
                    draw_dimension_arrow(
                        &mut svg,
                        g_min_x,
                        dim_y,
                        g_max_x,
                        dim_y,
                        (g_min_x, g_max_y),
                        (g_max_x, g_max_y),
                        &format!("W: {:.2}", sz.x),
                    );
                    draw_dimension_arrow(
                        &mut svg,
                        dim_x,
                        g_min_y,
                        dim_x,
                        g_max_y,
                        (g_max_x, g_min_y),
                        (g_max_x, g_max_y),
                        &format!("D: {:.2}", sz.z),
                    );
                }
                ViewKind::Isometric => {
                    // Draw subtle wireframe bounding box + summary tag
                    let b_edges = [
                        (0, 1), (1, 3), (3, 2), (2, 0),
                        (4, 5), (5, 7), (7, 6), (6, 4),
                        (0, 4), (1, 5), (2, 6), (3, 7),
                    ];
                    for (ia, ib) in b_edges {
                        let pa = map_pt(geom_corners[ia]);
                        let pb = map_pt(geom_corners[ib]);
                        let _ = writeln!(
                            svg,
                            r##"  <line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="#ffd166" stroke-width="0.7" stroke-opacity="0.35" stroke-dasharray="4,3"/>"##,
                            pa.0, pa.1, pb.0, pb.1
                        );
                    }
                    let _ = writeln!(
                        svg,
                        r##"  <text x="{:.1}" y="{:.1}" fill="#ffd166" font-family="Consolas, 'Courier New', monospace" font-size="11" text-anchor="end">BBOX {:.2} × {:.2} × {:.2}</text>"##,
                        qx + qw - 14.0,
                        qy + qh - 14.0,
                        sz.x,
                        sz.y,
                        sz.z
                    );
                }
            }
        }

        let _ = writeln!(svg, r##"  </g>"##);

        // Quadrant label badge
        let _ = writeln!(
            svg,
            r##"  <rect x="{:.1}" y="{:.1}" width="128" height="22" fill="#091d38" stroke="#1f5080" stroke-width="1"/>"##,
            qx, qy
        );
        let _ = writeln!(
            svg,
            r##"  <text x="{:.1}" y="{:.1}" fill="#80ffdb" font-family="Consolas, 'Courier New', monospace" font-size="11" font-weight="bold">{}</text>"##,
            qx + 10.0,
            qy + 15.0,
            view.title()
        );
    }

    // Legend in bottom-right of header or bottom corner if trajectories exist
    if !trajectories.is_empty() {
        let _ = writeln!(
            svg,
            r##"  <line x1="620" y1="868" x2="652" y2="868" stroke="#00f5d4" stroke-width="1.6" stroke-dasharray="5,4"/>"##
        );
        let _ = writeln!(
            svg,
            r##"  <text x="658" y="872" fill="#00f5d4" font-family="Consolas, 'Courier New', monospace" font-size="11">MOTION TRAJECTORY ({} animated)</text>"##,
            trajectories.len()
        );
    }

    let _ = writeln!(svg, "</svg>");

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory {}: {e}", parent.display()))?;
        }
    }
    std::fs::write(path, svg.as_bytes())
        .map_err(|e| format!("Failed to write SVG blueprint {}: {e}", path.display()))
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{Easing, Transform};
    use crate::mesh::{Material, MorphTarget};
    use crate::scene::{Armature, Bone, IkConstraint, Keyframe, SceneNode};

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
            m.push_vertex(v, v.normalize(), Vec2::new(0.5, 0.5));
        }
        m.push_quad(0, 1, 2, 3);
        m.push_quad(5, 4, 7, 6);
        m.push_quad(4, 0, 3, 7);
        m.push_quad(1, 5, 6, 2);
        m.push_quad(3, 2, 6, 7);
        m.push_quad(4, 5, 1, 0);
        m.recompute_normals();
        m
    }

    fn make_animated_test_scene() -> Scene {
        let mut scene = Scene::new();
        scene.duration = 2.0;
        scene.fps = 24;

        let mut cube_mat = Material::default();
        cube_mat.name = "cyan_metal".to_string();
        cube_mat.color = [0.2, 0.75, 0.9];
        cube_mat.metallic = 0.85;
        cube_mat.roughness = 0.25;
        cube_mat.emissive = [0.0, 0.1, 0.2];
        cube_mat.opacity = 0.9;

        let mut anim = NodeAnimation::default();
        anim.pos = vec![
            Keyframe {
                time: 0.0,
                value: Vec3::new(-1.0, 0.5, 0.0),
                easing: Easing::Linear,
            },
            Keyframe {
                time: 2.0,
                value: Vec3::new(2.0, 1.5, 1.0),
                easing: Easing::EaseInOut,
            },
        ];
        anim.modifiers.push(MotionModifier::Spin {
            axis: Vec3::Y,
            deg_per_sec: 180.0,
        });

        scene.upsert_node(SceneNode {
            name: "mover".to_string(),
            parent: None,
            transform: Transform {
                position: Vec3::new(-1.0, 0.5, 0.0),
                ..Default::default()
            },
            mesh: Some(make_unit_cube(cube_mat)),
            armature: None,
            anim,
            visible: true,
        });

        let mut child_mat = Material::default();
        child_mat.name = "amber_glass".to_string();
        child_mat.color = [0.95, 0.65, 0.15];
        child_mat.opacity = 0.75;

        scene.upsert_node(SceneNode {
            name: "satellite".to_string(),
            parent: Some("mover".to_string()),
            transform: Transform {
                position: Vec3::new(0.0, 1.2, 0.0),
                scale: Vec3::splat(0.4),
                ..Default::default()
            },
            mesh: Some(make_unit_cube(child_mat)),
            armature: None,
            anim: NodeAnimation {
                modifiers: vec![MotionModifier::Oscillate {
                    prop: "scale".to_string(),
                    axis: Vec3::ONE,
                    amplitude: 0.1,
                    freq_hz: 2.0,
                    phase_deg: 0.0,
                }],
                ..Default::default()
            },
            visible: true,
        });

        scene
    }

    #[test]
    fn glb_header_json_and_animations_are_valid() {
        let scene = make_animated_test_scene();
        let bytes = encode_glb_bytes(&scene).expect("encode_glb_bytes should succeed");

        assert!(bytes.len() > 20);
        let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let total_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        assert_eq!(magic, GLB_MAGIC);
        assert_eq!(version, 2);
        assert_eq!(total_len as usize, bytes.len());
        assert_eq!(bytes.len() % 4, 0);

        // Chunk 0: JSON
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let json_type = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
        assert_eq!(json_type, CHUNK_JSON);
        assert_eq!(json_len % 4, 0);

        let json_slice = &bytes[20..20 + json_len];
        let parsed: serde_json::Value =
            serde_json::from_slice(json_slice).expect("GLB JSON chunk must parse cleanly");

        assert_eq!(parsed["asset"]["version"], "2.0");
        assert_eq!(parsed["nodes"].as_array().unwrap().len(), 2);
        assert_eq!(parsed["meshes"].as_array().unwrap().len(), 2);
        assert_eq!(parsed["materials"].as_array().unwrap().len(), 2);
        assert_eq!(parsed["materials"][1]["alphaMode"], "BLEND");

        // Verify animation samplers & channels
        let anims = parsed["animations"].as_array().unwrap();
        assert_eq!(anims.len(), 1);
        let channels = anims[0]["channels"].as_array().unwrap();
        let samplers = anims[0]["samplers"].as_array().unwrap();
        assert_eq!(channels.len(), 6); // 2 animated nodes * (translation, rotation, scale)
        assert_eq!(samplers.len(), 6);

        // Verify POSITION accessor has min & max
        let pos_acc_idx = parsed["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
            .as_u64()
            .unwrap() as usize;
        let pos_acc = &parsed["accessors"][pos_acc_idx];
        assert!(pos_acc["min"].is_array());
        assert!(pos_acc["max"].is_array());

        // Chunk 1: BIN
        let bin_off = 20 + json_len;
        let bin_len = u32::from_le_bytes(bytes[bin_off..bin_off + 4].try_into().unwrap()) as usize;
        let bin_type = u32::from_le_bytes(bytes[bin_off + 4..bin_off + 8].try_into().unwrap());
        assert_eq!(bin_type, CHUNK_BIN);
        assert_eq!(bin_len % 4, 0);
        assert_eq!(bin_off + 8 + bin_len, bytes.len());
    }

    #[test]
    fn glb_supports_skinned_armature_and_morph_targets() {
        let mut scene = Scene::new();
        scene.duration = 1.0;
        scene.fps = 12;
        scene.armatures.push(Armature {
            name: "rig".to_string(),
            bones: vec![
                Bone {
                    name: "root".to_string(),
                    parent: None,
                    rest_pos: Vec3::ZERO,
                    rest_rot_deg: Vec3::ZERO,
                    length: 1.0,
                    anim: NodeAnimation::default(),
                },
                Bone {
                    name: "tip".to_string(),
                    parent: Some("root".to_string()),
                    rest_pos: Vec3::new(0.0, 1.0, 0.0),
                    rest_rot_deg: Vec3::ZERO,
                    length: 1.0,
                    anim: NodeAnimation::default(),
                },
            ],
            ik_constraints: vec![IkConstraint {
                end_bone: "tip".to_string(),
                target_node: None,
                target_pos: Vec3::new(1.0, 1.0, 0.0),
                target_track: vec![],
                pole: Vec3::Z,
            }],
        });

        let mut cube = make_unit_cube(Material::default());
        let deltas = vec![Vec3::new(0.0, 0.25, 0.0); cube.positions.len()];
        cube.morph_targets.push(MorphTarget {
            name: "stretch".to_string(),
            deltas,
        });
        let mut anim = NodeAnimation::default();
        anim.morphs.insert(
            "stretch".to_string(),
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
            name: "character".to_string(),
            parent: None,
            transform: Transform::default(),
            mesh: Some(cube),
            armature: None,
            anim,
            visible: true,
        });
        scene.auto_skin_node("character", "rig");

        let bytes = encode_glb_bytes(&scene).expect("skinned + morphed GLB should encode");
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let parsed: serde_json::Value = serde_json::from_slice(&bytes[20..20 + json_len]).unwrap();

        assert_eq!(parsed["skins"].as_array().unwrap().len(), 1);
        assert_eq!(parsed["skins"][0]["joints"].as_array().unwrap().len(), 2);
        assert!(parsed["meshes"][0]["primitives"][0]["attributes"]["JOINTS_0"].is_u64());
        assert!(parsed["meshes"][0]["primitives"][0]["attributes"]["WEIGHTS_0"].is_u64());
        assert!(parsed["meshes"][0]["primitives"][0]["targets"].is_array());

        let channels = parsed["animations"][0]["channels"].as_array().unwrap();
        assert!(channels.iter().any(|c| c["target"]["path"] == "weights"));
    }

    #[test]
    fn stl_obj_and_svg_exports_are_valid() {
        let scene = make_animated_test_scene();
        let tmp = std::env::temp_dir().join("sonhador_export_tests");
        let _ = std::fs::create_dir_all(&tmp);

        // 1. STL
        let stl_path = tmp.join("test_scene.stl");
        export_stl(&scene, 1.0, &stl_path).expect("export_stl should succeed");
        let stl_bytes = std::fs::read(&stl_path).unwrap();
        // 2 cubes * 12 tris each = 24 tris => 84 + 24 * 50 = 1284 bytes
        let tri_count = u32::from_le_bytes(stl_bytes[80..84].try_into().unwrap());
        assert_eq!(tri_count, 24);
        assert_eq!(stl_bytes.len(), 84 + (tri_count as usize) * 50);

        // 2. OBJ + MTL
        let obj_path = tmp.join("test_scene.obj");
        let mtl_path = tmp.join("test_scene.mtl");
        export_obj(&scene, 1.0, &obj_path).expect("export_obj should succeed");
        let obj_txt = std::fs::read_to_string(&obj_path).unwrap();
        let mtl_txt = std::fs::read_to_string(&mtl_path).unwrap();
        assert!(obj_txt.contains("mtllib test_scene.mtl"));
        assert!(obj_txt.contains("o mover"));
        assert!(obj_txt.contains("o satellite"));
        assert!(obj_txt.contains("usemtl cyan_metal"));
        assert!(obj_txt.contains("\nv "));
        assert!(obj_txt.contains("\nvt "));
        assert!(obj_txt.contains("\nvn "));
        assert!(obj_txt.contains("\nf "));
        assert!(mtl_txt.contains("newmtl cyan_metal"));
        assert!(mtl_txt.contains("Kd "));
        assert!(mtl_txt.contains("Ks "));
        assert!(mtl_txt.contains("Ke "));
        assert!(mtl_txt.contains("d "));

        // 3. SVG Blueprint
        let svg_path = tmp.join("test_scene.svg");
        export_svg_blueprint(&scene, 1.0, &svg_path).expect("export_svg_blueprint should succeed");
        let svg_txt = std::fs::read_to_string(&svg_path).unwrap();
        assert!(svg_txt.contains("viewBox=\"0 0 1200 900\""));
        assert!(svg_txt.contains("FRONT (XY)"));
        assert!(svg_txt.contains("SIDE (ZY)"));
        assert!(svg_txt.contains("TOP (XZ)"));
        assert!(svg_txt.contains("ISOMETRIC 3D"));
        assert!(svg_txt.contains("W:"));
        assert!(svg_txt.contains("H:"));
        assert!(svg_txt.contains("D:"));
        assert!(svg_txt.contains("<polyline"));
        assert!(svg_txt.contains("stroke-dasharray=\"5,4\""));

        // 4. GLB file write
        let glb_path = tmp.join("test_scene.glb");
        export_glb(&scene, &glb_path).expect("export_glb should succeed");
        let glb_bytes = std::fs::read(&glb_path).unwrap();
        assert_eq!(&glb_bytes[0..4], b"glTF");
    }

    #[test]
    fn glb_exports_color_0_attribute_for_voxel_mesh() {
        let voxel_mesh = crate::primitives::make_voxels(
            &[
                (0, 0, 0, [0.9, 0.2, 0.1]),
                (1, 0, 0, [0.1, 0.6, 0.95]),
            ],
            0.5,
            0.05,
        );
        let expected_vcount = voxel_mesh.positions.len();
        assert!(expected_vcount > 0);
        assert_eq!(voxel_mesh.colors.len(), expected_vcount);

        let mut scene = Scene::new();
        scene.upsert_node(SceneNode {
            name: "voxels".to_string(),
            parent: None,
            transform: Transform::default(),
            mesh: Some(voxel_mesh),
            armature: None,
            anim: NodeAnimation::default(),
            visible: true,
        });
        scene.upsert_node(SceneNode {
            name: "plain_cube".to_string(),
            parent: None,
            transform: Transform::default(),
            mesh: Some(make_unit_cube(Material::default())),
            armature: None,
            anim: NodeAnimation::default(),
            visible: true,
        });

        let bytes = encode_glb_bytes(&scene).expect("encode_glb_bytes should succeed");
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let parsed: serde_json::Value =
            serde_json::from_slice(&bytes[20..20 + json_len]).expect("GLB JSON must parse");

        let vox_attrs = &parsed["meshes"][0]["primitives"][0]["attributes"];
        let col_acc_idx = vox_attrs["COLOR_0"]
            .as_u64()
            .expect("voxel mesh must export COLOR_0 attribute") as usize;
        let col_acc = &parsed["accessors"][col_acc_idx];
        assert_eq!(col_acc["type"], "VEC3");
        assert_eq!(col_acc["componentType"], COMP_FLOAT);
        assert_eq!(col_acc["count"], expected_vcount);

        let plain_attrs = &parsed["meshes"][1]["primitives"][0]["attributes"];
        assert!(plain_attrs.get("COLOR_0").is_none());
    }
}
