use crate::math::{euler_deg_to_quat, fbm3, Aabb};
use crate::mesh::Mesh;
use glam::{Mat4, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::f32::consts::TAU;

// ============================================================================
// 1. Transform & Placement Helpers
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Side {
    Top,
    Bottom,
    Left,
    Right,
    Front,
    Back,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AlignMode {
    Min,
    Center,
    Max,
}

pub fn translate(mesh: &Mesh, offset: Vec3) -> Mesh {
    if offset == Vec3::ZERO {
        return mesh.clone();
    }
    mesh.transformed(Mat4::from_translation(offset))
}

pub fn rotate_deg(mesh: &Mesh, deg: Vec3) -> Mesh {
    if deg == Vec3::ZERO {
        return mesh.clone();
    }
    mesh.transformed(Mat4::from_quat(euler_deg_to_quat(deg)))
}

pub fn scale_vec(mesh: &Mesh, s: Vec3) -> Mesh {
    let mut out = mesh.clone();
    let det = s.x * s.y * s.z;
    if s.x.abs() > 1e-8 && s.y.abs() > 1e-8 && s.z.abs() > 1e-8 {
        out.transform_in_place(Mat4::from_scale(s));
        // Mesh::transform_in_place negates normals a second time when determinant < 0;
        // restore the correctly transformed outward normals here.
        if det < 0.0 {
            for n in &mut out.normals {
                *n = -*n;
            }
        }
    } else {
        for p in &mut out.positions {
            *p *= s;
        }
        if det < 0.0 {
            for tri in &mut out.indices {
                tri.swap(1, 2);
            }
        }
        out.recompute_normals();
    }
    out
}

pub fn center(mesh: &Mesh) -> Mesh {
    let bb = mesh.bbox();
    if !bb.is_valid() {
        return mesh.clone();
    }
    translate(mesh, -bb.center())
}

pub fn ground(mesh: &Mesh) -> Mesh {
    let bb = mesh.bbox();
    if !bb.is_valid() {
        return mesh.clone();
    }
    translate(mesh, Vec3::new(0.0, -bb.min.y, 0.0))
}

pub fn place_relative(mesh: &Mesh, target: &Aabb, side: Side, gap: f32) -> Mesh {
    let bb = mesh.bbox();
    if !bb.is_valid() || !target.is_valid() {
        return mesh.clone();
    }
    let mc = bb.center();
    let tc = target.center();
    let offset = match side {
        Side::Top => Vec3::new(tc.x - mc.x, (target.max.y + gap) - bb.min.y, tc.z - mc.z),
        Side::Bottom => Vec3::new(tc.x - mc.x, (target.min.y - gap) - bb.max.y, tc.z - mc.z),
        Side::Left => Vec3::new((target.min.x - gap) - bb.max.x, tc.y - mc.y, tc.z - mc.z),
        Side::Right => Vec3::new((target.max.x + gap) - bb.min.x, tc.y - mc.y, tc.z - mc.z),
        Side::Front => Vec3::new(tc.x - mc.x, tc.y - mc.y, (target.max.z + gap) - bb.min.z),
        Side::Back => Vec3::new(tc.x - mc.x, tc.y - mc.y, (target.min.z - gap) - bb.max.z),
    };
    translate(mesh, offset)
}

pub fn align_axis(mesh: &Mesh, axis: usize, mode: AlignMode, value: f32) -> Mesh {
    let bb = mesh.bbox();
    if !bb.is_valid() {
        return mesh.clone();
    }
    let a = axis.min(2);
    let current = match mode {
        AlignMode::Min => bb.min[a],
        AlignMode::Center => bb.center()[a],
        AlignMode::Max => bb.max[a],
    };
    let mut offset = Vec3::ZERO;
    offset[a] = value - current;
    translate(mesh, offset)
}

// ============================================================================
// Internal Topology Helpers
// ============================================================================

fn build_welded_mesh(verts: Vec<Vec3>, tris: Vec<[u32; 3]>, template: &Mesh) -> Mesh {
    let mut out = Mesh::new();
    out.material = template.material.clone();
    out.positions = verts;
    out.indices = tris
        .into_iter()
        .filter(|&[a, b, c]| a != b && b != c && c != a)
        .collect();
    out.recompute_normals();
    out.ensure_box_uvs();
    out
}

fn compute_welded_normals(mesh: &Mesh, eps: f32) -> (Vec<Vec3>, Vec<[u32; 3]>, Vec<Vec3>, Vec<u32>) {
    let inv = 1.0 / eps.max(1e-6);
    let mut map: HashMap<(i64, i64, i64), u32> = HashMap::new();
    let mut verts: Vec<Vec3> = Vec::new();
    let mut remap: Vec<u32> = Vec::with_capacity(mesh.positions.len());

    for &p in &mesh.positions {
        let key = (
            (p.x * inv).round() as i64,
            (p.y * inv).round() as i64,
            (p.z * inv).round() as i64,
        );
        let id = *map.entry(key).or_insert_with(|| {
            let idx = verts.len() as u32;
            verts.push(p);
            idx
        });
        remap.push(id);
    }

    let mut tris = Vec::with_capacity(mesh.indices.len());
    let mut normals = vec![Vec3::ZERO; verts.len()];
    for &[a, b, c] in &mesh.indices {
        let ra = remap[a as usize];
        let rb = remap[b as usize];
        let rc = remap[c as usize];
        if ra == rb || rb == rc || rc == ra {
            continue;
        }
        tris.push([ra, rb, rc]);
        let pa = verts[ra as usize];
        let pb = verts[rb as usize];
        let pc = verts[rc as usize];
        let fnrm = (pb - pa).cross(pc - pa);
        normals[ra as usize] += fnrm;
        normals[rb as usize] += fnrm;
        normals[rc as usize] += fnrm;
    }

    for n in &mut normals {
        if n.length_squared() > 1e-12 {
            *n = n.normalize();
        } else {
            *n = Vec3::Y;
        }
    }

    (verts, tris, normals, remap)
}

fn edge_key(u: u32, v: u32) -> (u32, u32) {
    if u < v {
        (u, v)
    } else {
        (v, u)
    }
}

fn tri_normal_unit(verts: &[Vec3], tri: [u32; 3]) -> Vec3 {
    let pa = verts[tri[0] as usize];
    let pb = verts[tri[1] as usize];
    let pc = verts[tri[2] as usize];
    (pb - pa).cross(pc - pa).normalize_or_zero()
}

fn build_unique_adjacency(vert_count: usize, tris: &[[u32; 3]]) -> Vec<Vec<u32>> {
    let mut sets: Vec<HashSet<u32>> = vec![HashSet::new(); vert_count];
    for &[a, b, c] in tris {
        sets[a as usize].insert(b);
        sets[a as usize].insert(c);
        sets[b as usize].insert(a);
        sets[b as usize].insert(c);
        sets[c as usize].insert(a);
        sets[c as usize].insert(b);
    }
    sets.into_iter().map(|s| s.into_iter().collect()).collect()
}

fn fallback_smooth_bevel(welded: &Mesh, selected: &HashSet<usize>, amount: f32) -> Mesh {
    let mut out = welded.clone();
    let adj = build_unique_adjacency(welded.positions.len(), &welded.indices);
    let mut next_pos = out.positions.clone();
    let blend = (amount * 2.0).clamp(0.05, 0.45);
    for &idx in selected {
        if idx >= adj.len() || adj[idx].is_empty() {
            continue;
        }
        let mut avg = Vec3::ZERO;
        for &nb in &adj[idx] {
            avg += out.positions[nb as usize];
        }
        avg /= adj[idx].len() as f32;
        next_pos[idx] = out.positions[idx].lerp(avg, blend);
    }
    out.positions = next_pos;
    out.recompute_normals();
    out.ensure_box_uvs();
    out
}

// ============================================================================
// 2. CAD & Sculpting Modifiers
// ============================================================================

/// Chamfers sharp edges touching selected semantic vertices via exact half-edge patch splitting,
/// preserving watertight 2-manifold topology on closed meshes.
pub fn bevel(mesh: &Mesh, amount: f32, selector: &str) -> Mesh {
    if amount <= 1e-6 || mesh.indices.is_empty() {
        return mesh.clone();
    }

    let (verts, tris) = mesh.weld_vertices(1e-4);
    if tris.is_empty() {
        return mesh.clone();
    }

    let welded = build_welded_mesh(verts, tris, mesh);
    let selected = welded.select_vertices_semantic(selector);
    if selected.is_empty() {
        return welded;
    }

    let v_count = welded.positions.len();
    let t_count = welded.indices.len();
    let pos = &welded.positions;
    let tris = &welded.indices;

    // Build directed half-edge map: (a, b) -> (tri_idx, opposite_vert)
    let mut half_edges: HashMap<(u32, u32), (usize, u32)> = HashMap::with_capacity(t_count * 3);
    let mut tri_normals: Vec<Vec3> = Vec::with_capacity(t_count);
    let mut vert_tri_count = vec![0usize; v_count];
    let mut vert_any_tri: Vec<Option<usize>> = vec![None; v_count];
    let mut manifold = true;

    for (ti, &[a, b, c]) in tris.iter().enumerate() {
        tri_normals.push(tri_normal_unit(pos, [a, b, c]));
        let pairs = [((a, b), c), ((b, c), a), ((c, a), b)];
        for ((u, v), opp) in pairs {
            if half_edges.insert((u, v), (ti, opp)).is_some() {
                manifold = false;
                break;
            }
        }
        if !manifold {
            break;
        }
        for &v in &[a, b, c] {
            vert_tri_count[v as usize] += 1;
            if vert_any_tri[v as usize].is_none() {
                vert_any_tri[v as usize] = Some(ti);
            }
        }
    }

    if manifold {
        for &(u, v) in half_edges.keys() {
            if !half_edges.contains_key(&(v, u)) {
                manifold = false;
                break;
            }
        }
    }

    // Verify every vertex has a single contiguous fan (no bowtie/pinch vertices).
    if manifold {
        for v in 0..v_count {
            let Some(start_tri) = vert_any_tri[v] else {
                continue;
            };
            let vu = v as u32;
            let mut cur = start_tri;
            let mut visited = 0usize;
            loop {
                visited += 1;
                if visited > vert_tri_count[v] {
                    manifold = false;
                    break;
                }
                let tri = tris[cur];
                let prev = if tri[0] == vu {
                    tri[2]
                } else if tri[1] == vu {
                    tri[0]
                } else {
                    tri[1]
                };
                let Some(&(next_tri, _)) = half_edges.get(&(vu, prev)) else {
                    manifold = false;
                    break;
                };
                cur = next_tri;
                if cur == start_tri {
                    break;
                }
            }
            if !manifold || visited != vert_tri_count[v] {
                manifold = false;
                break;
            }
        }
    }

    if !manifold {
        return fallback_smooth_bevel(&welded, &selected, amount);
    }

    // Identify sharp crease edges matching the semantic selection.
    // Cos(20 deg) ≈ 0.9397. Prefer edges where both endpoints are selected (clean rims),
    // falling back to edges touching at least one selected vertex.
    const SHARP_COS: f32 = 0.9397;
    let mut bevel_edges_both: HashSet<(u32, u32)> = HashSet::new();
    let mut bevel_edges_any: HashSet<(u32, u32)> = HashSet::new();

    for (&(u, v), &(t_l, _)) in &half_edges {
        if u > v {
            continue;
        }
        let t_r = half_edges[&(v, u)].0;
        let dot = tri_normals[t_l].dot(tri_normals[t_r]);
        if dot < SHARP_COS {
            let su = selected.contains(&(u as usize));
            let sv = selected.contains(&(v as usize));
            if su && sv {
                bevel_edges_both.insert((u, v));
            }
            if su || sv {
                bevel_edges_any.insert((u, v));
            }
        }
    }

    let mut bevel_edges = if !bevel_edges_both.is_empty() {
        bevel_edges_both
    } else {
        bevel_edges_any
    };

    if bevel_edges.is_empty() {
        return welded;
    }

    // Remove completely isolated bevel edges (both endpoints have bevel degree 1),
    // since they cannot split either endpoint into a chamfer.
    let mut deg = vec![0usize; v_count];
    for &(u, v) in &bevel_edges {
        deg[u as usize] += 1;
        deg[v as usize] += 1;
    }
    bevel_edges.retain(|&(u, v)| deg[u as usize] >= 2 || deg[v as usize] >= 2);
    if bevel_edges.is_empty() {
        return welded;
    }

    deg.fill(0);
    for &(u, v) in &bevel_edges {
        deg[u as usize] += 1;
        deg[v as usize] += 1;
    }

    // Split each vertex whose bevel degree >= 2 into contiguous CCW face patches.
    let mut new_pos: Vec<Vec3> = Vec::new();
    // Map (tri_idx, corner_0..2) -> new vertex index
    let mut tri_remap: Vec<[u32; 3]> = vec![[0; 3]; t_count];
    // For vertices with bevel degree >= 3, store ordered patch vertex ring for corner caps.
    let mut corner_caps: Vec<Vec<u32>> = Vec::new();

    for v in 0..v_count {
        let Some(start_any) = vert_any_tri[v] else {
            continue;
        };
        let vu = v as u32;
        let orig_p = pos[v];

        // Collect CCW ring of triangles around `vu`, recording the outgoing edge leading
        // to the NEXT triangle in CCW order (`prev`).
        let mut ring_tris: Vec<usize> = Vec::with_capacity(vert_tri_count[v]);
        let mut ring_next_edge: Vec<(u32, u32)> = Vec::with_capacity(vert_tri_count[v]);
        let mut cur = start_any;
        loop {
            let tri = tris[cur];
            let prev = if tri[0] == vu {
                tri[2]
            } else if tri[1] == vu {
                tri[0]
            } else {
                tri[1]
            };
            ring_tris.push(cur);
            ring_next_edge.push(edge_key(vu, prev));
            cur = half_edges[&(vu, prev)].0;
            if cur == start_any {
                break;
            }
        }

        let m = deg[v];
        if m < 2 {
            // Unsplit vertex: all incident triangles share one vertex.
            let new_idx = new_pos.len() as u32;
            new_pos.push(orig_p);
            for &ti in &ring_tris {
                let tri = tris[ti];
                if tri[0] == vu {
                    tri_remap[ti][0] = new_idx;
                } else if tri[1] == vu {
                    tri_remap[ti][1] = new_idx;
                } else {
                    tri_remap[ti][2] = new_idx;
                }
            }
            continue;
        }

        // Rotate ring so that the edge BEFORE index 0 is a bevel edge.
        let cut_pos = ring_next_edge
            .iter()
            .position(|e| bevel_edges.contains(e))
            .unwrap_or(0);
        let start_idx = (cut_pos + 1) % ring_tris.len();

        let mut patches: Vec<Vec<usize>> = Vec::with_capacity(m);
        let mut cur_patch: Vec<usize> = Vec::new();
        for step in 0..ring_tris.len() {
            let idx = (start_idx + step) % ring_tris.len();
            cur_patch.push(ring_tris[idx]);
            if bevel_edges.contains(&ring_next_edge[idx]) {
                patches.push(std::mem::take(&mut cur_patch));
            }
        }
        if !cur_patch.is_empty() {
            patches.push(cur_patch);
        }

        let mut cap_ring: Vec<u32> = Vec::with_capacity(patches.len());
        for patch in &patches {
            // Gather inward perpendicular directions from bevel edges bounding this patch.
            let mut inward_dirs: Vec<Vec3> = Vec::new();
            for &ti in patch {
                let tri = tris[ti];
                let n = tri_normals[ti];
                if n.length_squared() < 1e-10 {
                    continue;
                }
                let (nxt, prev) = if tri[0] == vu {
                    (tri[1], tri[2])
                } else if tri[1] == vu {
                    (tri[2], tri[0])
                } else {
                    (tri[0], tri[1])
                };
                if bevel_edges.contains(&edge_key(vu, nxt)) {
                    let d = n.cross(pos[nxt as usize] - orig_p).normalize_or_zero();
                    if d.length_squared() > 1e-8 {
                        inward_dirs.push(d);
                    }
                }
                if bevel_edges.contains(&edge_key(prev, vu)) {
                    let d = n.cross(orig_p - pos[prev as usize]).normalize_or_zero();
                    if d.length_squared() > 1e-8 {
                        inward_dirs.push(d);
                    }
                }
            }

            let mut disp = Vec3::ZERO;
            if !inward_dirs.is_empty() {
                let d0 = inward_dirs[0];
                let sum = inward_dirs.iter().copied().fold(Vec3::ZERO, |acc, d| acc + d);
                let dir = if sum.length_squared() > 1e-6 {
                    sum.normalize()
                } else {
                    d0
                };
                let avg_dot = inward_dirs
                    .iter()
                    .map(|d| dir.dot(*d).max(0.0))
                    .sum::<f32>()
                    / inward_dirs.len() as f32;
                let mag = amount / avg_dot.max(0.45);
                disp = dir * mag;

                // Clamp displacement so the shifted corner cannot cross the opposite edge
                // of any triangle inside this patch.
                let disp_dir = disp.normalize_or_zero();
                let mut max_len = disp.length();
                for &ti in patch {
                    let tri = tris[ti];
                    let (a, b) = if tri[0] == vu {
                        (pos[tri[1] as usize], pos[tri[2] as usize])
                    } else if tri[1] == vu {
                        (pos[tri[2] as usize], pos[tri[0] as usize])
                    } else {
                        (pos[tri[0] as usize], pos[tri[1] as usize])
                    };
                    let mid = (a + b) * 0.5;
                    let to_mid = mid - orig_p;
                    let proj = to_mid.dot(disp_dir);
                    if proj > 1e-5 {
                        max_len = max_len.min(proj * 0.44);
                    }
                }
                disp = disp_dir * max_len;
            }

            let new_idx = new_pos.len() as u32;
            new_pos.push(orig_p + disp);
            cap_ring.push(new_idx);
            for &ti in patch {
                let tri = tris[ti];
                if tri[0] == vu {
                    tri_remap[ti][0] = new_idx;
                } else if tri[1] == vu {
                    tri_remap[ti][1] = new_idx;
                } else {
                    tri_remap[ti][2] = new_idx;
                }
            }
        }

        if cap_ring.len() >= 3 {
            corner_caps.push(cap_ring);
        }
    }

    let mut new_tris: Vec<[u32; 3]> = Vec::with_capacity(t_count + bevel_edges.len() * 2 + corner_caps.len() * 2);

    // 1. Remapped original faces
    for &tri in &tri_remap {
        if tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0] {
            new_tris.push(tri);
        }
    }

    // 2. Bevel quads/triangles along each crease edge
    let corner_of = |ti: usize, target_v: u32| -> u32 {
        let orig = tris[ti];
        if orig[0] == target_v {
            tri_remap[ti][0]
        } else if orig[1] == target_v {
            tri_remap[ti][1]
        } else {
            tri_remap[ti][2]
        }
    };

    let mut sorted_edges: Vec<(u32, u32)> = bevel_edges.into_iter().collect();
    sorted_edges.sort_unstable();
    for (a, b) in sorted_edges {
        let t_l = half_edges[&(a, b)].0;
        let t_r = half_edges[&(b, a)].0;
        let a_l = corner_of(t_l, a);
        let b_l = corner_of(t_l, b);
        let a_r = corner_of(t_r, a);
        let b_r = corner_of(t_r, b);
        if a_l != a_r && b_l != b_r {
            new_tris.push([a_l, a_r, b_r]);
            new_tris.push([a_l, b_r, b_l]);
        } else if a_l == a_r && b_l != b_r {
            new_tris.push([a_l, b_r, b_l]);
        } else if b_l == b_r && a_l != a_r {
            new_tris.push([a_l, a_r, b_l]);
        }
    }

    // 3. Corner cap fans for vertices with bevel degree >= 3
    for ring in corner_caps {
        let r0 = ring[0];
        for i in 1..(ring.len() - 1) {
            let r1 = ring[i];
            let r2 = ring[i + 1];
            if r0 != r1 && r1 != r2 && r2 != r0 {
                new_tris.push([r0, r1, r2]);
            }
        }
    }

    build_welded_mesh(new_pos, new_tris, mesh)
}

/// Hollows a mesh by generating an inward offset surface with flipped winding.
/// For open meshes (with boundary edges), a sealing rim strip connects the outer and inner shells.
pub fn shell(mesh: &Mesh, thickness: f32) -> Mesh {
    if thickness.abs() < 1e-6 || mesh.indices.is_empty() {
        return mesh.clone();
    }

    let (welded_pos, welded_tris, welded_nrm, remap) = compute_welded_normals(mesh, 1e-4);
    if welded_tris.is_empty() {
        return mesh.clone();
    }

    let mut out = mesh.clone();
    let base = out.positions.len() as u32;

    // Inner vertices offset smoothly along welded outward normals so sharp boxes stay watertight.
    let inner_positions: Vec<Vec3> = mesh
        .positions
        .iter()
        .enumerate()
        .map(|(i, &p)| p - welded_nrm[remap[i] as usize] * thickness)
        .collect();
    let inner_normals: Vec<Vec3> = mesh
        .normals
        .iter()
        .enumerate()
        .map(|(i, n)| {
            let base_n = if n.length_squared() > 1e-10 {
                *n
            } else {
                welded_nrm[remap[i] as usize]
            };
            -base_n.normalize_or_zero()
        })
        .collect();
    let inner_uvs = mesh.uvs.clone();

    out.positions.extend_from_slice(&inner_positions);
    out.normals.extend_from_slice(&inner_normals);
    if inner_uvs.len() == inner_positions.len() {
        out.uvs.extend_from_slice(&inner_uvs);
    } else {
        out.uvs.resize(out.positions.len(), Vec2::ZERO);
    }

    for &[a, b, c] in &mesh.indices {
        // Flip winding on inner surface so normals point into the hollow cavity.
        out.indices.push([base + a, base + c, base + b]);
    }

    // Detect open boundary edges on the welded mesh and seal them with a rim strip.
    let mut directed: HashSet<(u32, u32)> = HashSet::with_capacity(welded_tris.len() * 3);
    for &[a, b, c] in &welded_tris {
        directed.insert((a, b));
        directed.insert((b, c));
        directed.insert((c, a));
    }
    for &(u, v) in &directed {
        if !directed.contains(&(v, u)) {
            let pu_out = welded_pos[u as usize];
            let pv_out = welded_pos[v as usize];
            let pu_in = pu_out - welded_nrm[u as usize] * thickness;
            let pv_in = pv_out - welded_nrm[v as usize] * thickness;
            let n = (pu_out - pv_out).cross(pu_in - pv_out).normalize_or_zero();
            let b_idx = out.positions.len() as u32;
            out.push_vertex(pv_out, n, Vec2::new(1.0, 0.0));
            out.push_vertex(pu_out, n, Vec2::new(0.0, 0.0));
            out.push_vertex(pu_in, n, Vec2::new(0.0, 1.0));
            out.push_vertex(pv_in, n, Vec2::new(1.0, 1.0));
            out.push_quad(b_idx, b_idx + 1, b_idx + 2, b_idx + 3);
        }
    }

    out.joints.clear();
    out.weights.clear();
    out.morph_targets.clear();
    out.ensure_box_uvs();
    out
}

/// Loop subdivision on a welded triangle mesh, capped at 4 levels for safety.
pub fn subdivide_smooth(mesh: &Mesh, levels: u32) -> Mesh {
    let levels = levels.min(4);
    if levels == 0 || mesh.indices.is_empty() {
        return mesh.clone();
    }

    let (mut verts, mut tris) = mesh.weld_vertices(1e-4);
    if tris.is_empty() {
        return mesh.clone();
    }

    for _ in 0..levels {
        // Safety cap against excessive memory growth on already-dense input meshes.
        if tris.len() > 200_000 {
            break;
        }

        let v_count = verts.len();
        let mut edge_opps: HashMap<(u32, u32), Vec<u32>> = HashMap::with_capacity(tris.len() * 2);
        let mut adj_sets: Vec<HashSet<u32>> = vec![HashSet::new(); v_count];

        for &[a, b, c] in &tris {
            edge_opps.entry(edge_key(a, b)).or_default().push(c);
            edge_opps.entry(edge_key(b, c)).or_default().push(a);
            edge_opps.entry(edge_key(c, a)).or_default().push(b);

            adj_sets[a as usize].insert(b);
            adj_sets[a as usize].insert(c);
            adj_sets[b as usize].insert(a);
            adj_sets[b as usize].insert(c);
            adj_sets[c as usize].insert(a);
            adj_sets[c as usize].insert(b);
        }

        let mut boundary_adj: Vec<Vec<u32>> = vec![Vec::new(); v_count];
        for (&(u, v), opps) in &edge_opps {
            if opps.len() == 1 {
                boundary_adj[u as usize].push(v);
                boundary_adj[v as usize].push(u);
            }
        }

        // Compute updated even vertices
        let mut new_verts: Vec<Vec3> = Vec::with_capacity(v_count + edge_opps.len());
        for v in 0..v_count {
            let p = verts[v];
            if boundary_adj[v].len() == 2 {
                let b0 = verts[boundary_adj[v][0] as usize];
                let b1 = verts[boundary_adj[v][1] as usize];
                new_verts.push(p * 0.75 + (b0 + b1) * 0.125);
            } else if !boundary_adj[v].is_empty() {
                new_verts.push(p);
            } else {
                let n = adj_sets[v].len();
                if n == 0 {
                    new_verts.push(p);
                } else {
                    let nf = n as f32;
                    let c = 0.375 + 0.25 * (TAU / nf).cos();
                    let beta = (0.625 - c * c) / nf;
                    let mut sum = Vec3::ZERO;
                    for &nb in &adj_sets[v] {
                        sum += verts[nb as usize];
                    }
                    new_verts.push(p * (1.0 - nf * beta) + sum * beta);
                }
            }
        }

        // Compute odd edge vertices
        let mut edge_mid: HashMap<(u32, u32), u32> = HashMap::with_capacity(edge_opps.len());
        for (&(u, v), opps) in &edge_opps {
            let pos = if opps.len() == 2 {
                (verts[u as usize] + verts[v as usize]) * 0.375
                    + (verts[opps[0] as usize] + verts[opps[1] as usize]) * 0.125
            } else {
                (verts[u as usize] + verts[v as usize]) * 0.5
            };
            let id = new_verts.len() as u32;
            new_verts.push(pos);
            edge_mid.insert((u, v), id);
        }

        // Split every triangle into 4 consistently wound sub-triangles
        let mut new_tris: Vec<[u32; 3]> = Vec::with_capacity(tris.len() * 4);
        for &[a, b, c] in &tris {
            let mab = edge_mid[&edge_key(a, b)];
            let mbc = edge_mid[&edge_key(b, c)];
            let mca = edge_mid[&edge_key(c, a)];
            new_tris.push([a, mab, mca]);
            new_tris.push([b, mbc, mab]);
            new_tris.push([c, mca, mbc]);
            new_tris.push([mab, mbc, mca]);
        }

        verts = new_verts;
        tris = new_tris;
    }

    build_welded_mesh(verts, tris, mesh)
}

/// Shrink-free Taubin / Laplacian smoothing on a welded triangle mesh.
pub fn smooth_laplacian(mesh: &Mesh, iterations: u32, factor: f32) -> Mesh {
    if iterations == 0 || factor.abs() < 1e-6 || mesh.indices.is_empty() {
        return mesh.clone();
    }

    let (mut verts, tris) = mesh.weld_vertices(1e-4);
    if tris.is_empty() {
        return mesh.clone();
    }

    let v_count = verts.len();
    let adj = build_unique_adjacency(v_count, &tris);
    let mut edge_counts: HashMap<(u32, u32), usize> = HashMap::new();
    for &[a, b, c] in &tris {
        *edge_counts.entry(edge_key(a, b)).or_insert(0) += 1;
        *edge_counts.entry(edge_key(b, c)).or_insert(0) += 1;
        *edge_counts.entry(edge_key(c, a)).or_insert(0) += 1;
    }
    let mut boundary_adj: Vec<Vec<u32>> = vec![Vec::new(); v_count];
    for (&(u, v), &cnt) in &edge_counts {
        if cnt == 1 {
            boundary_adj[u as usize].push(v);
            boundary_adj[v as usize].push(u);
        }
    }

    let step = |src: &[Vec3], dst: &mut [Vec3], w: f32| {
        for i in 0..src.len() {
            let nbs = if !boundary_adj[i].is_empty() {
                &boundary_adj[i]
            } else {
                &adj[i]
            };
            if nbs.is_empty() {
                dst[i] = src[i];
                continue;
            }
            let mut avg = Vec3::ZERO;
            for &nb in nbs {
                avg += src[nb as usize];
            }
            avg /= nbs.len() as f32;
            dst[i] = src[i] + (avg - src[i]) * w;
        }
    };

    let mut scratch = vec![Vec3::ZERO; v_count];
    if factor > 0.0 {
        // Taubin shrink-free pair: forward shrink (lambda), backward inflate (mu).
        let lambda = factor.clamp(0.0, 0.95);
        let mu = -(lambda / (1.0 - 0.1 * lambda)).min(0.95);
        for _ in 0..iterations {
            step(&verts, &mut scratch, lambda);
            step(&scratch, &mut verts, mu);
        }
    } else {
        let w = factor.clamp(-0.95, 0.0);
        for _ in 0..iterations {
            step(&verts, &mut scratch, w);
            std::mem::swap(&mut verts, &mut scratch);
        }
    }

    build_welded_mesh(verts, tris, mesh)
}

pub fn mirror(mesh: &Mesh, axis: usize, merge_original: bool) -> Mesh {
    let a = axis.min(2);
    let mut mirrored = mesh.clone();
    for p in &mut mirrored.positions {
        p[a] = -p[a];
    }
    for n in &mut mirrored.normals {
        n[a] = -n[a];
    }
    for tri in &mut mirrored.indices {
        tri.swap(1, 2);
    }

    if merge_original {
        let mut out = mesh.clone();
        out.append(&mirrored);
        out
    } else {
        mirrored
    }
}

pub fn pattern_linear(mesh: &Mesh, count: u32, step: Vec3) -> Mesh {
    if count == 0 {
        let mut empty = Mesh::new();
        empty.material = mesh.material.clone();
        return empty;
    }
    let mut out = mesh.clone();
    for i in 1..count {
        out.append(&translate(mesh, step * (i as f32)));
    }
    out
}

pub fn pattern_radial(mesh: &Mesh, count: u32, radius: f32, axis: usize) -> Mesh {
    if count == 0 {
        let mut empty = Mesh::new();
        empty.material = mesh.material.clone();
        return empty;
    }
    let a = axis.min(2);
    let radial_offset = if a == 0 {
        Vec3::new(0.0, radius, 0.0)
    } else {
        Vec3::new(radius, 0.0, 0.0)
    };
    let t = Mat4::from_translation(radial_offset);

    let mut out = Mesh::new();
    out.material = mesh.material.clone();
    for i in 0..count {
        let angle = TAU * (i as f32) / (count as f32);
        let rot = match a {
            0 => Mat4::from_rotation_x(angle),
            1 => Mat4::from_rotation_y(angle),
            _ => Mat4::from_rotation_z(angle),
        };
        out.append(&mesh.transformed(rot * t));
    }
    out
}

// ============================================================================
// 3. Organic / Artistic Deformers
// ============================================================================

pub fn twist(mesh: &Mesh, angle_deg: f32, axis: usize) -> Mesh {
    let bb = mesh.bbox();
    let a = axis.min(2);
    let len = bb.max[a] - bb.min[a];
    if !bb.is_valid() || len < 1e-6 || angle_deg.abs() < 1e-5 {
        return mesh.clone();
    }

    let u = (a + 1) % 3;
    let v = (a + 2) % 3;
    let c = bb.center();
    let total_rad = angle_deg.to_radians();

    let mut out = mesh.clone();
    for p in &mut out.positions {
        let t = (p[a] - bb.min[a]) / len;
        let (s, co) = (total_rad * t).sin_cos();
        let du = p[u] - c[u];
        let dv = p[v] - c[v];
        p[u] = c[u] + du * co - dv * s;
        p[v] = c[v] + du * s + dv * co;
    }
    out.recompute_normals();
    out
}

pub fn bend(mesh: &Mesh, angle_deg: f32, axis: usize) -> Mesh {
    let bb = mesh.bbox();
    let a = axis.min(2);
    let len = bb.max[a] - bb.min[a];
    if !bb.is_valid() || len < 1e-6 || angle_deg.abs() < 1e-4 {
        return mesh.clone();
    }

    let u = (a + 1) % 3;
    let c = bb.center();
    let total_rad = angle_deg.to_radians();
    let radius = len / total_rad;

    let mut out = mesh.clone();
    for p in &mut out.positions {
        let t = (p[a] - bb.min[a]) / len;
        let phi = total_rad * t;
        let r = radius - (p[u] - c[u]);
        p[a] = bb.min[a] + r * phi.sin();
        p[u] = c[u] + radius - r * phi.cos();
    }
    out.recompute_normals();
    out
}

pub fn taper(mesh: &Mesh, factor: f32, axis: usize) -> Mesh {
    let bb = mesh.bbox();
    let a = axis.min(2);
    let len = bb.max[a] - bb.min[a];
    if !bb.is_valid() || len < 1e-6 || factor.abs() < 1e-6 {
        return mesh.clone();
    }

    let u = (a + 1) % 3;
    let v = (a + 2) % 3;
    let c = bb.center();

    let mut out = mesh.clone();
    for p in &mut out.positions {
        let t = (p[a] - bb.min[a]) / len;
        let s = (1.0 + factor * t).max(0.01);
        p[u] = c[u] + (p[u] - c[u]) * s;
        p[v] = c[v] + (p[v] - c[v]) * s;
    }
    out.recompute_normals();
    out
}

pub fn wave(mesh: &Mesh, amplitude: f32, frequency: f32, phase: f32, axis: usize) -> Mesh {
    if amplitude.abs() < 1e-6 || mesh.positions.is_empty() {
        return mesh.clone();
    }
    let a = axis.min(2);
    let u = (a + 1) % 3;
    let mut out = mesh.clone();
    for p in &mut out.positions {
        p[u] += (p[a] * frequency * TAU + phase).sin() * amplitude;
    }
    out.recompute_normals();
    out
}

pub fn displace_noise(mesh: &Mesh, amplitude: f32, frequency: f32, seed: u32) -> Mesh {
    if amplitude.abs() < 1e-6 || mesh.indices.is_empty() {
        return mesh.clone();
    }
    let (_, _, welded_nrm, remap) = compute_welded_normals(mesh, 1e-4);
    let mut out = mesh.clone();
    for i in 0..out.positions.len() {
        let p = out.positions[i];
        let n = welded_nrm[remap[i] as usize];
        let d = fbm3(p * frequency, seed, 4) * amplitude;
        out.positions[i] = p + n * d;
    }
    out.recompute_normals();
    out
}

pub fn inflate(mesh: &Mesh, amount: f32) -> Mesh {
    if amount.abs() < 1e-6 || mesh.indices.is_empty() {
        return mesh.clone();
    }
    let (_, _, welded_nrm, remap) = compute_welded_normals(mesh, 1e-4);
    let mut out = mesh.clone();
    for i in 0..out.positions.len() {
        let n = welded_nrm[remap[i] as usize];
        out.positions[i] += n * amount;
    }
    out.recompute_normals();
    out
}

// ============================================================================
// 4. Fast Triangle BSP CSG Booleans
// ============================================================================

const MAX_BSP_DEPTH: usize = 64;
const COPLANAR: u8 = 0;
const FRONT: u8 = 1;
const BACK: u8 = 2;
const SPANNING: u8 = 3;

#[derive(Clone, Copy)]
struct Plane {
    normal: Vec3,
    w: f32,
}

impl Plane {
    fn flip(&mut self) {
        self.normal = -self.normal;
        self.w = -self.w;
    }
}

#[derive(Clone)]
struct CsgPoly {
    verts: Vec<Vec3>,
    plane: Plane,
}

impl CsgPoly {
    fn new(verts: Vec<Vec3>) -> Option<Self> {
        let plane = compute_plane(&verts)?;
        Some(Self { verts, plane })
    }

    fn flip(&mut self) {
        self.verts.reverse();
        self.plane.flip();
    }
}

fn compute_plane(verts: &[Vec3]) -> Option<Plane> {
    if verts.len() < 3 {
        return None;
    }
    // Newell's method computes exact normal & 2x area for arbitrary convex polygons.
    let mut n = Vec3::ZERO;
    let mut centroid = Vec3::ZERO;
    let len_v = verts.len();
    for i in 0..len_v {
        let cur = verts[i];
        let nxt = verts[(i + 1) % len_v];
        n.x += (cur.y - nxt.y) * (cur.z + nxt.z);
        n.y += (cur.z - nxt.z) * (cur.x + nxt.x);
        n.z += (cur.x - nxt.x) * (cur.y + nxt.y);
        centroid += cur;
    }
    let mag = n.length();
    if mag < 1e-9 {
        return None;
    }
    let normal = n / mag;
    centroid /= len_v as f32;
    Some(Plane {
        normal,
        w: normal.dot(centroid),
    })
}

fn split_polygon(
    plane: &Plane,
    poly: CsgPoly,
    mut coplanar: Option<&mut Vec<CsgPoly>>,
    front: &mut Vec<CsgPoly>,
    back: &mut Vec<CsgPoly>,
    eps: f32,
) {
    let n = poly.verts.len();
    let mut types = Vec::with_capacity(n);
    let mut poly_type = COPLANAR;

    for &v in &poly.verts {
        let d = plane.normal.dot(v) - plane.w;
        let t = if d < -eps {
            BACK
        } else if d > eps {
            FRONT
        } else {
            COPLANAR
        };
        poly_type |= t;
        types.push(t);
    }

    match poly_type {
        COPLANAR => {
            if let Some(dst) = coplanar.as_deref_mut() {
                dst.push(poly);
            } else if plane.normal.dot(poly.plane.normal) > 0.0 {
                front.push(poly);
            } else {
                back.push(poly);
            }
        }
        FRONT => front.push(poly),
        BACK => back.push(poly),
        _ => {
            let mut f_verts: Vec<Vec3> = Vec::with_capacity(n + 1);
            let mut b_verts: Vec<Vec3> = Vec::with_capacity(n + 1);
            let push_unique = |list: &mut Vec<Vec3>, p: Vec3| {
                if list
                    .last()
                    .map_or(true, |prev| prev.distance_squared(p) > 1e-12)
                {
                    list.push(p);
                }
            };

            for i in 0..n {
                let j = (i + 1) % n;
                let ti = types[i];
                let tj = types[j];
                let vi = poly.verts[i];
                let vj = poly.verts[j];

                if ti != BACK {
                    push_unique(&mut f_verts, vi);
                }
                if ti != FRONT {
                    push_unique(&mut b_verts, vi);
                }
                if (ti | tj) == SPANNING {
                    let denom = plane.normal.dot(vj - vi);
                    if denom.abs() > 1e-12 {
                        let t = ((plane.w - plane.normal.dot(vi)) / denom).clamp(0.0, 1.0);
                        let mid = vi.lerp(vj, t);
                        push_unique(&mut f_verts, mid);
                        push_unique(&mut b_verts, mid);
                    }
                }
            }

            // Trim closing duplicate vertex if it matches the start vertex.
            if f_verts.len() > 2 && f_verts[0].distance_squared(*f_verts.last().unwrap()) <= 1e-12 {
                f_verts.pop();
            }
            if b_verts.len() > 2 && b_verts[0].distance_squared(*b_verts.last().unwrap()) <= 1e-12 {
                b_verts.pop();
            }

            if let Some(fp) = CsgPoly::new(f_verts) {
                front.push(fp);
            }
            if let Some(bp) = CsgPoly::new(b_verts) {
                back.push(bp);
            }
        }
    }
}

fn pick_balanced_plane(polys: &[CsgPoly], eps: f32) -> Plane {
    if polys.len() <= 4 {
        return polys[0].plane;
    }

    // Sample up to 24 evenly spaced candidate planes to keep tree shallow & fast.
    let sample_count = polys.len().min(24);
    let eval_step = (polys.len() / 64).max(1);

    let mut best_plane = polys[0].plane;
    let mut best_score = usize::MAX;

    for s in 0..sample_count {
        let cand_idx = s * polys.len() / sample_count;
        let plane = polys[cand_idx].plane;
        let mut front = 0usize;
        let mut back = 0usize;
        let mut splits = 0usize;

        for p in polys.iter().step_by(eval_step) {
            let mut has_f = false;
            let mut has_b = false;
            for &v in &p.verts {
                let d = plane.normal.dot(v) - plane.w;
                if d > eps {
                    has_f = true;
                } else if d < -eps {
                    has_b = true;
                }
                if has_f && has_b {
                    break;
                }
            }
            if has_f && has_b {
                splits += 1;
            } else if has_f {
                front += 1;
            } else if has_b {
                back += 1;
            }
        }

        let imbalance = front.abs_diff(back);
        let score = imbalance + splits * 2;
        if score < best_score {
            best_score = score;
            best_plane = plane;
            if score == 0 {
                break;
            }
        }
    }

    best_plane
}

struct BspNode {
    plane: Option<Plane>,
    front: Option<Box<BspNode>>,
    back: Option<Box<BspNode>>,
    polygons: Vec<CsgPoly>,
    depth: usize,
}

impl BspNode {
    fn new(depth: usize) -> Self {
        Self {
            plane: None,
            front: None,
            back: None,
            polygons: Vec::new(),
            depth,
        }
    }

    fn build(&mut self, polys: Vec<CsgPoly>, eps: f32) {
        if polys.is_empty() {
            return;
        }
        if self.depth >= MAX_BSP_DEPTH {
            if self.plane.is_none() {
                self.plane = Some(polys[0].plane);
            }
            self.polygons.extend(polys);
            return;
        }

        let plane = match self.plane {
            Some(p) => p,
            None => {
                let p = pick_balanced_plane(&polys, eps);
                self.plane = Some(p);
                p
            }
        };

        let mut front = Vec::new();
        let mut back = Vec::new();
        for poly in polys {
            split_polygon(
                &plane,
                poly,
                Some(&mut self.polygons),
                &mut front,
                &mut back,
                eps,
            );
        }

        if !front.is_empty() {
            let next_depth = self.depth + 1;
            self.front
                .get_or_insert_with(|| Box::new(BspNode::new(next_depth)))
                .build(front, eps);
        }
        if !back.is_empty() {
            let next_depth = self.depth + 1;
            self.back
                .get_or_insert_with(|| Box::new(BspNode::new(next_depth)))
                .build(back, eps);
        }
    }

    fn invert(&mut self) {
        for p in &mut self.polygons {
            p.flip();
        }
        if let Some(plane) = &mut self.plane {
            plane.flip();
        }
        if let Some(front) = &mut self.front {
            front.invert();
        }
        if let Some(back) = &mut self.back {
            back.invert();
        }
        std::mem::swap(&mut self.front, &mut self.back);
    }

    fn clip_polygons(&self, polys: Vec<CsgPoly>, eps: f32) -> Vec<CsgPoly> {
        let Some(plane) = &self.plane else {
            return polys;
        };
        let mut front = Vec::new();
        let mut back = Vec::new();
        for p in polys {
            split_polygon(plane, p, None, &mut front, &mut back, eps);
        }
        let mut out = if !front.is_empty() {
            match &self.front {
                Some(node) => node.clip_polygons(front, eps),
                None => front,
            }
        } else {
            Vec::new()
        };
        if !back.is_empty() {
            if let Some(node) = &self.back {
                out.extend(node.clip_polygons(back, eps));
            }
            // Otherwise `back` falls inside this solid and is discarded.
        }
        out
    }

    fn clip_to(&mut self, other: &BspNode, eps: f32) {
        if !self.polygons.is_empty() {
            let polys = std::mem::take(&mut self.polygons);
            self.polygons = other.clip_polygons(polys, eps);
        }
        if let Some(front) = &mut self.front {
            front.clip_to(other, eps);
        }
        if let Some(back) = &mut self.back {
            back.clip_to(other, eps);
        }
    }

    fn collect_polygons(&self, out: &mut Vec<CsgPoly>) {
        out.extend(self.polygons.iter().cloned());
        if let Some(front) = &self.front {
            front.collect_polygons(out);
        }
        if let Some(back) = &self.back {
            back.collect_polygons(out);
        }
    }

    fn all_polygons(&self) -> Vec<CsgPoly> {
        let mut out = Vec::new();
        self.collect_polygons(&mut out);
        out
    }
}

fn polygons_from_mesh(mesh: &Mesh) -> Vec<CsgPoly> {
    let mut polys = Vec::with_capacity(mesh.indices.len());
    for &[a, b, c] in &mesh.indices {
        let pa = mesh.positions[a as usize];
        let pb = mesh.positions[b as usize];
        let pc = mesh.positions[c as usize];
        if let Some(poly) = CsgPoly::new(vec![pa, pb, pc]) {
            polys.push(poly);
        }
    }
    polys
}

fn resolve_t_junctions(
    mut tris: Vec<([u32; 3], Vec3)>,
    verts: &[Vec3],
    eps: f32,
) -> Vec<([u32; 3], Vec3)> {
    let eps_sq = eps * eps;
    for _ in 0..16 {
        let mut edge_info: HashMap<(u32, u32), (usize, usize, u32, u32)> =
            HashMap::with_capacity(tris.len() * 2);
        for (ti, &(tri, _)) in tris.iter().enumerate() {
            for &(du, dv) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                let key = edge_key(du, dv);
                let entry = edge_info.entry(key).or_insert((0, ti, du, dv));
                entry.0 += 1;
            }
        }

        let mut boundary_edges: Vec<(usize, u32, u32)> = Vec::new();
        let mut boundary_vert_set: HashSet<u32> = HashSet::new();
        for &(cnt, ti, du, dv) in edge_info.values() {
            if cnt == 1 {
                boundary_edges.push((ti, du, dv));
                boundary_vert_set.insert(du);
                boundary_vert_set.insert(dv);
            }
        }
        if boundary_edges.is_empty() {
            break;
        }

        let boundary_verts: Vec<u32> = boundary_vert_set.into_iter().collect();
        let mut split_plan: HashMap<usize, (u32, u32, u32)> = HashMap::new();

        for (ti, du, dv) in boundary_edges {
            if split_plan.contains_key(&ti) {
                continue;
            }
            let pu = verts[du as usize];
            let pv = verts[dv as usize];
            let ab = pv - pu;
            let ab_len2 = ab.length_squared();
            if ab_len2 < 1e-10 {
                continue;
            }

            let mut best: Option<(f32, u32)> = None;
            for &pv_idx in &boundary_verts {
                if pv_idx == du || pv_idx == dv {
                    continue;
                }
                let pp = verts[pv_idx as usize];
                let t = (pp - pu).dot(ab) / ab_len2;
                if t <= 1e-4 || t >= 1.0 - 1e-4 {
                    continue;
                }
                let proj = pu + ab * t;
                let d2 = proj.distance_squared(pp);
                if d2 <= eps_sq && best.map_or(true, |(bt, _)| t < bt) {
                    best = Some((t, pv_idx));
                }
            }

            if let Some((_, mid)) = best {
                split_plan.insert(ti, (du, dv, mid));
            }
        }

        if split_plan.is_empty() {
            break;
        }

        let mut next_tris = Vec::with_capacity(tris.len() + split_plan.len());
        for (ti, (tri, n)) in tris.into_iter().enumerate() {
            if let Some((du, dv, mid)) = split_plan.get(&ti).copied() {
                let opp = if tri[0] != du && tri[0] != dv {
                    tri[0]
                } else if tri[1] != du && tri[1] != dv {
                    tri[1]
                } else {
                    tri[2]
                };
                if du != mid && mid != opp && opp != du {
                    next_tris.push(([du, mid, opp], n));
                }
                if mid != dv && dv != opp && opp != mid {
                    next_tris.push(([mid, dv, opp], n));
                }
            } else {
                next_tris.push((tri, n));
            }
        }
        tris = next_tris;
    }
    tris
}

fn mesh_from_polygons(polys: Vec<CsgPoly>, template: &Mesh) -> Mesh {
    let mut out = Mesh::new();
    out.material = template.material.clone();

    // Weld vertices spatially at the same tolerance used by Mesh::analyze so
    // T-junctions introduced by BSP plane splitting can be stitched watertight.
    let inv = 1.0 / 1e-4_f32;
    let mut vmap: HashMap<(i64, i64, i64), u32> = HashMap::new();
    let mut verts: Vec<Vec3> = Vec::new();
    let mut intern = |p: Vec3| -> u32 {
        let key = (
            (p.x * inv).round() as i64,
            (p.y * inv).round() as i64,
            (p.z * inv).round() as i64,
        );
        *vmap.entry(key).or_insert_with(|| {
            let id = verts.len() as u32;
            verts.push(p);
            id
        })
    };

    let mut indexed_tris: Vec<([u32; 3], Vec3)> = Vec::new();
    for poly in polys {
        let n = poly.plane.normal;
        if poly.verts.len() < 3 {
            continue;
        }
        let p0 = poly.verts[0];
        let i0 = intern(p0);
        for i in 1..(poly.verts.len() - 1) {
            let p1 = poly.verts[i];
            let p2 = poly.verts[i + 1];
            let area2 = (p1 - p0).cross(p2 - p0).length();
            if area2 < 1e-10 {
                continue;
            }
            let i1 = intern(p1);
            let i2 = intern(p2);
            if i0 != i1 && i1 != i2 && i2 != i0 {
                indexed_tris.push(([i0, i1, i2], n));
            }
        }
    }

    let stitched_tris = resolve_t_junctions(indexed_tris, &verts, 1e-4);

    for (tri, n) in stitched_tris {
        let base = out.positions.len() as u32;
        out.push_vertex(verts[tri[0] as usize], n, Vec2::ZERO);
        out.push_vertex(verts[tri[1] as usize], n, Vec2::ZERO);
        out.push_vertex(verts[tri[2] as usize], n, Vec2::ZERO);
        out.push_tri(base, base + 1, base + 2);
    }

    // Crease-angle-aware smooth normals: keeps flat faces razor-crisp while smoothing curved walls.
    if !out.positions.is_empty() {
        let mut buckets: HashMap<(i64, i64, i64), Vec<(usize, Vec3)>> = HashMap::new();
        for (i, &p) in out.positions.iter().enumerate() {
            let key = (
                (p.x * inv).round() as i64,
                (p.y * inv).round() as i64,
                (p.z * inv).round() as i64,
            );
            buckets.entry(key).or_default().push((i, out.normals[i]));
        }
        const CREASE_COS: f32 = 0.7071; // 45 degrees
        let mut smoothed = out.normals.clone();
        for entries in buckets.values() {
            for &(idx, n0) in entries {
                let mut acc = Vec3::ZERO;
                for &(_, n1) in entries {
                    if n0.dot(n1) >= CREASE_COS {
                        acc += n1;
                    }
                }
                smoothed[idx] = if acc.length_squared() > 1e-12 {
                    acc.normalize()
                } else {
                    n0
                };
            }
        }
        out.normals = smoothed;
    }

    out.ensure_box_uvs();
    out
}

fn csg_eps(a: &Mesh, b: &Mesh) -> f32 {
    let mut bb = a.bbox();
    bb.merge(b.bbox());
    (bb.size().max_element() * 1e-5).clamp(1e-5, 1e-2)
}

pub fn csg_union(a: &Mesh, b: &Mesh) -> Mesh {
    if a.indices.is_empty() {
        let mut out = b.clone();
        out.material = a.material.clone();
        out.ensure_box_uvs();
        return out;
    }
    if b.indices.is_empty() {
        let mut out = a.clone();
        out.ensure_box_uvs();
        return out;
    }
    let eps = csg_eps(a, b);
    if a.bbox().signed_gap(&b.bbox()) > eps {
        let mut out = a.clone();
        out.append(b);
        out.ensure_box_uvs();
        return out;
    }

    let mut node_a = BspNode::new(0);
    node_a.build(polygons_from_mesh(a), eps);
    let mut node_b = BspNode::new(0);
    node_b.build(polygons_from_mesh(b), eps);

    node_a.clip_to(&node_b, eps);
    node_b.clip_to(&node_a, eps);
    node_b.invert();
    node_b.clip_to(&node_a, eps);
    node_b.invert();
    node_a.build(node_b.all_polygons(), eps);

    mesh_from_polygons(node_a.all_polygons(), a)
}

pub fn csg_subtract(a: &Mesh, b: &Mesh) -> Mesh {
    if a.indices.is_empty() || b.indices.is_empty() {
        let mut out = a.clone();
        out.ensure_box_uvs();
        return out;
    }
    let eps = csg_eps(a, b);
    if a.bbox().signed_gap(&b.bbox()) > eps {
        let mut out = a.clone();
        out.ensure_box_uvs();
        return out;
    }

    let mut node_a = BspNode::new(0);
    node_a.build(polygons_from_mesh(a), eps);
    let mut node_b = BspNode::new(0);
    node_b.build(polygons_from_mesh(b), eps);

    node_a.invert();
    node_a.clip_to(&node_b, eps);
    node_b.clip_to(&node_a, eps);
    node_b.invert();
    node_b.clip_to(&node_a, eps);
    node_b.invert();
    node_a.build(node_b.all_polygons(), eps);
    node_a.invert();

    mesh_from_polygons(node_a.all_polygons(), a)
}

pub fn csg_intersect(a: &Mesh, b: &Mesh) -> Mesh {
    if a.indices.is_empty() || b.indices.is_empty() {
        let mut empty = Mesh::new();
        empty.material = a.material.clone();
        return empty;
    }
    let eps = csg_eps(a, b);
    if a.bbox().signed_gap(&b.bbox()) > eps {
        let mut empty = Mesh::new();
        empty.material = a.material.clone();
        return empty;
    }

    let mut node_a = BspNode::new(0);
    node_a.build(polygons_from_mesh(a), eps);
    let mut node_b = BspNode::new(0);
    node_b.build(polygons_from_mesh(b), eps);

    node_a.invert();
    node_b.clip_to(&node_a, eps);
    node_b.invert();
    node_a.clip_to(&node_b, eps);
    node_b.clip_to(&node_a, eps);
    node_a.build(node_b.all_polygons(), eps);
    node_a.invert();

    mesh_from_polygons(node_a.all_polygons(), a)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_box(size: Vec3) -> Mesh {
        let h = size * 0.5;
        let mut m = Mesh::new();
        let faces = [
            // +Z
            (
                [
                    Vec3::new(-h.x, -h.y, h.z),
                    Vec3::new(h.x, -h.y, h.z),
                    Vec3::new(h.x, h.y, h.z),
                    Vec3::new(-h.x, h.y, h.z),
                ],
                Vec3::Z,
            ),
            // -Z
            (
                [
                    Vec3::new(h.x, -h.y, -h.z),
                    Vec3::new(-h.x, -h.y, -h.z),
                    Vec3::new(-h.x, h.y, -h.z),
                    Vec3::new(h.x, h.y, -h.z),
                ],
                Vec3::NEG_Z,
            ),
            // +X
            (
                [
                    Vec3::new(h.x, -h.y, h.z),
                    Vec3::new(h.x, -h.y, -h.z),
                    Vec3::new(h.x, h.y, -h.z),
                    Vec3::new(h.x, h.y, h.z),
                ],
                Vec3::X,
            ),
            // -X
            (
                [
                    Vec3::new(-h.x, -h.y, -h.z),
                    Vec3::new(-h.x, -h.y, h.z),
                    Vec3::new(-h.x, h.y, h.z),
                    Vec3::new(-h.x, h.y, -h.z),
                ],
                Vec3::NEG_X,
            ),
            // +Y
            (
                [
                    Vec3::new(-h.x, h.y, h.z),
                    Vec3::new(h.x, h.y, h.z),
                    Vec3::new(h.x, h.y, -h.z),
                    Vec3::new(-h.x, h.y, -h.z),
                ],
                Vec3::Y,
            ),
            // -Y
            (
                [
                    Vec3::new(-h.x, -h.y, -h.z),
                    Vec3::new(h.x, -h.y, -h.z),
                    Vec3::new(h.x, -h.y, h.z),
                    Vec3::new(-h.x, -h.y, h.z),
                ],
                Vec3::NEG_Y,
            ),
        ];

        for (corners, n) in faces {
            let b = m.positions.len() as u32;
            m.push_vertex(corners[0], n, Vec2::new(0.0, 0.0));
            m.push_vertex(corners[1], n, Vec2::new(1.0, 0.0));
            m.push_vertex(corners[2], n, Vec2::new(1.0, 1.0));
            m.push_vertex(corners[3], n, Vec2::new(0.0, 1.0));
            m.push_quad(b, b + 1, b + 2, b + 3);
        }
        m
    }

    fn make_cylinder(radius: f32, height: f32, segs: usize) -> Mesh {
        let mut m = Mesh::new();
        let hh = height * 0.5;
        let top_c = m.push_vertex(Vec3::new(0.0, hh, 0.0), Vec3::Y, Vec2::splat(0.5));
        let bot_c = m.push_vertex(Vec3::new(0.0, -hh, 0.0), Vec3::NEG_Y, Vec2::splat(0.5));

        for i in 0..segs {
            let a0 = TAU * (i as f32) / (segs as f32);
            let a1 = TAU * ((i + 1) as f32) / (segs as f32);
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();

            let p0b = Vec3::new(c0 * radius, -hh, s0 * radius);
            let p1b = Vec3::new(c1 * radius, -hh, s1 * radius);
            let p0t = Vec3::new(c0 * radius, hh, s0 * radius);
            let p1t = Vec3::new(c1 * radius, hh, s1 * radius);

            // Side quad (CCW looking from outside)
            let b = m.positions.len() as u32;
            m.push_vertex(p0b, Vec3::new(c0, 0.0, s0), Vec2::new(0.0, 0.0));
            m.push_vertex(p1b, Vec3::new(c1, 0.0, s1), Vec2::new(1.0, 0.0));
            m.push_vertex(p1t, Vec3::new(c1, 0.0, s1), Vec2::new(1.0, 1.0));
            m.push_vertex(p0t, Vec3::new(c0, 0.0, s0), Vec2::new(0.0, 1.0));
            m.push_quad(b, b + 3, b + 2, b + 1);

            // Top cap (normal +Y)
            let t0 = m.push_vertex(p0t, Vec3::Y, Vec2::new(c0, s0));
            let t1 = m.push_vertex(p1t, Vec3::Y, Vec2::new(c1, s1));
            m.push_tri(top_c, t1, t0);

            // Bottom cap (normal -Y)
            let d0 = m.push_vertex(p0b, Vec3::NEG_Y, Vec2::new(c0, s0));
            let d1 = m.push_vertex(p1b, Vec3::NEG_Y, Vec2::new(c1, s1));
            m.push_tri(bot_c, d0, d1);
        }
        m
    }

    #[test]
    fn test_bevel_box_all_and_top_rim() {
        let cube = make_box(Vec3::ONE);
        let orig_stats = cube.analyze();
        assert!(orig_stats.watertight);

        let beveled_all = bevel(&cube, 0.08, "all");
        let stats_all = beveled_all.analyze();
        assert!(
            stats_all.watertight,
            "bevel(all) must stay watertight: boundary={}, non_manifold={}",
            stats_all.boundary_edges, stats_all.non_manifold_edges
        );
        assert_eq!(stats_all.genus, 0);
        assert_eq!(stats_all.triangles, 44);
        assert!(
            stats_all.volume < orig_stats.volume && stats_all.volume > 0.85,
            "unexpected bevel(all) volume: {}",
            stats_all.volume
        );

        let beveled_top = bevel(&cube, 0.1, "top_rim");
        let stats_top = beveled_top.analyze();
        assert!(
            stats_top.watertight,
            "bevel(top_rim) must stay watertight: boundary={}, non_manifold={}",
            stats_top.boundary_edges, stats_top.non_manifold_edges
        );
        assert_eq!(stats_top.genus, 0);
        assert_eq!(stats_top.triangles, 20);
        assert!(
            stats_top.volume < orig_stats.volume && stats_top.volume > 0.95,
            "unexpected bevel(top_rim) volume: {}",
            stats_top.volume
        );

        let cyl = make_cylinder(0.5, 1.0, 20);
        let cyl_stats = cyl.analyze();
        assert!(cyl_stats.watertight);
        let cyl_bevel = bevel(&cyl, 0.05, "top_rim");
        let cyl_b_stats = cyl_bevel.analyze();
        assert!(
            cyl_b_stats.watertight,
            "bevel cylinder top_rim must stay watertight: boundary={}, non_manifold={}",
            cyl_b_stats.boundary_edges, cyl_b_stats.non_manifold_edges
        );
        assert!(cyl_b_stats.volume < cyl_stats.volume);
    }

    #[test]
    fn test_subdivide_smooth() {
        let cube = make_box(Vec3::ONE);
        let sub = subdivide_smooth(&cube, 2);
        let stats = sub.analyze();
        assert!(
            stats.watertight,
            "subdivide_smooth must stay watertight: boundary={}, non_manifold={}",
            stats.boundary_edges, stats.non_manifold_edges
        );
        assert_eq!(stats.triangles, 12 * 16);
        assert_eq!(stats.genus, 0);
        // Smooth cube should shrink toward a rounded organic form.
        assert!(stats.volume > 0.25 && stats.volume < 0.85);
    }

    #[test]
    fn test_twist() {
        let tall = make_box(Vec3::new(0.4, 2.0, 0.4));
        let orig_bb = tall.bbox();
        let twisted = twist(&tall, 90.0, 1);
        let twisted_bb = twisted.bbox();
        // Height along twist axis must stay identical.
        assert!((twisted_bb.min.y - orig_bb.min.y).abs() < 1e-4);
        assert!((twisted_bb.max.y - orig_bb.max.y).abs() < 1e-4);
        // Top corner (0.2, 1.0, 0.2) rotated +90 deg around Y (u=Z, v=X) changes position.
        let top_moved = twisted
            .positions
            .iter()
            .zip(tall.positions.iter())
            .filter(|(np, op)| (op.y - orig_bb.max.y).abs() < 1e-4 && np.distance(**op) > 0.1)
            .count();
        assert!(top_moved > 0);
        // Base vertices (t = 0) remain unrotated.
        for (np, op) in twisted.positions.iter().zip(tall.positions.iter()) {
            if (op.y - orig_bb.min.y).abs() < 1e-4 {
                assert!(np.distance(*op) < 1e-4);
            }
        }
    }

    #[test]
    fn test_pattern_radial() {
        let unit = make_box(Vec3::splat(0.2));
        let ring = pattern_radial(&unit, 6, 2.0, 1);
        assert_eq!(ring.indices.len(), unit.indices.len() * 6);
        let bb = ring.bbox();
        assert!(bb.max.x > 1.8 && bb.min.x < -1.8);
        assert!(bb.max.z > 1.5 && bb.min.z < -1.5);
        assert!(ring.analyze().watertight);
        assert_eq!(ring.analyze().shells, 6);
    }

    #[test]
    fn test_csg_subtract_union_intersect() {
        let mut a = make_box(Vec3::ONE);
        a.material.name = "steel".to_string();
        let b = translate(&make_box(Vec3::splat(0.5)), Vec3::new(0.0, 0.3, 0.0));

        // Intersection box: x,z in [-0.25, 0.25], y in [0.05, 0.5] => vol = 0.5*0.5*0.45 = 0.1125
        let sub = csg_subtract(&a, &b);
        let sub_stats = sub.analyze();
        assert_eq!(sub.material.name, "steel");
        assert!(
            sub_stats.watertight,
            "csg_subtract must stay watertight: boundary={}, non_manifold={}",
            sub_stats.boundary_edges, sub_stats.non_manifold_edges
        );
        assert!(
            (sub_stats.volume - 0.8875).abs() < 1e-3,
            "expected volume ~0.8875, got {}",
            sub_stats.volume
        );

        let uni = csg_union(&a, &b);
        let uni_stats = uni.analyze();
        assert!(uni_stats.watertight);
        // Union volume = 1.0 + 0.125 - 0.1125 = 1.0125
        assert!(
            (uni_stats.volume - 1.0125).abs() < 1e-3,
            "expected volume ~1.0125, got {}",
            uni_stats.volume
        );

        let inter = csg_intersect(&a, &b);
        let inter_stats = inter.analyze();
        assert!(inter_stats.watertight);
        assert!(
            (inter_stats.volume - 0.1125).abs() < 1e-3,
            "expected volume ~0.1125, got {}",
            inter_stats.volume
        );

        // Disjoint fast path
        let far = translate(&b, Vec3::new(10.0, 0.0, 0.0));
        assert!(csg_intersect(&a, &far).indices.is_empty());
        assert!((csg_subtract(&a, &far).analyze().volume - 1.0).abs() < 1e-4);
        assert!((csg_union(&a, &far).analyze().volume - 1.125).abs() < 1e-4);
    }

    #[test]
    fn test_placement_shell_smooth_mirror_and_deformers() {
        let cube = make_box(Vec3::ONE);
        let g = ground(&cube);
        assert!((g.bbox().min.y).abs() < 1e-5);
        assert!(center(&g).bbox().center().length() < 1e-5);

        let on_top = place_relative(&cube, &g.bbox(), Side::Top, 0.2);
        assert!((on_top.bbox().min.y - 1.2).abs() < 1e-5);

        let aligned = align_axis(&cube, 0, AlignMode::Max, 5.0);
        assert!((aligned.bbox().max.x - 5.0).abs() < 1e-5);

        let hollowed = shell(&cube, 0.1);
        let h_stats = hollowed.analyze();
        assert!(h_stats.watertight);
        assert_eq!(h_stats.shells, 2);

        let smoothed = smooth_laplacian(&subdivide_smooth(&cube, 1), 3, 0.4);
        assert!(smoothed.analyze().watertight);

        let mirrored = mirror(&translate(&cube, Vec3::new(2.0, 0.0, 0.0)), 0, true);
        let m_stats = mirrored.analyze();
        assert!(m_stats.watertight);
        assert_eq!(m_stats.shells, 2);

        let lin = pattern_linear(&cube, 3, Vec3::new(2.0, 0.0, 0.0));
        assert_eq!(lin.indices.len(), cube.indices.len() * 3);

        assert!(bend(&cube, 45.0, 1).analyze().watertight);
        assert!(taper(&cube, -0.5, 1).analyze().watertight);
        assert!(wave(&cube, 0.1, 1.0, 0.0, 1).analyze().watertight);
        assert!(displace_noise(&subdivide_smooth(&cube, 1), 0.05, 2.0, 42)
            .analyze()
            .watertight);
        assert!(inflate(&cube, 0.1).analyze().volume > cube.analyze().volume);
    }
}
