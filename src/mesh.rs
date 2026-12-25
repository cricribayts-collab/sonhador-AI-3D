use crate::math::{fbm3, Aabb};
use glam::{Mat3, Mat4, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub enum ProceduralPattern {
    Solid,
    Checker { scale: f32, color2: [f32; 3] },
    Stripes { scale: f32, color2: [f32; 3] },
    Grid { scale: f32, color2: [f32; 3] },
    Noise { scale: f32, color2: [f32; 3] },
}

impl Default for ProceduralPattern {
    fn default() -> Self {
        Self::Solid
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Material {
    pub name: String,
    pub color: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub opacity: f32,
    pub pattern: ProceduralPattern,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            name: "default".to_string(),
            color: [0.76, 0.78, 0.82],
            metallic: 0.15,
            roughness: 0.45,
            emissive: [0.0, 0.0, 0.0],
            opacity: 1.0,
            pattern: ProceduralPattern::Solid,
        }
    }
}

impl Material {
    pub fn sample_albedo(&self, uv: Vec2, world_pos: Vec3) -> Vec3 {
        let base = Vec3::from(self.color);
        match self.pattern {
            ProceduralPattern::Solid => base,
            ProceduralPattern::Checker { scale, color2 } => {
                let u = (uv.x * scale).floor() as i32;
                let v = (uv.y * scale).floor() as i32;
                if (u + v) & 1 == 0 {
                    base
                } else {
                    Vec3::from(color2)
                }
            }
            ProceduralPattern::Stripes { scale, color2 } => {
                let s = (uv.x * scale * std::f32::consts::TAU).sin();
                let t = if s >= 0.0 { 0.0 } else { 1.0 };
                base.lerp(Vec3::from(color2), t)
            }
            ProceduralPattern::Grid { scale, color2 } => {
                let fx = (uv.x * scale).fract().abs();
                let fy = (uv.y * scale).fract().abs();
                if fx < 0.07 || fy < 0.07 || fx > 0.93 || fy > 0.93 {
                    Vec3::from(color2)
                } else {
                    base
                }
            }
            ProceduralPattern::Noise { scale, color2 } => {
                let n = (fbm3(world_pos * scale, 1337, 3) * 0.5 + 0.5).clamp(0.0, 1.0);
                base.lerp(Vec3::from(color2), n)
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MorphTarget {
    pub name: String,
    pub deltas: Vec<Vec3>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Mesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<Vec2>,
    pub indices: Vec<[u32; 3]>,
    pub material: Material,
    /// Optional skeletal skinning: up to 4 bone indices & weights per vertex.
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
    /// Optional blend shapes / morph targets for expressive animations.
    pub morph_targets: Vec<MorphTarget>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshStats {
    pub vertices: usize,
    pub triangles: usize,
    pub watertight: bool,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub shells: usize,
    pub genus: i32,
    pub volume: f32,
    pub surface_area: f32,
    pub bbox: Aabb,
}

impl Default for Mesh {
    fn default() -> Self {
        Self::new()
    }
}

impl Mesh {
    pub fn new() -> Self {
        Self {
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            indices: Vec::new(),
            material: Material::default(),
            joints: Vec::new(),
            weights: Vec::new(),
            morph_targets: Vec::new(),
        }
    }

    pub fn push_vertex(&mut self, pos: Vec3, normal: Vec3, uv: Vec2) -> u32 {
        let idx = self.positions.len() as u32;
        self.positions.push(pos);
        self.normals.push(normal);
        self.uvs.push(uv);
        idx
    }

    pub fn push_tri(&mut self, a: u32, b: u32, c: u32) {
        if a != b && b != c && c != a {
            self.indices.push([a, b, c]);
        }
    }

    pub fn push_quad(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.push_tri(a, b, c);
        self.push_tri(a, c, d);
    }

    pub fn bbox(&self) -> Aabb {
        Aabb::from_points(self.positions.iter().copied())
    }

    pub fn transform_in_place(&mut self, m: Mat4) {
        let normal_mat = Mat3::from_mat4(m).inverse().transpose();
        for p in &mut self.positions {
            *p = m.transform_point3(*p);
        }
        for n in &mut self.normals {
            *n = (normal_mat * *n).normalize_or_zero();
        }
        // Check if determinant flipped winding
        if m.determinant() < 0.0 {
            for tri in &mut self.indices {
                tri.swap(1, 2);
            }
            for n in &mut self.normals {
                *n = -*n;
            }
        }
    }

    pub fn transformed(&self, m: Mat4) -> Self {
        let mut copy = self.clone();
        copy.transform_in_place(m);
        copy
    }

    pub fn append(&mut self, other: &Mesh) {
        let base = self.positions.len() as u32;
        self.positions.extend_from_slice(&other.positions);
        self.normals.extend_from_slice(&other.normals);
        self.uvs.extend_from_slice(&other.uvs);
        for &[a, b, c] in &other.indices {
            self.indices.push([a + base, b + base, c + base]);
        }
        if !self.joints.is_empty() || !other.joints.is_empty() {
            let old_len = base as usize;
            self.joints.resize(old_len, [0; 4]);
            self.weights.resize(old_len, [1.0, 0.0, 0.0, 0.0]);
            if other.joints.len() == other.positions.len() {
                self.joints.extend_from_slice(&other.joints);
                self.weights.extend_from_slice(&other.weights);
            } else {
                self.joints.resize(self.positions.len(), [0; 4]);
                self.weights
                    .resize(self.positions.len(), [1.0, 0.0, 0.0, 0.0]);
            }
        }
    }

    pub fn recompute_normals(&mut self) {
        self.normals.clear();
        self.normals.resize(self.positions.len(), Vec3::ZERO);
        for &[a, b, c] in &self.indices {
            let pa = self.positions[a as usize];
            let pb = self.positions[b as usize];
            let pc = self.positions[c as usize];
            let fnrm = (pb - pa).cross(pc - pa);
            self.normals[a as usize] += fnrm;
            self.normals[b as usize] += fnrm;
            self.normals[c as usize] += fnrm;
        }
        for n in &mut self.normals {
            if n.length_squared() > 1e-12 {
                *n = n.normalize();
            } else {
                *n = Vec3::Y;
            }
        }
    }

    pub fn recompute_flat_normals(&mut self) {
        let mut new_pos = Vec::with_capacity(self.indices.len() * 3);
        let mut new_nrm = Vec::with_capacity(self.indices.len() * 3);
        let mut new_uv = Vec::with_capacity(self.indices.len() * 3);
        let mut new_idx = Vec::with_capacity(self.indices.len());
        for &[a, b, c] in &self.indices {
            let pa = self.positions[a as usize];
            let pb = self.positions[b as usize];
            let pc = self.positions[c as usize];
            let n = (pb - pa).cross(pc - pa).normalize_or_zero();
            let base = new_pos.len() as u32;
            new_pos.extend_from_slice(&[pa, pb, pc]);
            new_nrm.extend_from_slice(&[n, n, n]);
            new_uv.extend_from_slice(&[
                self.uvs[a as usize],
                self.uvs[b as usize],
                self.uvs[c as usize],
            ]);
            new_idx.push([base, base + 1, base + 2]);
        }
        self.positions = new_pos;
        self.normals = new_nrm;
        self.uvs = new_uv;
        self.indices = new_idx;
        self.joints.clear();
        self.weights.clear();
    }

    /// Welds spatially identical vertices (within `eps`) so topology checks and smooth modifiers work cleanly.
    pub fn weld_vertices(&self, eps: f32) -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let inv = 1.0 / eps.max(1e-6);
        let mut map: HashMap<(i64, i64, i64), u32> = HashMap::new();
        let mut verts: Vec<Vec3> = Vec::new();
        let mut remap: Vec<u32> = Vec::with_capacity(self.positions.len());
        for &p in &self.positions {
            let key = (
                (p.x * inv).round() as i64,
                (p.y * inv).round() as i64,
                (p.z * inv).round() as i64,
            );
            let idx = *map.entry(key).or_insert_with(|| {
                let id = verts.len() as u32;
                verts.push(p);
                id
            });
            remap.push(idx);
        }
        let mut tris = Vec::with_capacity(self.indices.len());
        for &[a, b, c] in &self.indices {
            let ra = remap[a as usize];
            let rb = remap[b as usize];
            let rc = remap[c as usize];
            if ra != rb && rb != rc && rc != ra {
                tris.push([ra, rb, rc]);
            }
        }
        (verts, tris)
    }

    /// Computes strict geometric invariants (watertight, non-manifold edges, genus, shells, volume, area).
    pub fn analyze(&self) -> MeshStats {
        let (verts, tris) = self.weld_vertices(1e-4);
        let mut undirected_edges: HashMap<(u32, u32), usize> = HashMap::new();
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); verts.len()];
        let mut volume = 0.0_f64;
        let mut area = 0.0_f64;

        for &[a, b, c] in &tris {
            let pa = verts[a as usize];
            let pb = verts[b as usize];
            let pc = verts[c as usize];
            volume += (pa.dot(pb.cross(pc)) as f64) / 6.0;
            area += 0.5 * ((pb - pa).cross(pc - pa).length() as f64);

            for &(u, v) in &[(a, b), (b, c), (c, a)] {
                let key = if u < v { (u, v) } else { (v, u) };
                *undirected_edges.entry(key).or_insert(0) += 1;
                adj[u as usize].push(v);
                adj[v as usize].push(u);
            }
        }

        let mut boundary_edges = 0usize;
        let mut non_manifold_edges = 0usize;
        for &count in undirected_edges.values() {
            if count == 1 {
                boundary_edges += 1;
            } else if count > 2 {
                non_manifold_edges += 1;
            }
        }

        // Count connected shells via BFS over used vertices
        let mut used = vec![false; verts.len()];
        for &[a, b, c] in &tris {
            used[a as usize] = true;
            used[b as usize] = true;
            used[c as usize] = true;
        }
        let mut visited = vec![false; verts.len()];
        let mut shells = 0usize;
        let mut active_verts = 0usize;
        for v in 0..verts.len() {
            if !used[v] {
                continue;
            }
            active_verts += 1;
            if visited[v] {
                continue;
            }
            shells += 1;
            let mut q = VecDeque::new();
            q.push_back(v as u32);
            visited[v] = true;
            while let Some(cur) = q.pop_front() {
                for &nxt in &adj[cur as usize] {
                    if !visited[nxt as usize] {
                        visited[nxt as usize] = true;
                        q.push_back(nxt);
                    }
                }
            }
        }

        let watertight = !tris.is_empty() && boundary_edges == 0 && non_manifold_edges == 0;
        let euler = active_verts as i32 - undirected_edges.len() as i32 + tris.len() as i32;
        // For C closed manifold shells: chi = 2*C - 2*g => g = C - chi/2
        let genus = if watertight {
            (shells as i32) - euler / 2
        } else {
            0
        };

        MeshStats {
            vertices: self.positions.len(),
            triangles: self.indices.len(),
            watertight,
            boundary_edges,
            non_manifold_edges,
            shells,
            genus,
            volume: volume.abs() as f32,
            surface_area: area as f32,
            bbox: self.bbox(),
        }
    }

    /// Applies active morph target weights and optional skeletal skinning matrices to produce a posed mesh.
    pub fn evaluate_deformed(&self, morph_weights: &HashMap<String, f32>, bone_mats: &[Mat4]) -> Mesh {
        let mut out = self.clone();

        // 1. Apply morph targets (blend shapes)
        if !morph_weights.is_empty() && !self.morph_targets.is_empty() {
            for target in &self.morph_targets {
                if let Some(&w) = morph_weights.get(&target.name) {
                    if w.abs() > 1e-5 && target.deltas.len() == out.positions.len() {
                        for (p, d) in out.positions.iter_mut().zip(target.deltas.iter()) {
                            *p += *d * w;
                        }
                    }
                }
            }
        }

        // 2. Apply Linear Blend Skinning if skeleton matrices are provided
        if !bone_mats.is_empty() && self.joints.len() == out.positions.len() {
            for i in 0..out.positions.len() {
                let j = self.joints[i];
                let w = self.weights[i];
                let mut m = Mat4::ZERO;
                let mut wsum = 0.0;
                for k in 0..4 {
                    if w[k] > 0.0 {
                        let bi = (j[k] as usize).min(bone_mats.len() - 1);
                        m += bone_mats[bi] * w[k];
                        wsum += w[k];
                    }
                }
                if wsum > 1e-5 {
                    let p = out.positions[i];
                    let n = out.normals[i];
                    out.positions[i] = m.transform_point3(p);
                    out.normals[i] = (Mat3::from_mat4(m) * n).normalize_or_zero();
                }
            }
        }

        if !morph_weights.is_empty() && !self.morph_targets.is_empty() {
            out.recompute_normals();
        }
        out
    }

    /// Generates clean UV projection for meshes lacking UVs or after CSG.
    pub fn ensure_box_uvs(&mut self) {
        self.uvs.resize(self.positions.len(), Vec2::ZERO);
        for i in 0..self.positions.len() {
            let p = self.positions[i];
            let n = self.normals.get(i).copied().unwrap_or(Vec3::Y).abs();
            self.uvs[i] = if n.x >= n.y && n.x >= n.z {
                Vec2::new(p.z, p.y)
            } else if n.y >= n.x && n.y >= n.z {
                Vec2::new(p.x, p.z)
            } else {
                Vec2::new(p.x, p.y)
            };
        }
    }

    /// Returns welded edges grouped by semantic feature selectors (top_rim, bottom_rim, vertical, all).
    pub fn select_vertices_semantic(&self, selector: &str) -> HashSet<usize> {
        let bb = self.bbox();
        let eps = (bb.size().max_element() * 0.03).max(1e-3);
        let mut selected = HashSet::new();
        match selector.to_lowercase().as_str() {
            "all" | "*" => {
                for i in 0..self.positions.len() {
                    selected.insert(i);
                }
            }
            "top" | "top_rim" => {
                for (i, p) in self.positions.iter().enumerate() {
                    if (p.y - bb.max.y).abs() <= eps {
                        selected.insert(i);
                    }
                }
            }
            "bottom" | "bottom_rim" => {
                for (i, p) in self.positions.iter().enumerate() {
                    if (p.y - bb.min.y).abs() <= eps {
                        selected.insert(i);
                    }
                }
            }
            "front" => {
                for (i, p) in self.positions.iter().enumerate() {
                    if (p.z - bb.max.z).abs() <= eps {
                        selected.insert(i);
                    }
                }
            }
            "back" => {
                for (i, p) in self.positions.iter().enumerate() {
                    if (p.z - bb.min.z).abs() <= eps {
                        selected.insert(i);
                    }
                }
            }
            "left" => {
                for (i, p) in self.positions.iter().enumerate() {
                    if (p.x - bb.min.x).abs() <= eps {
                        selected.insert(i);
                    }
                }
            }
            "right" => {
                for (i, p) in self.positions.iter().enumerate() {
                    if (p.x - bb.max.x).abs() <= eps {
                        selected.insert(i);
                    }
                }
            }
            "outer" | "outer_rim" => {
                let c = bb.center();
                let mut max_r = 0.0_f32;
                for p in &self.positions {
                    let r = Vec2::new(p.x - c.x, p.z - c.z).length();
                    max_r = max_r.max(r);
                }
                for (i, p) in self.positions.iter().enumerate() {
                    let r = Vec2::new(p.x - c.x, p.z - c.z).length();
                    if (r - max_r).abs() <= eps {
                        selected.insert(i);
                    }
                }
            }
            _ => {
                for i in 0..self.positions.len() {
                    selected.insert(i);
                }
            }
        }
        selected
    }
}
