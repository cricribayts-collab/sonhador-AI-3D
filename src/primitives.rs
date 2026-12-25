use crate::math::eval_catmull_rom;
use crate::mesh::Mesh;
use glam::{Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub fn make_box(w: f32, h: f32, d: f32) -> Mesh {
    let mut m = Mesh::new();
    let hx = w * 0.5;
    let hy = h * 0.5;
    let hz = d * 0.5;

    let faces: [([Vec3; 4], Vec3); 6] = [
        // +Z front
        (
            [
                Vec3::new(-hx, -hy, hz),
                Vec3::new(hx, -hy, hz),
                Vec3::new(hx, hy, hz),
                Vec3::new(-hx, hy, hz),
            ],
            Vec3::Z,
        ),
        // -Z back
        (
            [
                Vec3::new(hx, -hy, -hz),
                Vec3::new(-hx, -hy, -hz),
                Vec3::new(-hx, hy, -hz),
                Vec3::new(hx, hy, -hz),
            ],
            Vec3::NEG_Z,
        ),
        // +X right
        (
            [
                Vec3::new(hx, -hy, hz),
                Vec3::new(hx, -hy, -hz),
                Vec3::new(hx, hy, -hz),
                Vec3::new(hx, hy, hz),
            ],
            Vec3::X,
        ),
        // -X left
        (
            [
                Vec3::new(-hx, -hy, -hz),
                Vec3::new(-hx, -hy, hz),
                Vec3::new(-hx, hy, hz),
                Vec3::new(-hx, hy, -hz),
            ],
            Vec3::NEG_X,
        ),
        // +Y top
        (
            [
                Vec3::new(-hx, hy, hz),
                Vec3::new(hx, hy, hz),
                Vec3::new(hx, hy, -hz),
                Vec3::new(-hx, hy, -hz),
            ],
            Vec3::Y,
        ),
        // -Y bottom
        (
            [
                Vec3::new(-hx, -hy, -hz),
                Vec3::new(hx, -hy, -hz),
                Vec3::new(hx, -hy, hz),
                Vec3::new(-hx, -hy, hz),
            ],
            Vec3::NEG_Y,
        ),
    ];

    let uvs = [
        Vec2::new(0.0, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(1.0, 1.0),
        Vec2::new(0.0, 1.0),
    ];

    for (verts, n) in faces {
        let a = m.push_vertex(verts[0], n, uvs[0]);
        let b = m.push_vertex(verts[1], n, uvs[1]);
        let c = m.push_vertex(verts[2], n, uvs[2]);
        let d = m.push_vertex(verts[3], n, uvs[3]);
        m.push_quad(a, b, c, d);
    }
    m
}

pub fn make_sphere(radius: f32, segments: u32) -> Mesh {
    let segs = segments.max(8);
    let rings = (segs / 2).max(6);
    let mut m = Mesh::new();

    for r in 0..=rings {
        let v = r as f32 / rings as f32;
        let phi = v * PI;
        let sin_phi = phi.sin();
        let cos_phi = phi.cos();
        for s in 0..=segs {
            let u = s as f32 / segs as f32;
            let theta = u * TAU;
            let n = Vec3::new(sin_phi * theta.cos(), cos_phi, sin_phi * theta.sin());
            m.push_vertex(n * radius, n, Vec2::new(u, v));
        }
    }

    let stride = segs + 1;
    for r in 0..rings {
        for s in 0..segs {
            let a = r * stride + s;
            let b = a + 1;
            let c = (r + 1) * stride + s + 1;
            let d = (r + 1) * stride + s;
            if r != 0 {
                m.push_tri(a, c, b);
            }
            if r != rings - 1 {
                m.push_tri(a, d, c);
            }
        }
    }
    m
}

pub fn make_cylinder(r_bottom: f32, r_top: f32, height: f32, segments: u32) -> Mesh {
    let segs = segments.max(3);
    let mut m = Mesh::new();
    let hy = height * 0.5;
    let slope = (r_bottom - r_top) / height.max(1e-5);

    // Side ring vertices
    for i in 0..=segs {
        let u = i as f32 / segs as f32;
        let ang = u * TAU;
        let ca = ang.cos();
        let sa = ang.sin();
        let n = Vec3::new(ca, slope, sa).normalize_or_zero();
        m.push_vertex(Vec3::new(ca * r_bottom, -hy, sa * r_bottom), n, Vec2::new(u, 0.0));
        m.push_vertex(Vec3::new(ca * r_top, hy, sa * r_top), n, Vec2::new(u, 1.0));
    }

    for i in 0..segs {
        let b0 = i * 2;
        let t0 = b0 + 1;
        let b1 = b0 + 2;
        let t1 = b0 + 3;
        if r_bottom > 1e-6 && r_top > 1e-6 {
            m.push_tri(b0, t0, t1);
            m.push_tri(b0, t1, b1);
        } else if r_top <= 1e-6 {
            m.push_tri(b0, t0, b1);
        } else {
            m.push_tri(b0, t0, t1);
        }
    }

    // Top cap
    if r_top > 1e-6 {
        let center = m.push_vertex(Vec3::new(0.0, hy, 0.0), Vec3::Y, Vec2::new(0.5, 0.5));
        let start = m.positions.len() as u32;
        for i in 0..=segs {
            let ang = (i as f32 / segs as f32) * TAU;
            let ca = ang.cos();
            let sa = ang.sin();
            m.push_vertex(
                Vec3::new(ca * r_top, hy, sa * r_top),
                Vec3::Y,
                Vec2::new(0.5 + ca * 0.5, 0.5 + sa * 0.5),
            );
        }
        for i in 0..segs {
            m.push_tri(center, start + i + 1, start + i);
        }
    }

    // Bottom cap
    if r_bottom > 1e-6 {
        let center = m.push_vertex(Vec3::new(0.0, -hy, 0.0), Vec3::NEG_Y, Vec2::new(0.5, 0.5));
        let start = m.positions.len() as u32;
        for i in 0..=segs {
            let ang = (i as f32 / segs as f32) * TAU;
            let ca = ang.cos();
            let sa = ang.sin();
            m.push_vertex(
                Vec3::new(ca * r_bottom, -hy, sa * r_bottom),
                Vec3::NEG_Y,
                Vec2::new(0.5 + ca * 0.5, 0.5 + sa * 0.5),
            );
        }
        for i in 0..segs {
            m.push_tri(center, start + i, start + i + 1);
        }
    }

    m
}

pub fn make_torus(major_r: f32, minor_r: f32, major_segs: u32, minor_segs: u32) -> Mesh {
    let u_segs = major_segs.max(8);
    let v_segs = minor_segs.max(6);
    let mut m = Mesh::new();

    for i in 0..=u_segs {
        let u = i as f32 / u_segs as f32;
        let theta = u * TAU;
        let ct = theta.cos();
        let st = theta.sin();
        for j in 0..=v_segs {
            let v = j as f32 / v_segs as f32;
            let phi = v * TAU;
            let cp = phi.cos();
            let sp = phi.sin();
            let r = major_r + minor_r * cp;
            let pos = Vec3::new(r * ct, minor_r * sp, r * st);
            let nrm = Vec3::new(cp * ct, sp, cp * st).normalize();
            m.push_vertex(pos, nrm, Vec2::new(u, v));
        }
    }

    let stride = v_segs + 1;
    for i in 0..u_segs {
        for j in 0..v_segs {
            let a = i * stride + j;
            let b = (i + 1) * stride + j;
            let c = (i + 1) * stride + j + 1;
            let d = i * stride + j + 1;
            m.push_tri(a, c, b);
            m.push_tri(a, d, c);
        }
    }
    m
}

pub fn make_capsule(radius: f32, cylinder_height: f32, segments: u32) -> Mesh {
    let segs = segments.max(8);
    let hemi_rings = (segs / 4).max(4);
    let half_h = cylinder_height * 0.5;
    let mut profile: Vec<(f32, f32)> = Vec::new();

    // Bottom pole to bottom equator
    for i in 0..=hemi_rings {
        let a = -PI * 0.5 + (i as f32 / hemi_rings as f32) * (PI * 0.5);
        profile.push((radius * a.cos(), -half_h + radius * a.sin()));
    }
    // Top equator to top pole
    for i in 0..=hemi_rings {
        let a = (i as f32 / hemi_rings as f32) * (PI * 0.5);
        profile.push((radius * a.cos(), half_h + radius * a.sin()));
    }

    make_lathe(&profile, segs)
}

pub fn make_plane(w: f32, d: f32, segs: u32) -> Mesh {
    let s = segs.max(1);
    let mut m = Mesh::new();
    for iz in 0..=s {
        let v = iz as f32 / s as f32;
        let z = (v - 0.5) * d;
        for ix in 0..=s {
            let u = ix as f32 / s as f32;
            let x = (u - 0.5) * w;
            m.push_vertex(Vec3::new(x, 0.0, z), Vec3::Y, Vec2::new(u, v));
        }
    }
    let stride = s + 1;
    for iz in 0..s {
        for ix in 0..s {
            let a = iz * stride + ix;
            let b = a + 1;
            let c = (iz + 1) * stride + ix + 1;
            let d = (iz + 1) * stride + ix;
            m.push_tri(a, d, c);
            m.push_tri(a, c, b);
        }
    }
    m
}

/// Revolves a 2D (radius, y) profile around the Y axis to create watertight vessels, rockets, wheels, etc.
pub fn make_lathe(profile: &[(f32, f32)], segments: u32) -> Mesh {
    let segs = segments.max(6);
    let mut m = Mesh::new();
    if profile.len() < 2 {
        return m;
    }

    let rows = profile.len() as u32;
    for (r_idx, &(rad, y)) in profile.iter().enumerate() {
        let v = r_idx as f32 / (profile.len() - 1) as f32;
        for s in 0..=segs {
            let u = s as f32 / segs as f32;
            let ang = u * TAU;
            let pos = Vec3::new(rad.max(0.0) * ang.cos(), y, rad.max(0.0) * ang.sin());
            m.push_vertex(pos, Vec3::Y, Vec2::new(u, v));
        }
    }

    let stride = segs + 1;
    for r in 0..(rows - 1) {
        let r0 = profile[r as usize].0;
        let r1 = profile[(r + 1) as usize].0;
        for s in 0..segs {
            let a = r * stride + s;
            let b = a + 1;
            let c = (r + 1) * stride + s + 1;
            let d = (r + 1) * stride + s;
            if r0 > 1e-5 {
                m.push_tri(a, d, b);
            }
            if r1 > 1e-5 {
                m.push_tri(b, d, c);
            }
        }
    }

    // Cap bottom & top if open
    if profile.first().unwrap().0 > 1e-5 {
        let (r0, y0) = *profile.first().unwrap();
        let center = m.push_vertex(Vec3::new(0.0, y0, 0.0), Vec3::NEG_Y, Vec2::new(0.5, 0.5));
        let start = m.positions.len() as u32;
        for s in 0..=segs {
            let ang = (s as f32 / segs as f32) * TAU;
            m.push_vertex(
                Vec3::new(r0 * ang.cos(), y0, r0 * ang.sin()),
                Vec3::NEG_Y,
                Vec2::new(0.5 + 0.5 * ang.cos(), 0.5 + 0.5 * ang.sin()),
            );
        }
        for s in 0..segs {
            m.push_tri(center, start + s, start + s + 1);
        }
    }
    if profile.last().unwrap().0 > 1e-5 {
        let (r1, y1) = *profile.last().unwrap();
        let center = m.push_vertex(Vec3::new(0.0, y1, 0.0), Vec3::Y, Vec2::new(0.5, 0.5));
        let start = m.positions.len() as u32;
        for s in 0..=segs {
            let ang = (s as f32 / segs as f32) * TAU;
            m.push_vertex(
                Vec3::new(r1 * ang.cos(), y1, r1 * ang.sin()),
                Vec3::Y,
                Vec2::new(0.5 + 0.5 * ang.cos(), 0.5 + 0.5 * ang.sin()),
            );
        }
        for s in 0..segs {
            m.push_tri(center, start + s + 1, start + s);
        }
    }

    m.recompute_normals();
    m
}

/// Extrudes a 2D polygon along Z (centered at 0) with ear-clipping triangulation for concave shapes too!
pub fn make_extrude(points_in: &[Vec2], depth: f32) -> Mesh {
    let mut m = Mesh::new();
    if points_in.len() < 3 {
        return m;
    }

    // Ensure CCW winding
    let mut pts = points_in.to_vec();
    let signed_area: f32 = (0..pts.len())
        .map(|i| {
            let a = pts[i];
            let b = pts[(i + 1) % pts.len()];
            a.x * b.y - b.x * a.y
        })
        .sum();
    if signed_area < 0.0 {
        pts.reverse();
    }

    let hz = depth * 0.5;
    let tris_2d = triangulate_ear_clipping(&pts);

    // Front (+Z) cap
    let front_start = m.positions.len() as u32;
    for p in &pts {
        m.push_vertex(Vec3::new(p.x, p.y, hz), Vec3::Z, *p);
    }
    for [a, b, c] in &tris_2d {
        m.push_tri(front_start + *a as u32, front_start + *b as u32, front_start + *c as u32);
    }

    // Back (-Z) cap
    let back_start = m.positions.len() as u32;
    for p in &pts {
        m.push_vertex(Vec3::new(p.x, p.y, -hz), Vec3::NEG_Z, *p);
    }
    for [a, b, c] in &tris_2d {
        m.push_tri(back_start + *a as u32, back_start + *c as u32, back_start + *b as u32);
    }

    // Side walls
    let n = pts.len();
    for i in 0..n {
        let p0 = pts[i];
        let p1 = pts[(i + 1) % n];
        let edge = p1 - p0;
        let nrm = Vec3::new(edge.y, -edge.x, 0.0).normalize_or_zero();
        let a = m.push_vertex(Vec3::new(p0.x, p0.y, -hz), nrm, Vec2::new(0.0, 0.0));
        let b = m.push_vertex(Vec3::new(p1.x, p1.y, -hz), nrm, Vec2::new(1.0, 0.0));
        let c = m.push_vertex(Vec3::new(p1.x, p1.y, hz), nrm, Vec2::new(1.0, 1.0));
        let d = m.push_vertex(Vec3::new(p0.x, p0.y, hz), nrm, Vec2::new(0.0, 1.0));
        m.push_quad(a, b, c, d);
    }

    m
}

/// Sweeps a circular or polygonal profile along a smooth 3D Catmull-Rom path.
pub fn make_sweep_tube(path: &[Vec3], radius: f32, path_steps: u32, radial_segs: u32, closed: bool) -> Mesh {
    let mut m = Mesh::new();
    if path.len() < 2 {
        return m;
    }
    let steps = path_steps.max(8);
    let segs = radial_segs.max(6);

    let mut prev_normal = Vec3::Y;
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let (pos, tangent) = eval_catmull_rom(path, t, closed);
        let up = if tangent.dot(prev_normal).abs() > 0.95 {
            Vec3::X
        } else {
            prev_normal
        };
        let binormal = tangent.cross(up).normalize_or_zero();
        let normal = binormal.cross(tangent).normalize_or_zero();
        prev_normal = normal;

        for s in 0..=segs {
            let u = s as f32 / segs as f32;
            let ang = u * TAU;
            let radial = normal * ang.cos() + binormal * ang.sin();
            m.push_vertex(pos + radial * radius, radial, Vec2::new(u, t));
        }
    }

    let stride = segs + 1;
    for i in 0..steps {
        for s in 0..segs {
            let a = i * stride + s;
            let b = a + 1;
            let c = (i + 1) * stride + s + 1;
            let d = (i + 1) * stride + s;
            m.push_tri(a, b, c);
            m.push_tri(a, c, d);
        }
    }

    if !closed {
        // Start & end caps
        let (p_start, t_start) = eval_catmull_rom(path, 0.0, false);
        let c0 = m.push_vertex(p_start, -t_start, Vec2::splat(0.5));
        for s in 0..segs {
            m.push_tri(c0, s + 1, s);
        }
        let (p_end, t_end) = eval_catmull_rom(path, 1.0, false);
        let c1 = m.push_vertex(p_end, t_end, Vec2::splat(0.5));
        let last_ring = steps * stride;
        for s in 0..segs {
            m.push_tri(c1, last_ring + s, last_ring + s + 1);
        }
    }

    m
}

/// Lofts smoothly between multiple circular/elliptical cross-sections: `(y, rx, rz)`.
pub fn make_loft(sections: &[(f32, f32, f32)], segments: u32) -> Mesh {
    let segs = segments.max(8);
    let mut m = Mesh::new();
    if sections.len() < 2 {
        return m;
    }

    for (ri, &(y, rx, rz)) in sections.iter().enumerate() {
        let v = ri as f32 / (sections.len() - 1) as f32;
        for s in 0..=segs {
            let u = s as f32 / segs as f32;
            let ang = u * TAU;
            let pos = Vec3::new(rx * ang.cos(), y, rz * ang.sin());
            m.push_vertex(pos, Vec3::Y, Vec2::new(u, v));
        }
    }

    let stride = segs + 1;
    for r in 0..(sections.len() as u32 - 1) {
        for s in 0..segs {
            let a = r * stride + s;
            let b = a + 1;
            let c = (r + 1) * stride + s + 1;
            let d = (r + 1) * stride + s;
            m.push_tri(a, d, b);
            m.push_tri(b, d, c);
        }
    }

    // Bottom & top caps
    let (y0, rx0, rz0) = sections[0];
    let cb = m.push_vertex(Vec3::new(0.0, y0, 0.0), Vec3::NEG_Y, Vec2::splat(0.5));
    let sb = m.positions.len() as u32;
    for s in 0..=segs {
        let ang = (s as f32 / segs as f32) * TAU;
        m.push_vertex(Vec3::new(rx0 * ang.cos(), y0, rz0 * ang.sin()), Vec3::NEG_Y, Vec2::ZERO);
    }
    for s in 0..segs {
        m.push_tri(cb, sb + s, sb + s + 1);
    }

    let (y1, rx1, rz1) = *sections.last().unwrap();
    let ct = m.push_vertex(Vec3::new(0.0, y1, 0.0), Vec3::Y, Vec2::splat(0.5));
    let st = m.positions.len() as u32;
    for s in 0..=segs {
        let ang = (s as f32 / segs as f32) * TAU;
        m.push_vertex(Vec3::new(rx1 * ang.cos(), y1, rz1 * ang.sin()), Vec3::Y, Vec2::ZERO);
    }
    for s in 0..segs {
        m.push_tri(ct, st + s + 1, st + s);
    }

    m.recompute_normals();
    m
}

/// Built-in crisp 5x7 voxel-block 3D text generator (watertight blocks per glyph, zero font dependencies!).
pub fn make_text3d(text: &str, size: f32, depth: f32) -> Mesh {
    let mut out = Mesh::new();
    let cell = (size / 7.0).max(0.01);
    let chars: Vec<char> = text.chars().collect();
    let total_w = (chars.len() as f32 * 6.0 - 1.0).max(1.0) * cell;
    let start_x = -total_w * 0.5;

    for (ci, ch) in chars.iter().enumerate() {
        let bitmap = glyph_5x7(ch.to_ascii_uppercase());
        let ox = start_x + (ci as f32) * 6.0 * cell;
        for (row, &bits) in bitmap.iter().enumerate() {
            for col in 0..5 {
                if (bits >> (4 - col)) & 1 == 1 {
                    let mut b = make_box(cell * 1.02, cell * 1.02, depth);
                    let x = ox + (col as f32 + 0.5) * cell;
                    let y = (6 - row) as f32 * cell - 3.0 * cell;
                    b.transform_in_place(glam::Mat4::from_translation(Vec3::new(x, y, 0.0)));
                    out.append(&b);
                }
            }
        }
    }
    out
}

fn triangulate_ear_clipping(pts: &[Vec2]) -> Vec<[usize; 3]> {
    let mut rem: Vec<usize> = (0..pts.len()).collect();
    let mut out = Vec::new();
    let mut guard = pts.len() * pts.len() + 16;

    while rem.len() > 3 && guard > 0 {
        guard -= 1;
        let m = rem.len();
        let mut clipped = false;
        for i in 0..m {
            let prev = rem[(i + m - 1) % m];
            let curr = rem[i];
            let next = rem[(i + 1) % m];
            let a = pts[prev];
            let b = pts[curr];
            let c = pts[next];
            if cross2(b - a, c - a) <= 1e-7 {
                continue;
            }
            let mut has_inside = false;
            for &idx in &rem {
                if idx == prev || idx == curr || idx == next {
                    continue;
                }
                if point_in_tri_2d(pts[idx], a, b, c) {
                    has_inside = true;
                    break;
                }
            }
            if !has_inside {
                out.push([prev, curr, next]);
                rem.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            break;
        }
    }
    if rem.len() == 3 {
        out.push([rem[0], rem[1], rem[2]]);
    }
    out
}

fn cross2(a: Vec2, b: Vec2) -> f32 {
    a.x * b.y - a.y * b.x
}

fn point_in_tri_2d(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool {
    let c1 = cross2(b - a, p - a);
    let c2 = cross2(c - b, p - b);
    let c3 = cross2(a - c, p - c);
    c1 >= -1e-6 && c2 >= -1e-6 && c3 >= -1e-6
}

fn glyph_5x7(c: char) -> [u8; 7] {
    match c {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        ':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
        _ => [0b00000; 7],
    }
}
