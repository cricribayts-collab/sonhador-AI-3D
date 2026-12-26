use crate::math::{fbm3, Aabb};
use crate::mesh::{Material, ProceduralPattern};
use crate::scene::{EvaluatedCamera, EvaluatedLight, EvaluatedScene, LightKind, Scene};
use glam::{Mat3, Quat, Vec2, Vec3};
use rayon::prelude::*;
use std::f32::consts::{FRAC_1_PI, PI};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

// ============================================================================
// 1. Public Configuration & Image Buffer Types
// ============================================================================

#[derive(Debug, Clone)]
pub struct RenderConfig {
    pub width: u32,
    pub height: u32,
    pub ssaa: u32,
    pub shadows: bool,
    pub ssao: bool,
    pub wireframe: bool,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            width: 640,
            height: 480,
            ssaa: 1,
            shadows: true,
            ssao: true,
            wireframe: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ImageBuffer {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl ImageBuffer {
    pub fn new(width: u32, height: u32) -> Self {
        let len = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        Self {
            width,
            height,
            rgba: vec![0u8; len],
        }
    }

    pub fn save_png(&self, path: &Path) -> Result<(), String> {
        let expected = self.expected_len()?;
        if self.rgba.len() != expected {
            return Err(format!(
                "Invalid RGBA buffer length: got {}, expected {}",
                self.rgba.len(),
                expected
            ));
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed to create directory '{}': {e}", parent.display()))?;
            }
        }
        let file = File::create(path)
            .map_err(|e| format!("Failed to create PNG '{}': {e}", path.display()))?;
        let writer = BufWriter::new(file);
        self.write_png(writer)
    }

    pub fn encode_png_bytes(&self) -> Result<Vec<u8>, String> {
        let expected = self.expected_len()?;
        if self.rgba.len() != expected {
            return Err(format!(
                "Invalid RGBA buffer length: got {}, expected {}",
                self.rgba.len(),
                expected
            ));
        }
        let mut bytes = Vec::new();
        self.write_png(&mut bytes)?;
        Ok(bytes)
    }

    fn expected_len(&self) -> Result<usize, String> {
        (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| "Image dimensions overflow usize".to_string())
    }

    fn write_png<W: Write>(&self, w: W) -> Result<(), String> {
        let mut encoder = png::Encoder::new(w, self.width, self.height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|e| format!("Failed to write PNG header: {e}"))?;
        writer
            .write_image_data(&self.rgba)
            .map_err(|e| format!("Failed to write PNG data: {e}"))
    }

    #[inline]
    fn blend_pixel(&mut self, x: i32, y: i32, src: [u8; 4]) {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return;
        }
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        let sa = src[3] as f32 / 255.0;
        let inv = 1.0 - sa;
        self.rgba[idx] = (src[0] as f32 * sa + self.rgba[idx] as f32 * inv).clamp(0.0, 255.0) as u8;
        self.rgba[idx + 1] =
            (src[1] as f32 * sa + self.rgba[idx + 1] as f32 * inv).clamp(0.0, 255.0) as u8;
        self.rgba[idx + 2] =
            (src[2] as f32 * sa + self.rgba[idx + 2] as f32 * inv).clamp(0.0, 255.0) as u8;
        self.rgba[idx + 3] = 255;
    }

    fn blit_from(&mut self, src: &ImageBuffer, dst_x: u32, dst_y: u32) {
        let copy_w = src.width.min(self.width.saturating_sub(dst_x)) as usize;
        let copy_h = src.height.min(self.height.saturating_sub(dst_y)) as usize;
        for row in 0..copy_h {
            let s_off = row * src.width as usize * 4;
            let d_off = ((dst_y as usize + row) * self.width as usize + dst_x as usize) * 4;
            self.rgba[d_off..d_off + copy_w * 4]
                .copy_from_slice(&src.rgba[s_off..s_off + copy_w * 4]);
        }
    }

    fn fill_rect(&mut self, x0: i32, y0: i32, w: i32, h: i32, color: [u8; 4]) {
        let xs = x0.max(0);
        let ys = y0.max(0);
        let xe = (x0 + w).min(self.width as i32);
        let ye = (y0 + h).min(self.height as i32);
        for y in ys..ye {
            for x in xs..xe {
                self.blend_pixel(x, y, color);
            }
        }
    }

    fn fill_solid(&mut self, rgba: [u8; 4]) {
        for px in self.rgba.chunks_exact_mut(4) {
            px.copy_from_slice(&rgba);
        }
    }
}

// ============================================================================
// 2. Public Rendering API
// ============================================================================

pub fn render_frame(scene: &Scene, time: f32, cfg: &RenderConfig) -> ImageBuffer {
    let eval = scene.evaluate(time);
    render_evaluated(&eval, cfg)
}

pub fn render_evaluated(eval: &EvaluatedScene, cfg: &RenderConfig) -> ImageBuffer {
    let cam = ViewCamera::from_evaluated(&eval.camera, cfg.width, cfg.height);
    render_with_camera(eval, &cam, cfg, false)
}

pub fn render_quad(scene: &Scene, time: f32, cfg: &RenderConfig) -> ImageBuffer {
    let w = cfg.width.max(4);
    let h = cfg.height.max(4);
    let w0 = w / 2;
    let w1 = w - w0;
    let h0 = h / 2;
    let h1 = h - h0;

    let eval = scene.evaluate(time);
    let (center, half_span) = scene_framing_bounds(&eval.bounds);
    let dist = (half_span * 2.5).max(8.0);

    let views = [
        (
            "PERSP",
            0u32,
            0u32,
            w0,
            h0,
            ViewCamera::from_evaluated(&eval.camera, w0, h0),
            false,
        ),
        (
            "FRONT",
            w0,
            0u32,
            w1,
            h0,
            ViewCamera::ortho(
                center + Vec3::new(0.0, 0.0, dist),
                center,
                Vec3::Y,
                fit_ortho_half_height(half_span, w1, h0, 1.18),
                0.05,
                dist * 4.0 + 10.0,
                w1,
                h0,
            ),
            true,
        ),
        (
            "RIGHT",
            0u32,
            h0,
            w0,
            h1,
            ViewCamera::ortho(
                center + Vec3::new(dist, 0.0, 0.0),
                center,
                Vec3::Y,
                fit_ortho_half_height(half_span, w0, h1, 1.18),
                0.05,
                dist * 4.0 + 10.0,
                w0,
                h1,
            ),
            true,
        ),
        (
            "TOP",
            w0,
            h0,
            w1,
            h1,
            ViewCamera::ortho(
                center + Vec3::new(0.0, dist, 0.0),
                center,
                Vec3::NEG_Z,
                fit_ortho_half_height(half_span, w1, h1, 1.18),
                0.05,
                dist * 4.0 + 10.0,
                w1,
                h1,
            ),
            false,
        ),
    ];

    // Build shared shadow map once across all four views when enabled.
    let shadow_map = if cfg.shadows {
        build_shadow_map(eval.lights.as_slice(), &eval.instances, &eval.bounds, eval.show_floor)
    } else {
        None
    };

    let rendered: Vec<(&str, u32, u32, ImageBuffer)> = views
        .into_par_iter()
        .map(|(label, ox, oy, vw, vh, cam, show_ortho_horizon)| {
            let sub_cfg = RenderConfig {
                width: vw,
                height: vh,
                ssaa: cfg.ssaa.clamp(1, 2),
                shadows: cfg.shadows,
                ssao: cfg.ssao,
                wireframe: cfg.wireframe,
            };
            let img = render_with_camera_and_shadow(
                &eval,
                &cam,
                &sub_cfg,
                shadow_map.as_ref(),
                show_ortho_horizon,
            );
            (label, ox, oy, img)
        })
        .collect();

    let mut out = ImageBuffer::new(w, h);
    let scale = if w >= 900 { 2 } else { 1 };
    for (label, ox, oy, img) in rendered {
        out.blit_from(&img, ox, oy);
        draw_text_badge(
            &mut out,
            ox as i32 + 6,
            oy as i32 + 6,
            label,
            scale,
            [236, 244, 255, 255],
            [14, 18, 28, 185],
        );
    }

    // Subtle crisp 2px studio divider lines separating the 4 viewports.
    let div_col = [56, 68, 86, 255];
    out.fill_rect(w0 as i32 - 1, 0, 2, h as i32, div_col);
    out.fill_rect(0, h0 as i32 - 1, w as i32, 2, div_col);
    out.fill_rect(0, 0, w as i32, 1, [40, 48, 62, 255]);
    out.fill_rect(0, h as i32 - 1, w as i32, 1, [40, 48, 62, 255]);
    out.fill_rect(0, 0, 1, h as i32, [40, 48, 62, 255]);
    out.fill_rect(w as i32 - 1, 0, 1, h as i32, [40, 48, 62, 255]);

    out
}

pub fn render_storyboard(
    scene: &Scene,
    frames: usize,
    cols: usize,
    tile_w: u32,
    tile_h: u32,
) -> ImageBuffer {
    let frame_count = frames.max(1);
    let duration = scene.duration.max(0.0);
    let times: Vec<f32> = (0..frame_count)
        .map(|idx| {
            if frame_count == 1 {
                0.0
            } else {
                duration * (idx as f32 / (frame_count - 1) as f32)
            }
        })
        .collect();
    render_storyboard_times(scene, &times, cols, tile_w, tile_h)
}

pub fn render_storyboard_times(
    scene: &Scene,
    times: &[f32],
    cols: usize,
    tile_w: u32,
    tile_h: u32,
) -> ImageBuffer {
    let fallback = [0.0f32];
    let ts = if times.is_empty() { &fallback[..] } else { times };
    let frame_count = ts.len();
    let col_count = cols.max(1).min(frame_count);
    let row_count = frame_count.div_ceil(col_count);
    let tw = tile_w.max(16);
    let th = tile_h.max(16);
    let out_w = (col_count as u32).saturating_mul(tw);
    let out_h = (row_count as u32).saturating_mul(th);

    let tile_cfg = RenderConfig {
        width: tw,
        height: th,
        ssaa: 1,
        shadows: true,
        ssao: true,
        wireframe: false,
    };

    let tiles: Vec<(usize, f32, ImageBuffer)> = ts
        .par_iter()
        .enumerate()
        .map(|(idx, &t)| {
            let img = render_frame(scene, t, &tile_cfg);
            (idx, t, img)
        })
        .collect();

    let mut out = ImageBuffer::new(out_w, out_h);
    out.fill_solid([14, 17, 24, 255]);

    let text_scale = if tw >= 320 { 2 } else { 1 };
    let border_col = [50, 60, 76, 255];

    for (idx, t, img) in tiles {
        let col = idx % col_count;
        let row = idx / col_count;
        let ox = (col as u32) * tw;
        let oy = (row as u32) * th;

        out.blit_from(&img, ox, oy);

        // Clean inner 1px frame border for crisp contact-sheet separation.
        out.fill_rect(ox as i32, oy as i32, tw as i32, 1, border_col);
        out.fill_rect(
            ox as i32,
            (oy + th) as i32 - 1,
            tw as i32,
            1,
            border_col,
        );
        out.fill_rect(ox as i32, oy as i32, 1, th as i32, border_col);
        out.fill_rect(
            (ox + tw) as i32 - 1,
            oy as i32,
            1,
            th as i32,
            border_col,
        );

        let badge = format!("t={:.2}s #{}", t, idx + 1);
        draw_text_badge(
            &mut out,
            ox as i32 + 5,
            oy as i32 + 5,
            &badge,
            text_scale,
            [242, 246, 255, 255],
            [10, 14, 22, 195],
        );
    }

    out
}

pub fn render_video_ffmpeg(
    scene: &Scene,
    out_path: &Path,
    cfg: &RenderConfig,
    fps_override: Option<u32>,
) -> Result<usize, String> {
    let fps = fps_override.unwrap_or(scene.fps).max(1);
    let duration = scene.duration.max(0.0);
    let frame_count = ((duration * fps as f32).round() as usize).max(1);

    let ext = out_path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    // libx264/libvpx with yuv420p require even frame dimensions.
    let (w, h) = match ext.as_str() {
        "mp4" | "webm" | "mov" | "mkv" => {
            (((cfg.width.max(2)) + 1) & !1, ((cfg.height.max(2)) + 1) & !1)
        }
        "gif" => (cfg.width.max(2), cfg.height.max(2)),
        other => {
            return Err(format!(
                "Unsupported video format '.{other}'. Expected .mp4, .webm, .mov, .mkv, or .gif"
            ));
        }
    };

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create output directory '{}': {e}", parent.display()))?;
        }
    }

    struct TempFileGuard(Option<PathBuf>);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            if let Some(p) = self.0.take() {
                let _ = std::fs::remove_file(p);
            }
        }
    }

    let needs_audio_mux = !scene.audio_tracks.is_empty() && ext != "gif";
    let video_target: PathBuf = if needs_audio_mux {
        let stem = out_path
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("render");
        let temp_name = format!("{stem}_video_only.{ext}");
        match out_path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join(temp_name),
            _ => PathBuf::from(temp_name),
        }
    } else {
        out_path.to_path_buf()
    };
    let _temp_guard = TempFileGuard(if needs_audio_mux {
        Some(video_target.clone())
    } else {
        None
    });

    let frame_cfg = RenderConfig {
        width: w,
        height: h,
        ssaa: cfg.ssaa.clamp(1, 2),
        shadows: cfg.shadows,
        ssao: cfg.ssao,
        wireframe: cfg.wireframe,
    };

    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        &format!("{w}x{h}"),
        "-r",
        &fps.to_string(),
        "-i",
        "pipe:0",
    ]);

    match ext.as_str() {
        "mp4" | "mov" => {
            cmd.args([
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-crf",
                "18",
                "-preset",
                "medium",
            ]);
        }
        "mkv" => {
            cmd.args([
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                "-preset",
                "medium",
            ]);
        }
        "webm" => {
            cmd.args([
                "-c:v",
                "libvpx-vp9",
                "-pix_fmt",
                "yuv420p",
                "-b:v",
                "0",
                "-crf",
                "28",
            ]);
        }
        "gif" => {
            cmd.args([
                "-filter_complex",
                "[0:v] split [a][b];[a] palettegen=stats_mode=diff [p];[b][p] paletteuse=dither=bayer:bayer_scale=5",
                "-loop",
                "0",
            ]);
        }
        _ => unreachable!(),
    }

    cmd.arg(&video_target)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn ffmpeg (is ffmpeg installed and on PATH?): {e}"))?;

    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| "Failed to open ffmpeg stdin pipe".to_string())?;

    let batch_size = (rayon::current_num_threads().max(2).min(12) * 2).max(4);
    let mut start = 0usize;
    let mut write_err: Option<String> = None;

    while start < frame_count {
        let end = (start + batch_size).min(frame_count);
        let batch: Vec<ImageBuffer> = (start..end)
            .into_par_iter()
            .map(|i| {
                let t = if frame_count == 1 {
                    0.0
                } else {
                    (i as f32 / fps as f32).min(duration)
                };
                render_frame(scene, t, &frame_cfg)
            })
            .collect();

        for img in &batch {
            if let Err(e) = stdin.write_all(&img.rgba) {
                write_err = Some(format!("Failed writing raw frame to ffmpeg stdin: {e}"));
                break;
            }
        }
        if write_err.is_some() {
            break;
        }
        start = end;
    }

    drop(stdin);

    let output = child
        .wait_with_output()
        .map_err(|e| format!("Failed waiting for ffmpeg process: {e}"))?;

    if let Some(err) = write_err {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("{err}\nffmpeg stderr: {stderr}"));
    }

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "ffmpeg exited with status {}: {stderr}",
            output.status
        ));
    }

    if needs_audio_mux {
        crate::audio::mux_scene_audio(scene, &video_target, out_path)?;
    }

    Ok(frame_count)
}

// ============================================================================
// 3. Camera Rig & Ray/Projection Math
// ============================================================================

#[derive(Debug, Clone, Copy)]
enum Projection {
    Perspective {
        tan_half_x: f32,
        tan_half_y: f32,
        near: f32,
        far: f32,
    },
    Ortho {
        half_width: f32,
        half_height: f32,
        near: f32,
        far: f32,
    },
}

#[derive(Debug, Clone, Copy)]
struct ViewCamera {
    eye: Vec3,
    right: Vec3,
    up: Vec3,
    forward: Vec3,
    proj: Projection,
}

#[derive(Debug, Clone, Copy)]
struct FrustumPlane {
    normal: Vec3,
    d: f32,
}

impl ViewCamera {
    fn build_basis(eye: Vec3, target: Vec3, up_hint: Vec3) -> (Vec3, Vec3, Vec3) {
        Self::build_basis_with_roll(eye, target, up_hint, 0.0)
    }

    fn build_basis_with_roll(
        eye: Vec3,
        target: Vec3,
        up_hint: Vec3,
        roll_deg: f32,
    ) -> (Vec3, Vec3, Vec3) {
        let fwd_raw = target - eye;
        let forward = if fwd_raw.length_squared() > 1e-8 {
            fwd_raw.normalize()
        } else {
            Vec3::NEG_Z
        };
        let hint_raw = if up_hint.length_squared() > 1e-8 {
            up_hint.normalize()
        } else {
            Vec3::Y
        };
        let mut up_safe = if forward.dot(hint_raw).abs() > 0.998 {
            if forward.y.abs() < 0.9 {
                Vec3::Y
            } else {
                Vec3::NEG_Z
            }
        } else {
            hint_raw
        };
        if roll_deg.abs() > 1e-5 {
            let rotated = Quat::from_axis_angle(forward, roll_deg.to_radians()) * up_safe;
            if rotated.length_squared() > 1e-8 {
                up_safe = rotated.normalize();
            }
        }
        let right = forward.cross(up_safe).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        (right, up, forward)
    }

    fn frustum_planes(&self) -> [FrustumPlane; 6] {
        let near = self.near();
        let far = self.far();
        let make = |normal: Vec3, point: Vec3| -> FrustumPlane {
            let n = normal.normalize_or_zero();
            FrustumPlane {
                normal: n,
                d: -n.dot(point),
            }
        };
        let near_p = make(self.forward, self.eye + self.forward * near);
        let far_p = make(-self.forward, self.eye + self.forward * far);
        match self.proj {
            Projection::Perspective {
                tan_half_x,
                tan_half_y,
                ..
            } => [
                near_p,
                far_p,
                make(self.right + self.forward * tan_half_x, self.eye),
                make(-self.right + self.forward * tan_half_x, self.eye),
                make(self.up + self.forward * tan_half_y, self.eye),
                make(-self.up + self.forward * tan_half_y, self.eye),
            ],
            Projection::Ortho {
                half_width,
                half_height,
                ..
            } => [
                near_p,
                far_p,
                make(self.right, self.eye - self.right * half_width),
                make(-self.right, self.eye + self.right * half_width),
                make(self.up, self.eye - self.up * half_height),
                make(-self.up, self.eye + self.up * half_height),
            ],
        }
    }

    fn from_evaluated(cam: &EvaluatedCamera, width: u32, height: u32) -> Self {
        let aspect = (width.max(1) as f32) / (height.max(1) as f32);
        let fov_rad = cam.fov_deg.clamp(5.0, 150.0).to_radians();
        let tan_half_y = (fov_rad * 0.5).tan();
        let tan_half_x = tan_half_y * aspect;
        let (right, up, forward) =
            Self::build_basis_with_roll(cam.position, cam.target, cam.up, cam.roll_deg);
        Self {
            eye: cam.position,
            right,
            up,
            forward,
            proj: Projection::Perspective {
                tan_half_x,
                tan_half_y,
                near: 0.08,
                far: 2000.0,
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ortho(
        eye: Vec3,
        target: Vec3,
        up_hint: Vec3,
        half_height: f32,
        near: f32,
        far: f32,
        width: u32,
        height: u32,
    ) -> Self {
        let aspect = (width.max(1) as f32) / (height.max(1) as f32);
        let hh = half_height.max(0.25);
        let hw = hh * aspect;
        let (right, up, forward) = Self::build_basis(eye, target, up_hint);
        Self {
            eye,
            right,
            up,
            forward,
            proj: Projection::Ortho {
                half_width: hw,
                half_height: hh,
                near,
                far,
            },
        }
    }

    #[inline]
    fn near(&self) -> f32 {
        match self.proj {
            Projection::Perspective { near, .. } | Projection::Ortho { near, .. } => near,
        }
    }

    #[inline]
    fn far(&self) -> f32 {
        match self.proj {
            Projection::Perspective { far, .. } | Projection::Ortho { far, .. } => far,
        }
    }

    #[inline]
    fn is_perspective(&self) -> bool {
        matches!(self.proj, Projection::Perspective { .. })
    }

    #[inline]
    fn world_to_view(&self, p: Vec3) -> Vec3 {
        let q = p - self.eye;
        Vec3::new(q.dot(self.right), q.dot(self.up), q.dot(self.forward))
    }

    #[inline]
    fn project_view_to_screen(&self, vp: Vec3, rw: f32, rh: f32) -> (Vec2, f32) {
        let (ndc_x, ndc_y, inv_w) = match self.proj {
            Projection::Perspective {
                tan_half_x,
                tan_half_y,
                ..
            } => {
                let iw = 1.0 / vp.z.max(1e-5);
                (
                    vp.x * iw / tan_half_x.max(1e-5),
                    vp.y * iw / tan_half_y.max(1e-5),
                    iw,
                )
            }
            Projection::Ortho {
                half_width,
                half_height,
                ..
            } => (
                vp.x / half_width.max(1e-5),
                vp.y / half_height.max(1e-5),
                1.0,
            ),
        };
        let sx = (ndc_x * 0.5 + 0.5) * rw;
        let sy = (0.5 - ndc_y * 0.5) * rh;
        (Vec2::new(sx, sy), inv_w)
    }

    #[inline]
    fn pixel_ray(&self, px: f32, py: f32, rw: f32, rh: f32) -> (Vec3, Vec3) {
        let ndc_x = (px / rw) * 2.0 - 1.0;
        let ndc_y = 1.0 - (py / rh) * 2.0;
        match self.proj {
            Projection::Perspective {
                tan_half_x,
                tan_half_y,
                ..
            } => {
                let dir = (self.forward
                    + self.right * (ndc_x * tan_half_x)
                    + self.up * (ndc_y * tan_half_y))
                    .normalize();
                (self.eye, dir)
            }
            Projection::Ortho {
                half_width,
                half_height,
                ..
            } => {
                let origin = self.eye
                    + self.right * (ndc_x * half_width)
                    + self.up * (ndc_y * half_height);
                (origin, self.forward)
            }
        }
    }

    fn ortho_floor_y_pixel(&self, rh: f32) -> Option<i32> {
        match self.proj {
            Projection::Ortho { half_height, .. } if self.forward.y.abs() < 1e-4 && self.up.y > 0.9 => {
                let vy = (Vec3::ZERO - self.eye).dot(self.up);
                let ndc_y = vy / half_height.max(1e-5);
                let sy = (0.5 - ndc_y * 0.5) * rh;
                if sy >= 0.0 && sy < rh {
                    Some(sy.round() as i32)
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

fn scene_framing_bounds(bounds: &Aabb) -> (Vec3, f32) {
    if !bounds.is_valid() {
        return (Vec3::new(0.0, 0.75, 0.0), 2.5);
    }
    let center = bounds.center();
    let half = (bounds.size().max_element() * 0.5).max(0.75);
    (center, half)
}

fn fit_ortho_half_height(half_span: f32, width: u32, height: u32, padding: f32) -> f32 {
    let aspect = (width.max(1) as f32) / (height.max(1) as f32);
    let min_hh = half_span * padding;
    if aspect < 1.0 {
        min_hh / aspect.max(0.2)
    } else {
        min_hh
    }
}

// ============================================================================
// 4. Shadow Mapping (512x512 Orthographic + 3x3 PCF)
// ============================================================================

const SHADOW_SIZE: usize = 512;

struct ShadowMap {
    size: usize,
    depth: Vec<f32>,
    origin: Vec3,
    right: Vec3,
    up: Vec3,
    forward: Vec3,
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
    texel_world: f32,
    light_index: usize,
}

impl ShadowMap {
    #[inline]
    fn sample_pcf(&self, world_pos: Vec3, world_norm: Vec3, n_dot_l: f32) -> f32 {
        let p_biased = world_pos + world_norm * (self.texel_world * 1.15).max(0.004);
        let q = p_biased - self.origin;
        let lx = q.dot(self.right);
        let ly = q.dot(self.up);
        let lz = q.dot(self.forward);

        let u = (lx - self.min_x) / (self.max_x - self.min_x).max(1e-5);
        let v = (ly - self.min_y) / (self.max_y - self.min_y).max(1e-5);
        if u <= 0.0 || u >= 1.0 || v <= 0.0 || v >= 1.0 {
            return 1.0;
        }

        let fx = u * self.size as f32 - 0.5;
        let fy = (1.0 - v) * self.size as f32 - 0.5;
        let cx = fx.round() as i32;
        let cy = fy.round() as i32;
        let bias =
            (self.texel_world * 1.35 + (1.0 - n_dot_l.clamp(0.0, 1.0)) * self.texel_world * 2.2)
                .max(0.004);
        let max_i = self.size as i32 - 1;

        let mut lit = 0.0f32;
        for dy in -1..=1 {
            let sy = (cy + dy).clamp(0, max_i) as usize;
            let row = sy * self.size;
            for dx in -1..=1 {
                let sx = (cx + dx).clamp(0, max_i) as usize;
                let map_d = self.depth[row + sx];
                if lz - bias <= map_d {
                    lit += 1.0;
                }
            }
        }
        lit * (1.0 / 9.0)
    }
}

fn build_shadow_map(
    lights: &[EvaluatedLight],
    instances: &[crate::scene::EvaluatedInstance],
    bounds: &Aabb,
    show_floor: bool,
) -> Option<ShadowMap> {
    let (light_index, light) = lights
        .iter()
        .enumerate()
        .find(|(_, l)| l.cast_shadow && l.kind == LightKind::Directional && l.intensity > 1e-4)?;

    if !bounds.is_valid() {
        return None;
    }

    let forward = light.direction.normalize_or_zero();
    if forward.length_squared() < 1e-6 {
        return None;
    }

    let up_hint = if forward.y.abs() > 0.94 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let right = forward.cross(up_hint).normalize_or_zero();
    let up = right.cross(forward).normalize_or_zero();

    let center = bounds.center();
    let diag = bounds.size().length().max(2.0);
    let origin = center - forward * (diag * 1.6 + 8.0);

    let corners = [
        Vec3::new(bounds.min.x, bounds.min.y, bounds.min.z),
        Vec3::new(bounds.max.x, bounds.min.y, bounds.min.z),
        Vec3::new(bounds.min.x, bounds.max.y, bounds.min.z),
        Vec3::new(bounds.max.x, bounds.max.y, bounds.min.z),
        Vec3::new(bounds.min.x, bounds.min.y, bounds.max.z),
        Vec3::new(bounds.max.x, bounds.min.y, bounds.max.z),
        Vec3::new(bounds.min.x, bounds.max.y, bounds.max.z),
        Vec3::new(bounds.max.x, bounds.max.y, bounds.max.z),
    ];

    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    let mut expand_pt = |p: Vec3| {
        let q = p - origin;
        let lx = q.dot(right);
        let ly = q.dot(up);
        min_x = min_x.min(lx);
        max_x = max_x.max(lx);
        min_y = min_y.min(ly);
        max_y = max_y.max(ly);
    };

    for c in corners {
        expand_pt(c);
        // Include ground-projected shadow footprint so cast shadows don't clip off-frustum.
        if show_floor && c.y > 0.0 && forward.y < -0.15 {
            let t_floor = (-c.y / forward.y).min(diag * 2.5);
            expand_pt(c + forward * t_floor);
        }
    }

    let pad = ((max_x - min_x).max(max_y - min_y) * 0.12).max(0.75);
    min_x -= pad;
    max_x += pad;
    min_y -= pad;
    max_y += pad;

    // Make shadow map square to keep texel size isotropic.
    let w = max_x - min_x;
    let h = max_y - min_y;
    let span = w.max(h).max(2.0);
    let cx = (min_x + max_x) * 0.5;
    let cy = (min_y + max_y) * 0.5;
    min_x = cx - span * 0.5;
    max_x = cx + span * 0.5;
    min_y = cy - span * 0.5;
    max_y = cy + span * 0.5;

    let inv_span = 1.0 / span;
    let fsize = SHADOW_SIZE as f32;
    let max_i = SHADOW_SIZE as i32 - 1;
    let mut depth = vec![f32::INFINITY; SHADOW_SIZE * SHADOW_SIZE];

    for inst in instances {
        if inst.material.opacity <= 0.25 {
            continue;
        }
        let mesh = &inst.mesh;
        let vcount = mesh.positions.len();
        let m = inst.world_matrix;
        for &[a, b, c] in &mesh.indices {
            let (ia, ib, ic) = (a as usize, b as usize, c as usize);
            if ia >= vcount || ib >= vcount || ic >= vcount {
                continue;
            }
            let p0 = m.transform_point3(mesh.positions[ia]);
            let p1 = m.transform_point3(mesh.positions[ib]);
            let p2 = m.transform_point3(mesh.positions[ic]);

            let q0 = p0 - origin;
            let q1 = p1 - origin;
            let q2 = p2 - origin;

            let s0 = Vec2::new(
                ((q0.dot(right) - min_x) * inv_span) * fsize,
                (1.0 - (q0.dot(up) - min_y) * inv_span) * fsize,
            );
            let mut s1 = Vec2::new(
                ((q1.dot(right) - min_x) * inv_span) * fsize,
                (1.0 - (q1.dot(up) - min_y) * inv_span) * fsize,
            );
            let mut s2 = Vec2::new(
                ((q2.dot(right) - min_x) * inv_span) * fsize,
                (1.0 - (q2.dot(up) - min_y) * inv_span) * fsize,
            );

            let z0 = q0.dot(forward);
            let mut z1 = q1.dot(forward);
            let mut z2 = q2.dot(forward);

            // Double-sided shadow rasterization so thin shells cast shadows too.
            let mut area = edge_fn(s0, s1, s2);
            if area.abs() < 1e-6 {
                continue;
            }
            if area < 0.0 {
                std::mem::swap(&mut s1, &mut s2);
                std::mem::swap(&mut z1, &mut z2);
                area = -area;
            }
            let inv_area = 1.0 / area;

            let x0 = s0.x.min(s1.x).min(s2.x).floor().max(0.0) as i32;
            let x1 = s0.x.max(s1.x).max(s2.x).ceil().min(max_i as f32) as i32;
            let y0 = s0.y.min(s1.y).min(s2.y).floor().max(0.0) as i32;
            let y1 = s0.y.max(s1.y).max(s2.y).ceil().min(max_i as f32) as i32;

            for py in y0..=y1 {
                let row = py as usize * SHADOW_SIZE;
                let fy = py as f32 + 0.5;
                for px in x0..=x1 {
                    let p = Vec2::new(px as f32 + 0.5, fy);
                    let e0 = edge_fn(s1, s2, p);
                    if e0 < 0.0 {
                        continue;
                    }
                    let e1 = edge_fn(s2, s0, p);
                    if e1 < 0.0 {
                        continue;
                    }
                    let e2 = edge_fn(s0, s1, p);
                    if e2 < 0.0 {
                        continue;
                    }
                    let w0 = e0 * inv_area;
                    let w1 = e1 * inv_area;
                    let w2 = e2 * inv_area;
                    let d = w0 * z0 + w1 * z1 + w2 * z2;
                    let idx = row + px as usize;
                    if d < depth[idx] {
                        depth[idx] = d;
                    }
                }
            }
        }
    }

    Some(ShadowMap {
        size: SHADOW_SIZE,
        depth,
        origin,
        right,
        up,
        forward,
        min_x,
        max_x,
        min_y,
        max_y,
        texel_world: span / fsize,
        light_index,
    })
}

// ============================================================================
// 5. Internal Rendering Pipeline (G-Buffer, Floor, SSAO, Cook-Torrance, ACES)
// ============================================================================

const FLAG_SKY: u8 = 0;
const FLAG_MESH: u8 = 1;
const FLAG_FLOOR: u8 = 2;

#[derive(Clone, Copy)]
struct GBufferPixel {
    depth: f32,
    world_pos: Vec3,
    world_norm: Vec3,
    albedo: Vec3,
    emissive: Vec3,
    metallic: f32,
    roughness: f32,
    flags: u8,
    /// Wireframe edge blend factor (0..255) for meshes, or floor fade factor (0..255) for floor.
    aux: u8,
    /// MagicaVoxel micro-bevel seam rim glint weight (0..255).
    seam_glint: u8,
}

impl Default for GBufferPixel {
    fn default() -> Self {
        Self {
            depth: f32::INFINITY,
            world_pos: Vec3::ZERO,
            world_norm: Vec3::Y,
            albedo: Vec3::ZERO,
            emissive: Vec3::ZERO,
            metallic: 0.0,
            roughness: 0.5,
            flags: FLAG_SKY,
            aux: 0,
            seam_glint: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct ClipVert {
    view_pos: Vec3,
    world_pos: Vec3,
    world_norm: Vec3,
    uv: Vec2,
    color: Vec3,
}

struct ScreenTri<'a> {
    s0: Vec2,
    s1: Vec2,
    s2: Vec2,
    inv_area: f32,
    inv_w0: f32,
    inv_w1: f32,
    inv_w2: f32,
    z0: f32,
    z1: f32,
    z2: f32,
    p0_w: Vec3,
    p1_w: Vec3,
    p2_w: Vec3,
    n0_w: Vec3,
    n1_w: Vec3,
    n2_w: Vec3,
    uv0_w: Vec2,
    uv1_w: Vec2,
    uv2_w: Vec2,
    c0_w: Vec3,
    c1_w: Vec3,
    c2_w: Vec3,
    duvw_dx: Vec2,
    duvw_dy: Vec2,
    dinvw_dx: f32,
    dinvw_dy: f32,
    inv_len01: f32,
    inv_len12: f32,
    inv_len20: f32,
    y_min: i32,
    y_max: i32,
    x_min: i32,
    x_max: i32,
    avg_depth: f32,
    material: &'a Material,
}

#[inline]
fn edge_fn(a: Vec2, b: Vec2, p: Vec2) -> f32 {
    (p.x - a.x) * (b.y - a.y) - (p.y - a.y) * (b.x - a.x)
}

#[inline]
fn aabb_outside_frustum(bbox: &Aabb, planes: &[FrustumPlane; 6], margin: f32) -> bool {
    if !bbox.is_valid() {
        return false;
    }
    let corners = [
        Vec3::new(bbox.min.x, bbox.min.y, bbox.min.z),
        Vec3::new(bbox.max.x, bbox.min.y, bbox.min.z),
        Vec3::new(bbox.min.x, bbox.max.y, bbox.min.z),
        Vec3::new(bbox.max.x, bbox.max.y, bbox.min.z),
        Vec3::new(bbox.min.x, bbox.min.y, bbox.max.z),
        Vec3::new(bbox.max.x, bbox.min.y, bbox.max.z),
        Vec3::new(bbox.min.x, bbox.max.y, bbox.max.z),
        Vec3::new(bbox.max.x, bbox.max.y, bbox.max.z),
    ];
    for plane in planes {
        let mut all_out = true;
        for c in corners {
            if plane.normal.dot(c) + plane.d >= -margin {
                all_out = false;
                break;
            }
        }
        if all_out {
            return true;
        }
    }
    false
}

/// Sutherland-Hodgman clip of a triangle against the camera near plane `view_pos.z >= near`.
#[inline]
fn clip_near_plane(tri: [ClipVert; 3], near: f32) -> ([ClipVert; 4], usize) {
    let mut out = [tri[0]; 4];
    let mut count = 0usize;

    for i in 0..3 {
        let cur = tri[i];
        let prev = tri[(i + 2) % 3];
        let cur_in = cur.view_pos.z >= near;
        let prev_in = prev.view_pos.z >= near;

        if cur_in != prev_in {
            let denom = cur.view_pos.z - prev.view_pos.z;
            let t = if denom.abs() > 1e-7 {
                ((near - prev.view_pos.z) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            out[count] = ClipVert {
                view_pos: prev.view_pos.lerp(cur.view_pos, t),
                world_pos: prev.world_pos.lerp(cur.world_pos, t),
                world_norm: prev.world_norm.lerp(cur.world_norm, t).normalize_or_zero(),
                uv: prev.uv.lerp(cur.uv, t),
                color: prev.color.lerp(cur.color, t),
            };
            count += 1;
        }
        if cur_in {
            out[count] = cur;
            count += 1;
        }
    }

    (out, count)
}

fn collect_screen_tris<'a>(
    eval: &'a EvaluatedScene,
    cam: &ViewCamera,
    rw: u32,
    rh: u32,
) -> (Vec<ScreenTri<'a>>, Vec<ScreenTri<'a>>) {
    let fw = rw as f32;
    let fh = rh as f32;
    let near = cam.near();
    let far = cam.far();
    let frustum = cam.frustum_planes();

    let mut opaque = Vec::new();
    let mut transparent = Vec::new();

    for inst in &eval.instances {
        let opacity = inst.material.opacity.clamp(0.0, 1.0);
        if opacity <= 0.002 {
            continue;
        }
        if aabb_outside_frustum(&inst.world_bbox, &frustum, 0.15) {
            continue;
        }
        let is_transparent = opacity < 0.998;
        let mesh = &inst.mesh;
        let vcount = mesh.positions.len();
        if vcount == 0 || mesh.indices.is_empty() {
            continue;
        }
        let has_colors = !mesh.colors.is_empty();

        let m = inst.world_matrix;
        let det = m.determinant();
        let flip_winding = det < 0.0;
        let m3 = Mat3::from_mat4(m);
        let normal_mat = if m3.determinant().abs() > 1e-8 {
            m3.inverse().transpose()
        } else {
            m3
        };

        let dst = if is_transparent {
            &mut transparent
        } else {
            &mut opaque
        };

        for &[a, b, c] in &mesh.indices {
            let ia = a as usize;
            let (ib, ic) = if flip_winding {
                (c as usize, b as usize)
            } else {
                (b as usize, c as usize)
            };
            if ia >= vcount || ib >= vcount || ic >= vcount {
                continue;
            }

            let pa = m.transform_point3(mesh.positions[ia]);
            let pb = m.transform_point3(mesh.positions[ib]);
            let pc = m.transform_point3(mesh.positions[ic]);

            let va = cam.world_to_view(pa);
            let vb = cam.world_to_view(pb);
            let vc = cam.world_to_view(pc);

            // Quick reject outside [near, far].
            if (va.z < near && vb.z < near && vc.z < near)
                || (va.z > far && vb.z > far && vc.z > far)
            {
                continue;
            }

            let raw_na = mesh.normals.get(ia).copied().unwrap_or(Vec3::Y);
            let raw_nb = mesh.normals.get(ib).copied().unwrap_or(Vec3::Y);
            let raw_nc = mesh.normals.get(ic).copied().unwrap_or(Vec3::Y);
            let na = (normal_mat * raw_na).normalize_or_zero();
            let nb = (normal_mat * raw_nb).normalize_or_zero();
            let nc = (normal_mat * raw_nc).normalize_or_zero();

            let uva = mesh.uvs.get(ia).copied().unwrap_or(Vec2::ZERO);
            let uvb = mesh.uvs.get(ib).copied().unwrap_or(Vec2::ZERO);
            let uvc = mesh.uvs.get(ic).copied().unwrap_or(Vec2::ZERO);

            let ca = if has_colors {
                mesh.colors.get(ia).map(|&col| Vec3::from(col)).unwrap_or(Vec3::ONE)
            } else {
                Vec3::ONE
            };
            let cb = if has_colors {
                mesh.colors.get(ib).map(|&col| Vec3::from(col)).unwrap_or(Vec3::ONE)
            } else {
                Vec3::ONE
            };
            let cc = if has_colors {
                mesh.colors.get(ic).map(|&col| Vec3::from(col)).unwrap_or(Vec3::ONE)
            } else {
                Vec3::ONE
            };

            let (clipped, count) = clip_near_plane(
                [
                    ClipVert {
                        view_pos: va,
                        world_pos: pa,
                        world_norm: na,
                        uv: uva,
                        color: ca,
                    },
                    ClipVert {
                        view_pos: vb,
                        world_pos: pb,
                        world_norm: nb,
                        uv: uvb,
                        color: cb,
                    },
                    ClipVert {
                        view_pos: vc,
                        world_pos: pc,
                        world_norm: nc,
                        uv: uvc,
                        color: cc,
                    },
                ],
                near,
            );

            if count < 3 {
                continue;
            }

            let fan_tris = if count == 4 {
                [(0, 1, 2), (0, 2, 3)]
            } else {
                [(0, 1, 2), (0, 0, 0)]
            };
            let tri_n = if count == 4 { 2 } else { 1 };

            for &(i0, i1, i2) in &fan_tris[..tri_n] {
                let c0 = clipped[i0];
                let c1 = clipped[i1];
                let c2 = clipped[i2];

                let (s0, iw0) = cam.project_view_to_screen(c0.view_pos, fw, fh);
                let (s1, iw1) = cam.project_view_to_screen(c1.view_pos, fw, fh);
                let (s2, iw2) = cam.project_view_to_screen(c2.view_pos, fw, fh);

                // Back-face culling (CCW outward faces produce positive screen area).
                let area = edge_fn(s0, s1, s2);
                if area <= 1e-6 {
                    continue;
                }

                let x_min_f = s0.x.min(s1.x).min(s2.x);
                let x_max_f = s0.x.max(s1.x).max(s2.x);
                let y_min_f = s0.y.min(s1.y).min(s2.y);
                let y_max_f = s0.y.max(s1.y).max(s2.y);

                if x_max_f < 0.0 || x_min_f >= fw || y_max_f < 0.0 || y_min_f >= fh {
                    continue;
                }

                let x_min = x_min_f.floor().max(0.0) as i32;
                let x_max = x_max_f.ceil().min(fw - 1.0) as i32;
                let y_min = y_min_f.floor().max(0.0) as i32;
                let y_max = y_max_f.ceil().min(fh - 1.0) as i32;
                if x_min > x_max || y_min > y_max {
                    continue;
                }

                let inv_area = 1.0 / area;
                let uv0_w = c0.uv * iw0;
                let uv1_w = c1.uv * iw1;
                let uv2_w = c2.uv * iw2;

                let dw0_dx = (s2.y - s1.y) * inv_area;
                let dw1_dx = (s0.y - s2.y) * inv_area;
                let dw2_dx = (s1.y - s0.y) * inv_area;
                let dw0_dy = (s1.x - s2.x) * inv_area;
                let dw1_dy = (s2.x - s0.x) * inv_area;
                let dw2_dy = (s0.x - s1.x) * inv_area;

                let duvw_dx = uv0_w * dw0_dx + uv1_w * dw1_dx + uv2_w * dw2_dx;
                let duvw_dy = uv0_w * dw0_dy + uv1_w * dw1_dy + uv2_w * dw2_dy;
                let dinvw_dx = iw0 * dw0_dx + iw1 * dw1_dx + iw2 * dw2_dx;
                let dinvw_dy = iw0 * dw0_dy + iw1 * dw1_dy + iw2 * dw2_dy;

                let len01 = (s1 - s0).length().max(1e-4);
                let len12 = (s2 - s1).length().max(1e-4);
                let len20 = (s0 - s2).length().max(1e-4);

                dst.push(ScreenTri {
                    s0,
                    s1,
                    s2,
                    inv_area,
                    inv_w0: iw0,
                    inv_w1: iw1,
                    inv_w2: iw2,
                    z0: c0.view_pos.z,
                    z1: c1.view_pos.z,
                    z2: c2.view_pos.z,
                    p0_w: c0.world_pos * iw0,
                    p1_w: c1.world_pos * iw1,
                    p2_w: c2.world_pos * iw2,
                    n0_w: c0.world_norm * iw0,
                    n1_w: c1.world_norm * iw1,
                    n2_w: c2.world_norm * iw2,
                    uv0_w,
                    uv1_w,
                    uv2_w,
                    c0_w: c0.color * iw0,
                    c1_w: c1.color * iw1,
                    c2_w: c2.color * iw2,
                    duvw_dx,
                    duvw_dy,
                    dinvw_dx,
                    dinvw_dy,
                    inv_len01: 1.0 / len01,
                    inv_len12: 1.0 / len12,
                    inv_len20: 1.0 / len20,
                    y_min,
                    y_max,
                    x_min,
                    x_max,
                    avg_depth: (c0.view_pos.z + c1.view_pos.z + c2.view_pos.z) * (1.0 / 3.0),
                    material: &inst.material,
                });
            }
        }
    }

    transparent.sort_by(|a, b| b.avg_depth.total_cmp(&a.avg_depth));
    (opaque, transparent)
}

fn render_with_camera(
    eval: &EvaluatedScene,
    cam: &ViewCamera,
    cfg: &RenderConfig,
    show_ortho_horizon: bool,
) -> ImageBuffer {
    let shadow_map = if cfg.shadows {
        build_shadow_map(
            eval.lights.as_slice(),
            &eval.instances,
            &eval.bounds,
            eval.show_floor,
        )
    } else {
        None
    };
    render_with_camera_and_shadow(eval, cam, cfg, shadow_map.as_ref(), show_ortho_horizon)
}

fn render_with_camera_and_shadow(
    eval: &EvaluatedScene,
    cam: &ViewCamera,
    cfg: &RenderConfig,
    shadow_map: Option<&ShadowMap>,
    show_ortho_horizon: bool,
) -> ImageBuffer {
    let out_w = cfg.width.max(1);
    let out_h = cfg.height.max(1);
    let ssaa = cfg.ssaa.clamp(1, 2);
    let rw = out_w * ssaa;
    let rh = out_h * ssaa;
    let fw = rw as f32;
    let fh = rh as f32;

    let (opaque_tris, transparent_tris) = collect_screen_tris(eval, cam, rw, rh);

    let wire_width = 1.15 * ssaa as f32;
    let draw_wire = cfg.wireframe;
    let band_rows = 16usize;

    // 1. Parallel lock-free G-Buffer opaque rasterization partitioned by horizontal bands.
    let mut gbuf = vec![GBufferPixel::default(); (rw as usize) * (rh as usize)];
    gbuf.par_chunks_mut((rw as usize) * band_rows)
        .enumerate()
        .for_each(|(band_idx, slice)| {
            let band_y0 = (band_idx * band_rows) as i32;
            let band_h = slice.len() / (rw as usize);
            let band_y1 = band_y0 + band_h as i32 - 1;

            for tri in &opaque_tris {
                if tri.y_max < band_y0 || tri.y_min > band_y1 {
                    continue;
                }
                let ys = tri.y_min.max(band_y0);
                let ye = tri.y_max.min(band_y1);
                let mat = tri.material;
                let emissive = Vec3::from(mat.emissive);
                let metallic = mat.metallic.clamp(0.0, 1.0);

                for py in ys..=ye {
                    let local_row = (py - band_y0) as usize * (rw as usize);
                    let fy = py as f32 + 0.5;
                    for px in tri.x_min..=tri.x_max {
                        let p = Vec2::new(px as f32 + 0.5, fy);
                        let e0 = edge_fn(tri.s1, tri.s2, p);
                        if e0 < 0.0 {
                            continue;
                        }
                        let e1 = edge_fn(tri.s2, tri.s0, p);
                        if e1 < 0.0 {
                            continue;
                        }
                        let e2 = edge_fn(tri.s0, tri.s1, p);
                        if e2 < 0.0 {
                            continue;
                        }

                        let w0 = e0 * tri.inv_area;
                        let w1 = e1 * tri.inv_area;
                        let w2 = e2 * tri.inv_area;

                        let inv_w = w0 * tri.inv_w0 + w1 * tri.inv_w1 + w2 * tri.inv_w2;
                        if inv_w <= 1e-8 {
                            continue;
                        }
                        let depth = if cam.is_perspective() {
                            1.0 / inv_w
                        } else {
                            w0 * tri.z0 + w1 * tri.z1 + w2 * tri.z2
                        };

                        let cell = &mut slice[local_row + px as usize];
                        if depth >= cell.depth {
                            continue;
                        }

                        let rec_w = 1.0 / inv_w;
                        let world_pos = (tri.p0_w * w0 + tri.p1_w * w1 + tri.p2_w * w2) * rec_w;
                        let world_norm = (tri.n0_w * w0 + tri.n1_w * w1 + tri.n2_w * w2)
                            .normalize_or_zero();
                        let uv = (tri.uv0_w * w0 + tri.uv1_w * w1 + tri.uv2_w * w2) * rec_w;
                        let vertex_color =
                            (tri.c0_w * w0 + tri.c1_w * w1 + tri.c2_w * w2) * rec_w;
                        let uv_fp = if mat.voxel_seam {
                            let duv_dx = (tri.duvw_dx - uv * tri.dinvw_dx) * rec_w;
                            let duv_dy = (tri.duvw_dy - uv * tri.dinvw_dy) * rec_w;
                            duv_dx.length().max(duv_dy.length())
                        } else {
                            0.0
                        };
                        let (albedo, world_norm, roughness, seam_glint) =
                            eval_surface_material(mat, uv, world_pos, world_norm, vertex_color, uv_fp);

                        let aux = if draw_wire {
                            let d0 = e0 * tri.inv_len12;
                            let d1 = e1 * tri.inv_len20;
                            let d2 = e2 * tri.inv_len01;
                            let min_d = d0.min(d1).min(d2);
                            if min_d < wire_width {
                                ((1.0 - min_d / wire_width) * 255.0).clamp(0.0, 255.0) as u8
                            } else {
                                0
                            }
                        } else {
                            0
                        };

                        *cell = GBufferPixel {
                            depth,
                            world_pos,
                            world_norm,
                            albedo,
                            emissive,
                            metallic,
                            roughness,
                            flags: FLAG_MESH,
                            aux,
                            seam_glint: (seam_glint * 255.0).clamp(0.0, 255.0) as u8,
                        };
                    }
                }
            }
        });

    // 2. Analytic studio ground floor plane (y = 0) with anti-aliased grid & cast shadow support.
    if eval.show_floor {
        let (_, scene_half) = scene_framing_bounds(&eval.bounds);
        let fade_start = (scene_half * 3.8).max(11.0);
        let fade_end = (fade_start * 3.4).max(38.0);
        let near = cam.near();
        let far = cam.far();
        let floor_base_a = eval.background * 1.15 + Vec3::new(0.048, 0.056, 0.072);
        let floor_base_b = eval.background * 0.92 + Vec3::new(0.036, 0.042, 0.056);

        gbuf.par_chunks_mut(rw as usize)
            .enumerate()
            .for_each(|(py, row)| {
                let fy = py as f32 + 0.5;
                for (px, cell) in row.iter_mut().enumerate() {
                    let fx = px as f32 + 0.5;
                    let (ro, rd) = cam.pixel_ray(fx, fy, fw, fh);
                    if rd.y >= -1e-4 {
                        continue;
                    }
                    let t_hit = -ro.y / rd.y;
                    if t_hit <= near || t_hit >= far {
                        continue;
                    }
                    let p = ro + rd * t_hit;
                    let floor_depth = (p - cam.eye).dot(cam.forward);
                    if floor_depth >= cell.depth || floor_depth < near {
                        continue;
                    }
                    let radial = Vec2::new(p.x, p.z).length();
                    if radial >= fade_end {
                        continue;
                    }
                    let fade = (1.0 - smoothstep(fade_start, fade_end, radial))
                        * smoothstep(0.005, 0.14, -rd.y);
                    if fade <= 0.004 {
                        continue;
                    }

                    // Estimate world footprint across one pixel for anti-aliased grid lines.
                    let (ro_r, rd_r) = cam.pixel_ray(fx + 1.0, fy, fw, fh);
                    let (ro_d, rd_d) = cam.pixel_ray(fx, fy + 1.0, fw, fh);
                    let footprint_x = if rd_r.y < -1e-4 {
                        let px_r = ro_r + rd_r * (-ro_r.y / rd_r.y);
                        (px_r.x - p.x).abs().max((px_r.z - p.z).abs())
                    } else {
                        0.08
                    };
                    let footprint_y = if rd_d.y < -1e-4 {
                        let px_d = ro_d + rd_d * (-ro_d.y / rd_d.y);
                        (px_d.x - p.x).abs().max((px_d.z - p.z).abs())
                    } else {
                        0.08
                    };
                    let fp = footprint_x.max(footprint_y).max(0.002);

                    let albedo = sample_studio_floor(p, fp, floor_base_a, floor_base_b);
                    *cell = GBufferPixel {
                        depth: floor_depth,
                        world_pos: p,
                        world_norm: Vec3::Y,
                        albedo,
                        emissive: Vec3::ZERO,
                        metallic: 0.04,
                        roughness: 0.72,
                        flags: FLAG_FLOOR,
                        aux: (fade * 255.0).clamp(0.0, 255.0) as u8,
                        seam_glint: 0,
                    };
                }
            });
    }

    // 3. Fast world-space horizon SSAO-lite from the G-Buffer (zero speckle, velvety contact shadows).
    let ao_buf: Option<Vec<f32>> = if cfg.ssao {
        let (_, scene_half) = scene_framing_bounds(&eval.bounds);
        let ao_radius = (scene_half * 0.24).clamp(0.28, 1.6);
        let r1 = (3.2 * ssaa as f32).round();
        let r2 = (7.4 * ssaa as f32).round();
        let mut taps = [(0i32, 0i32); 12];
        for i in 0..6 {
            let a1 = (i as f32) * (PI / 3.0);
            taps[i] = ((a1.cos() * r1).round() as i32, (a1.sin() * r1).round() as i32);
            let a2 = a1 + PI / 6.0;
            taps[i + 6] = ((a2.cos() * r2).round() as i32, (a2.sin() * r2).round() as i32);
        }

        let rwi = rw as i32;
        let rhi = rh as i32;
        let gbuf_ref = &gbuf;
        let mut ao = vec![1.0f32; gbuf.len()];
        ao.par_chunks_mut(rw as usize)
            .enumerate()
            .for_each(|(py, ao_row)| {
                let pyi = py as i32;
                let row_off = py * (rw as usize);
                for (px, ao_out) in ao_row.iter_mut().enumerate() {
                    let g = &gbuf_ref[row_off + px];
                    if g.flags == FLAG_SKY {
                        continue;
                    }
                    let p0 = g.world_pos;
                    let n0 = g.world_norm;
                    let pxi = px as i32;
                    let mut occ = 0.0f32;
                    for &(dx, dy) in &taps {
                        let nx = pxi + dx;
                        let ny = pyi + dy;
                        if nx < 0 || ny < 0 || nx >= rwi || ny >= rhi {
                            continue;
                        }
                        let ng = &gbuf_ref[(ny as usize) * (rw as usize) + (nx as usize)];
                        if ng.flags == FLAG_SKY {
                            continue;
                        }
                        let diff = ng.world_pos - p0;
                        let dist_sq = diff.length_squared();
                        if dist_sq < 1e-6 || dist_sq > ao_radius * ao_radius {
                            continue;
                        }
                        let dist = dist_sq.sqrt();
                        let cos_a = n0.dot(diff / dist);
                        if cos_a > 0.12 {
                            let range = 1.0 - dist / ao_radius;
                            occ += (cos_a - 0.12) * range * range;
                        }
                    }
                    *ao_out = (1.0 - occ * (2.1 / 12.0)).clamp(0.28, 1.0);
                }
            });
        Some(ao)
    } else {
        None
    };

    // Key light direction & intensity for subtle sky glow & specular softbox reflection.
    let key_light = eval.lights.iter().find(|l| l.kind == LightKind::Directional);
    let key_dir = key_light
        .map(|l| (-l.direction).normalize_or_zero())
        .unwrap_or_else(|| Vec3::new(0.5, 0.8, 0.45).normalize());
    let key_intensity = key_light.map(|l| l.intensity.max(0.0)).unwrap_or(0.0);
    let ortho_horizon_y = if show_ortho_horizon && eval.show_floor {
        cam.ortho_floor_y_pixel(fh)
    } else {
        None
    };

    // 4. PBR Cook-Torrance HDR lighting pass (parallel per scanline).
    let mut hdr = vec![Vec3::ZERO; gbuf.len()];
    let gbuf_ref = &gbuf;
    let ao_ref = ao_buf.as_deref();
    hdr.par_chunks_mut(rw as usize)
        .enumerate()
        .for_each(|(py, row)| {
            let fy = py as f32 + 0.5;
            let on_horizon = ortho_horizon_y.map(|hy| (py as i32 - hy).abs() <= ssaa as i32 - 1).unwrap_or(false);
            for (px, out_col) in row.iter_mut().enumerate() {
                let idx = py * (rw as usize) + px;
                let g = &gbuf_ref[idx];
                let fx = px as f32 + 0.5;
                let (ro, rd) = cam.pixel_ray(fx, fy, fw, fh);

                if g.flags == FLAG_SKY {
                    let mut sky = sample_sky_gradient(eval, rd, key_dir, key_intensity);
                    if on_horizon {
                        sky = sky.lerp(eval.background * 2.2 + Vec3::new(0.18, 0.22, 0.28), 0.55);
                    }
                    *out_col = sky;
                    continue;
                }

                let ao = ao_ref.map(|a| a[idx]).unwrap_or(1.0);
                let view_dir = if cam.is_perspective() {
                    (ro - g.world_pos).normalize_or_zero()
                } else {
                    -rd
                };
                let seam_glint = g.seam_glint as f32 / 255.0;

                let mut color = shade_pbr(
                    g.world_pos,
                    g.world_norm,
                    view_dir,
                    g.albedo,
                    g.metallic,
                    g.roughness,
                    g.emissive,
                    seam_glint,
                    ao,
                    eval,
                    shadow_map,
                    key_dir,
                    key_intensity,
                );

                color = apply_fog(color, g.world_pos, cam.eye, g.emissive, eval);

                if g.flags == FLAG_FLOOR {
                    let fade = g.aux as f32 / 255.0;
                    let sky = sample_sky_gradient(eval, rd, key_dir, key_intensity);
                    color = sky.lerp(color, fade);
                } else if draw_wire && g.aux > 0 {
                    let wire_t = (g.aux as f32 / 255.0) * 0.85;
                    let luma = g.albedo.dot(Vec3::new(0.2126, 0.7152, 0.0722));
                    let wire_col = if luma > 0.35 {
                        Vec3::new(0.05, 0.09, 0.14)
                    } else {
                        Vec3::new(0.45, 0.88, 1.0)
                    };
                    color = color.lerp(wire_col, wire_t);
                }

                *out_col = color;
            }
        });

    // 5. Transparent forward pass (back-to-front alpha blending against opaque G-Buffer depth).
    if !transparent_tris.is_empty() {
        for tri in &transparent_tris {
            let mat = tri.material;
            let opacity = mat.opacity.clamp(0.0, 1.0);
            let emissive = Vec3::from(mat.emissive);
            let metallic = mat.metallic.clamp(0.0, 1.0);

            for py in tri.y_min..=tri.y_max {
                let row_off = (py as usize) * (rw as usize);
                let fy = py as f32 + 0.5;
                for px in tri.x_min..=tri.x_max {
                    let p = Vec2::new(px as f32 + 0.5, fy);
                    let e0 = edge_fn(tri.s1, tri.s2, p);
                    if e0 < 0.0 {
                        continue;
                    }
                    let e1 = edge_fn(tri.s2, tri.s0, p);
                    if e1 < 0.0 {
                        continue;
                    }
                    let e2 = edge_fn(tri.s0, tri.s1, p);
                    if e2 < 0.0 {
                        continue;
                    }

                    let w0 = e0 * tri.inv_area;
                    let w1 = e1 * tri.inv_area;
                    let w2 = e2 * tri.inv_area;
                    let inv_w = w0 * tri.inv_w0 + w1 * tri.inv_w1 + w2 * tri.inv_w2;
                    if inv_w <= 1e-8 {
                        continue;
                    }
                    let depth = if cam.is_perspective() {
                        1.0 / inv_w
                    } else {
                        w0 * tri.z0 + w1 * tri.z1 + w2 * tri.z2
                    };

                    let idx = row_off + px as usize;
                    if depth >= gbuf[idx].depth {
                        continue;
                    }

                    let rec_w = 1.0 / inv_w;
                    let world_pos = (tri.p0_w * w0 + tri.p1_w * w1 + tri.p2_w * w2) * rec_w;
                    let world_norm =
                        (tri.n0_w * w0 + tri.n1_w * w1 + tri.n2_w * w2).normalize_or_zero();
                    let uv = (tri.uv0_w * w0 + tri.uv1_w * w1 + tri.uv2_w * w2) * rec_w;
                    let vertex_color =
                        (tri.c0_w * w0 + tri.c1_w * w1 + tri.c2_w * w2) * rec_w;
                    let uv_fp = if mat.voxel_seam {
                        let duv_dx = (tri.duvw_dx - uv * tri.dinvw_dx) * rec_w;
                        let duv_dy = (tri.duvw_dy - uv * tri.dinvw_dy) * rec_w;
                        duv_dx.length().max(duv_dy.length())
                    } else {
                        0.0
                    };
                    let (albedo, world_norm, roughness, seam_glint) =
                        eval_surface_material(mat, uv, world_pos, world_norm, vertex_color, uv_fp);

                    let (ro, rd) = cam.pixel_ray(px as f32 + 0.5, fy, fw, fh);
                    let view_dir = if cam.is_perspective() {
                        (ro - world_pos).normalize_or_zero()
                    } else {
                        -rd
                    };

                    let mut src = shade_pbr(
                        world_pos,
                        world_norm,
                        view_dir,
                        albedo,
                        metallic,
                        roughness,
                        emissive,
                        seam_glint,
                        1.0,
                        eval,
                        shadow_map,
                        key_dir,
                        key_intensity,
                    );
                    src = apply_fog(src, world_pos, cam.eye, emissive, eval);

                    // Subtle Fresnel rim boost on translucent glass-like materials.
                    let fresnel = (1.0 - world_norm.dot(view_dir).max(0.0)).powi(3);
                    let eff_alpha = (opacity + (1.0 - opacity) * fresnel * 0.45).clamp(0.0, 1.0);
                    if draw_wire {
                        let d0 = e0 * tri.inv_len12;
                        let d1 = e1 * tri.inv_len20;
                        let d2 = e2 * tri.inv_len01;
                        if d0.min(d1).min(d2) < wire_width {
                            src = src.lerp(Vec3::new(0.45, 0.88, 1.0), 0.75);
                        }
                    }

                    hdr[idx] = src * eff_alpha + hdr[idx] * (1.0 - eff_alpha);
                }
            }
        }
    }

    // 6. Linear HDR SSAA box-downsample + optional half-res HDR bloom + exposure + ACES + sRGB.
    let inv_samples = 1.0 / ((ssaa * ssaa) as f32);
    let mut linear_out = vec![Vec3::ZERO; (out_w as usize) * (out_h as usize)];
    linear_out
        .par_chunks_mut(out_w as usize)
        .enumerate()
        .for_each(|(oy, row)| {
            for (ox, px_out) in row.iter_mut().enumerate() {
                let mut sum = Vec3::ZERO;
                for sy in 0..(ssaa as usize) {
                    let ry = (oy * ssaa as usize + sy) * (rw as usize);
                    for sx in 0..(ssaa as usize) {
                        sum += hdr[ry + ox * ssaa as usize + sx];
                    }
                }
                *px_out = sum * inv_samples;
            }
        });

    if eval.bloom_strength > 1e-4 && out_w >= 2 && out_h >= 2 {
        apply_hdr_bloom(
            &mut linear_out,
            out_w as usize,
            out_h as usize,
            eval.bloom_threshold.max(0.0),
            eval.bloom_strength.max(0.0),
        );
    }

    let exposure = eval.exposure.max(0.0);
    let mut out = ImageBuffer::new(out_w, out_h);
    out.rgba
        .par_chunks_mut((out_w as usize) * 4)
        .enumerate()
        .for_each(|(oy, row)| {
            let lin_row = oy * (out_w as usize);
            for ox in 0..(out_w as usize) {
                let mapped = aces_tonemap(linear_out[lin_row + ox] * exposure);
                let base = ox * 4;
                row[base] = linear_to_srgb_u8(mapped.x);
                row[base + 1] = linear_to_srgb_u8(mapped.y);
                row[base + 2] = linear_to_srgb_u8(mapped.z);
                row[base + 3] = 255;
            }
        });

    out
}

#[inline]
fn cobble_hash(ix: i32, iy: i32, seed: u32) -> f32 {
    let mut h = (ix as u32)
        .wrapping_mul(374_761_393)
        .wrapping_add((iy as u32).wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(1_597_334_677));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    h as f32 / u32::MAX as f32
}

#[inline]
fn eval_cobble_detail(uv: Vec2, scale: f32) -> (f32, f32, f32, f32) {
    let s = scale.max(0.01);
    let u_raw = uv.x * s * 0.5;
    let v_raw = uv.y * s;
    let row = v_raw.floor() as i32;
    let stagger = if row & 1 != 0 { 0.5 } else { 0.0 };
    let u_st = u_raw + stagger;
    let col = u_st.floor() as i32;
    let fu = u_st.rem_euclid(1.0);
    let fv = v_raw.rem_euclid(1.0);
    // Matches src/mesh.rs: tightly-packed ~2:1 rectangular staggered cobblestone bricks.
    let du = fu.min(1.0 - fu) * 2.0;
    let dv = fv.min(1.0 - fv);
    let edge_min = du.min(dv);
    let edge_corner = (0.068 - du).max(0.0).powi(2) + (0.068 - dv).max(0.0).powi(2);
    let stone_rect = smoothstep(0.040, 0.062, edge_min);
    let corner_mask = 1.0 - smoothstep(0.020 * 0.020, 0.036 * 0.036, edge_corner);
    let stone_mask = (stone_rect * corner_mask).clamp(0.0, 1.0);
    let stone_var = cobble_hash(col, row, 719);
    // Deterministic per-stone tilt (±0.08) + mortar groove edge bevel tilt for shimmering lamp streaks.
    let tilt_u = (cobble_hash(col, row, 503) - 0.5) * 0.16;
    let tilt_v = (cobble_hash(col, row, 607) - 0.5) * 0.16;
    let edge_u = if fu < 0.5 { -1.0 } else { 1.0 }
        * (1.0 - smoothstep(0.032, 0.095, du))
        * stone_rect
        * 0.22;
    let edge_v = if fv < 0.5 { -1.0 } else { 1.0 }
        * (1.0 - smoothstep(0.032, 0.095, dv))
        * stone_rect
        * 0.22;
    (stone_mask, stone_var, tilt_u + edge_u, tilt_v + edge_v)
}

#[inline]
fn eval_surface_material(
    mat: &Material,
    uv: Vec2,
    world_pos: Vec3,
    world_norm: Vec3,
    vertex_color: Vec3,
    uv_fp: f32,
) -> (Vec3, Vec3, f32, f32) {
    let mut albedo = mat.sample_albedo(uv, world_pos) * vertex_color;
    let mut roughness = mat.roughness.clamp(0.04, 1.0);
    let mut seam_glint = 0.0f32;
    let mut perturbed_norm = world_norm;

    if mat.voxel_seam {
        let fu = uv.x.fract().abs();
        let fv = uv.y.fract().abs();
        let edge_d = fu.min(1.0 - fu).min(fv.min(1.0 - fv));
        let seam_fade = 1.0 - smoothstep(0.06, 0.22, uv_fp);
        let seam_darken = 0.64 + 0.36 * smoothstep(0.0, 0.058, edge_d);
        albedo *= 1.0 - (1.0 - seam_darken) * seam_fade;
        let glint_band =
            smoothstep(0.020, 0.042, edge_d) * (1.0 - smoothstep(0.048, 0.085, edge_d));
        let glint_gate = albedo.max_element().clamp(0.0, 1.0).powf(1.6)
            * (1.0 - smoothstep(0.35, 0.70, roughness));
        seam_glint = (glint_band * seam_fade * glint_gate).clamp(0.0, 1.0);
    }

    if let ProceduralPattern::Cobblestone { scale, .. } = mat.pattern {
        let (stone_mask, stone_var, nx, nz) = eval_cobble_detail(uv, scale);
        let puddle_noise = fbm3(world_pos * 0.42, 4242, 3) * 0.5 + 0.5;
        let puddle = smoothstep(0.50, 0.66, puddle_noise);
        let wet_stone_rough = 0.20 + 0.14 * stone_var;
        let dry_rough = 0.85 + (wet_stone_rough - 0.85) * stone_mask;
        let puddle_rough = 0.065 + 0.040 * (1.0 - stone_mask);
        roughness = (dry_rough + (puddle_rough - dry_rough) * puddle).clamp(0.04, 1.0);
        albedo *= 1.0 - puddle * 0.42;

        let n = world_norm.normalize_or_zero();
        if n.length_squared() > 1e-6 {
            let t_ref = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Z };
            let bitangent = n.cross(t_ref).normalize_or_zero();
            let tangent = bitangent.cross(n).normalize_or_zero();
            let bump_scale = 1.0 - puddle * 0.45;
            perturbed_norm =
                (n + tangent * (nx * bump_scale) + bitangent * (nz * bump_scale))
                    .normalize_or_zero();
        }
    }

    (albedo, perturbed_norm, roughness, seam_glint)
}

#[inline]
fn apply_fog(
    color: Vec3,
    world_pos: Vec3,
    cam_eye: Vec3,
    emissive: Vec3,
    eval: &EvaluatedScene,
) -> Vec3 {
    if !(eval.fog_end > eval.fog_start && eval.fog_end > 0.0) {
        return color;
    }
    let cam_dist = (world_pos - cam_eye).length();
    let fog_t = smoothstep(eval.fog_start, eval.fog_end, cam_dist);
    if fog_t <= 1e-5 {
        return color;
    }
    // Let ultra-bright emissive lights punch warmly through night mist.
    let em_peak = emissive.max_element();
    let fog_weight = if em_peak > 1.0 {
        0.45
    } else {
        1.0 - 0.55 * em_peak.clamp(0.0, 1.0)
    };
    color.lerp(eval.fog_color, fog_t * fog_weight)
}

fn build_gaussian_kernel(radius: usize, sigma: f32) -> Vec<f32> {
    let mut k = vec![0.0f32; radius * 2 + 1];
    let inv_two_s2 = 1.0 / (2.0 * sigma * sigma).max(1e-6);
    let mut sum = 0.0f32;
    for (i, w) in k.iter_mut().enumerate() {
        let d = i as f32 - radius as f32;
        let v = (-d * d * inv_two_s2).exp();
        *w = v;
        sum += v;
    }
    let inv_sum = 1.0 / sum.max(1e-6);
    for w in &mut k {
        *w *= inv_sum;
    }
    k
}

fn blur_separable(src: &[Vec3], tmp: &mut [Vec3], dst: &mut [Vec3], w: usize, h: usize, kernel: &[f32]) {
    let radius = (kernel.len() / 2) as isize;
    let w_max = w as isize - 1;
    let h_max = h as isize - 1;

    // Horizontal pass
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, out_row)| {
        let row_off = y * w;
        for (x, out_px) in out_row.iter_mut().enumerate() {
            let mut acc = Vec3::ZERO;
            let xi = x as isize;
            for (ki, &kw) in kernel.iter().enumerate() {
                let sx = (xi + ki as isize - radius).clamp(0, w_max) as usize;
                acc += src[row_off + sx] * kw;
            }
            *out_px = acc;
        }
    });

    // Vertical pass
    dst.par_chunks_mut(w).enumerate().for_each(|(y, out_row)| {
        let yi = y as isize;
        for (x, out_px) in out_row.iter_mut().enumerate() {
            let mut acc = Vec3::ZERO;
            for (ki, &kw) in kernel.iter().enumerate() {
                let sy = (yi + ki as isize - radius).clamp(0, h_max) as usize;
                acc += tmp[sy * w + x] * kw;
            }
            *out_px = acc;
        }
    });
}

fn apply_hdr_bloom(hdr: &mut [Vec3], w: usize, h: usize, threshold: f32, strength: f32) {
    let bw = w.div_ceil(2);
    let bh = h.div_ceil(2);
    let hdr_ref = &*hdr;

    // 1. Half-res bright extraction preserving chromatic hue of lamps & visors.
    let mut bloom_a = vec![Vec3::ZERO; bw * bh];
    bloom_a
        .par_chunks_mut(bw)
        .enumerate()
        .for_each(|(by, out_row)| {
            let y0 = (by * 2).min(h - 1);
            let y1 = (by * 2 + 1).min(h - 1);
            for (bx, out_px) in out_row.iter_mut().enumerate() {
                let x0 = (bx * 2).min(w - 1);
                let x1 = (bx * 2 + 1).min(w - 1);
                let c = (hdr_ref[y0 * w + x0]
                    + hdr_ref[y0 * w + x1]
                    + hdr_ref[y1 * w + x0]
                    + hdr_ref[y1 * w + x1])
                    * 0.25;
                let c = c.max(Vec3::ZERO).min(Vec3::splat(64.0));
                let luma = c.dot(Vec3::new(0.2126, 0.7152, 0.0722));
                let energy = luma.max(c.max_element() * 0.75);
                if energy > threshold && energy > 1e-5 {
                    let scale = (energy - threshold) / energy;
                    *out_px = c * scale;
                }
            }
        });

    // 2. Two separable Gaussian blur passes (tight inner glow + broad halo).
    let mut tmp = vec![Vec3::ZERO; bw * bh];
    let mut bloom_b = vec![Vec3::ZERO; bw * bh];
    let k1 = build_gaussian_kernel(6, 3.2);
    blur_separable(&bloom_a, &mut tmp, &mut bloom_b, bw, bh, &k1);
    let k2 = build_gaussian_kernel(10, 5.2);
    blur_separable(&bloom_b, &mut tmp, &mut bloom_a, bw, bh, &k2);

    // 3. Bilinearly upsample and add bloom back into the full-res linear HDR buffer.
    let bloom_ref = &bloom_a;
    let sx_scale = bw as f32 / w as f32;
    let sy_scale = bh as f32 / h as f32;
    let bx_max = (bw - 1) as f32;
    let by_max = (bh - 1) as f32;

    hdr.par_chunks_mut(w).enumerate().for_each(|(oy, row)| {
        let fy = ((oy as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, by_max);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(bh - 1);
        let ty = fy - y0 as f32;
        let row0 = y0 * bw;
        let row1 = y1 * bw;
        for (ox, px_out) in row.iter_mut().enumerate() {
            let fx = ((ox as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, bx_max);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(bw - 1);
            let tx = fx - x0 as f32;
            let c0 = bloom_ref[row0 + x0].lerp(bloom_ref[row0 + x1], tx);
            let c1 = bloom_ref[row1 + x0].lerp(bloom_ref[row1 + x1], tx);
            *px_out += c0.lerp(c1, ty) * strength;
        }
    });
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn shade_pbr(
    world_pos: Vec3,
    raw_norm: Vec3,
    view_dir: Vec3,
    albedo: Vec3,
    metallic: f32,
    roughness: f32,
    emissive: Vec3,
    seam_glint: f32,
    ao: f32,
    eval: &EvaluatedScene,
    shadow_map: Option<&ShadowMap>,
    key_dir: Vec3,
    key_intensity: f32,
) -> Vec3 {
    let n = if raw_norm.length_squared() > 1e-8 {
        raw_norm.normalize()
    } else {
        Vec3::Y
    };
    let v = if view_dir.length_squared() > 1e-8 {
        view_dir.normalize()
    } else {
        Vec3::Z
    };
    let n_dot_v = n.dot(v).max(1e-4);

    let rough = (roughness - seam_glint * 0.22).clamp(0.04, 1.0);
    let metal = metallic.clamp(0.0, 1.0);
    let f0 = Vec3::splat(0.04 + seam_glint * 0.07).lerp(albedo, metal);
    let a = rough * rough;
    let a2 = a * a;
    let k = (rough + 1.0) * (rough + 1.0) * 0.125;
    let spec_boost = 1.0 + seam_glint * 0.85;

    let mut direct = Vec3::ZERO;

    for (li, light) in eval.lights.iter().enumerate() {
        if light.intensity <= 1e-4 {
            continue;
        }
        let (l_dir, radiance) = match light.kind {
            LightKind::Directional => {
                let d = (-light.direction).normalize_or_zero();
                (d, light.color * light.intensity)
            }
            LightKind::Point => {
                let to_l = light.position - world_pos;
                let dist_sq = to_l.length_squared();
                if dist_sq > 28.0 * 28.0 {
                    continue;
                }
                let d = dist_sq.sqrt().max(1e-4);
                let atten = 1.0 / (1.0 + 0.24 * d + 0.20 * d * d);
                (to_l / d, light.color * (light.intensity * atten))
            }
            LightKind::Spot => {
                let to_l = light.position - world_pos;
                let dist_sq = to_l.length_squared().max(0.04);
                let d = to_l / dist_sq.sqrt();
                let spot_cos = (-d).dot(light.direction.normalize_or_zero());
                // Smooth studio cone (inner ~25 deg, outer ~46 deg).
                let cone = smoothstep(0.695, 0.906, spot_cos);
                if cone <= 1e-4 {
                    continue;
                }
                (d, light.color * (light.intensity * cone / dist_sq))
            }
        };

        let n_dot_l = n.dot(l_dir);
        if n_dot_l <= 0.0 {
            continue;
        }

        let shadow = match shadow_map {
            Some(sm) if sm.light_index == li => sm.sample_pcf(world_pos, n, n_dot_l),
            _ => 1.0,
        };
        if shadow <= 1e-4 {
            continue;
        }

        let h = (v + l_dir).normalize_or_zero();
        let n_dot_h = n.dot(h).max(0.0);
        let v_dot_h = v.dot(h).max(0.0);

        // GGX Normal Distribution Function
        let denom_d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
        let d_term = a2 / (PI * denom_d * denom_d).max(1e-6);

        // Smith Schlick-GGX Geometry Function
        let g1_v = n_dot_v / (n_dot_v * (1.0 - k) + k).max(1e-5);
        let g1_l = n_dot_l / (n_dot_l * (1.0 - k) + k).max(1e-5);
        let g_term = g1_v * g1_l;

        // Schlick Fresnel Approximation
        let fresnel = f0 + (Vec3::ONE - f0) * (1.0 - v_dot_h).powi(5);

        let specular =
            ((d_term * g_term * fresnel) / (4.0 * n_dot_v * n_dot_l).max(1e-4)) * spec_boost;
        let k_d = (Vec3::ONE - fresnel) * (1.0 - metal);
        let diffuse = k_d * albedo * FRAC_1_PI;

        direct += (diffuse + specular) * radiance * (n_dot_l * shadow);
    }

    // Scene-driven hemisphere ambient lighting scaled strictly by ambient_intensity.
    let bg = eval.background;
    let amb_col = eval.ambient_color.max(Vec3::ZERO);
    let amb_int = eval.ambient_intensity.max(0.0);
    let hemi_t = n.y * 0.5 + 0.5;
    let sky_amb = (amb_col * 1.45 + bg * 0.45) * amb_int;
    let ground_amb = (amb_col * 0.40 + bg * 0.15) * amb_int;
    let irr = ground_amb.lerp(sky_amb, hemi_t);
    let ambient_diff = albedo * (1.0 - metal) * irr * 0.72;

    let refl = (n * (2.0 * n_dot_v) - v).normalize_or_zero();
    let mut env =
        (sample_sky_gradient(eval, refl, key_dir, key_intensity) + amb_col * 0.25) * amb_int;
    // Soft overhead directional lobe in reflections (only when a directional key light is present).
    if key_intensity > 1e-3 {
        let panel_exp = (2.0 + (1.0 - rough) * 18.0).clamp(2.0, 20.0);
        let panel_hit = refl.dot(key_dir).max(0.0).powf(panel_exp);
        let panel_scale = key_intensity.min(1.5) * 0.28 * amb_int.min(1.0);
        env += Vec3::new(0.95, 0.92, 0.88) * (panel_hit * panel_scale * (1.0 - rough * 0.65));
    }

    let f_ibl_max = Vec3::splat(1.0 - rough).max(f0);
    let f_ibl = f0 + (f_ibl_max - f0) * (1.0 - n_dot_v).powi(5);
    let ambient_spec = env * f_ibl * (1.0 - rough * 0.55) * (1.0 + seam_glint * 0.85);

    direct + (ambient_diff + ambient_spec) * ao + emissive
}

#[inline]
fn sample_sky_gradient(
    eval: &EvaluatedScene,
    dir: Vec3,
    key_dir: Vec3,
    key_intensity: f32,
) -> Vec3 {
    let bg = eval.background;
    let amb_scale = eval.ambient_intensity.clamp(0.0, 1.0);
    let h = dir.y.clamp(-1.0, 1.0);
    let horizon = bg * (0.4 + 1.15 * amb_scale) + Vec3::new(0.032, 0.042, 0.058) * amb_scale;
    let zenith = bg * (0.25 + 0.35 * amb_scale) + Vec3::new(0.006, 0.010, 0.018) * amb_scale;
    let nadir = bg * (0.15 + 0.15 * amb_scale) + Vec3::new(0.004, 0.005, 0.008) * amb_scale;

    let mut base = if h >= 0.0 {
        horizon.lerp(zenith, h.powf(0.58))
    } else {
        horizon.lerp(nadir, (-h).powf(0.65))
    };

    if eval.fog_end > eval.fog_start && eval.fog_end > 0.0 {
        let horizon_band = (1.0 - h.abs()).powi(2);
        base = base.lerp(eval.fog_color, horizon_band * 0.75);
    }

    // Gentle atmospheric studio lift toward key direction when directional key is active.
    if key_intensity > 1e-3 {
        let glow = dir.dot(key_dir).max(0.0).powi(6) * 0.04 * key_intensity.min(1.5);
        base += Vec3::new(0.95, 0.92, 0.86) * glow;
    }
    base
}

#[inline]
fn sample_studio_floor(p: Vec3, footprint: f32, base_a: Vec3, base_b: Vec3) -> Vec3 {
    // Subtle large matte studio tile variation.
    let tx = p.x.floor() as i32;
    let tz = p.z.floor() as i32;
    let mut col = if (tx + tz) & 1 == 0 { base_a } else { base_b };

    // Anti-aliased minor (1m) and major (5m) grid lines.
    let minor_dist = grid_line_dist(p.x, p.z, 1.0);
    let minor_w = (footprint * 1.35).max(0.014);
    let minor_mask = 1.0 - smoothstep(0.0, minor_w, minor_dist);
    let minor_fade = 1.0 / (1.0 + footprint * 8.0);
    col = col.lerp(col * 1.55 + Vec3::new(0.04, 0.05, 0.065), minor_mask * 0.55 * minor_fade);

    let major_dist = grid_line_dist(p.x, p.z, 5.0);
    let major_w = (footprint * 1.8).max(0.022);
    let major_mask = 1.0 - smoothstep(0.0, major_w, major_dist);
    col = col.lerp(col * 1.9 + Vec3::new(0.08, 0.095, 0.12), major_mask * 0.72);

    // Subtle colored X (red) and Z (blue) studio origin axis lines.
    let axis_w = (footprint * 1.9).max(0.025);
    let x_axis = 1.0 - smoothstep(0.0, axis_w, p.z.abs());
    let z_axis = 1.0 - smoothstep(0.0, axis_w, p.x.abs());
    col = col.lerp(Vec3::new(0.55, 0.16, 0.16), x_axis * 0.55);
    col = col.lerp(Vec3::new(0.16, 0.30, 0.62), z_axis * 0.55);

    col
}

#[inline]
fn grid_line_dist(x: f32, z: f32, spacing: f32) -> f32 {
    let gx = (x / spacing - (x / spacing).round()).abs() * spacing;
    let gz = (z / spacing - (z / spacing).round()).abs() * spacing;
    gx.min(gz)
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn aces_tonemap(x: Vec3) -> Vec3 {
    let c = x.max(Vec3::ZERO);
    let aces_raw = ((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14)).clamp(Vec3::ZERO, Vec3::ONE);
    let peak = c.max_element();
    let hue_preserved = if peak > 1e-6 {
        let mapped_peak =
            ((peak * (2.51 * peak + 0.03)) / (peak * (2.43 * peak + 0.59) + 0.14)).clamp(0.0, 1.0);
        c * (mapped_peak / peak)
    } else {
        Vec3::ZERO
    };
    aces_raw.lerp(hue_preserved, 0.35).clamp(Vec3::ZERO, Vec3::ONE)
}

#[inline]
fn linear_to_srgb_u8(x: f32) -> u8 {
    let c = x.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

// ============================================================================
// 6. Built-in 5x7 Bitmap Font & Badge Drawing Helper
// ============================================================================

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01111, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b01111],
        'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111],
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
        't' => [0b00100, 0b00100, 0b01110, 0b00100, 0b00100, 0b00101, 0b00010],
        's' => [0b00000, 0b00000, 0b01111, 0b10000, 0b01110, 0b00001, 0b11110],
        '=' => [0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        '#' => [0b01010, 0b01010, 0b11111, 0b01010, 0b11111, 0b01010, 0b01010],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        ':' => [0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        '_' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        ' ' => [0; 7],
        other => glyph_5x7(other.to_ascii_uppercase()),
    }
}

fn draw_text_5x7(img: &mut ImageBuffer, x: i32, y: i32, text: &str, scale: u32, fg: [u8; 4]) {
    let s = scale.max(1) as i32;
    let advance = 6 * s;
    for (ci, ch) in text.chars().enumerate() {
        let rows = glyph_5x7(ch);
        let gx = x + (ci as i32) * advance;
        for (ry, bits) in rows.iter().enumerate() {
            for col in 0..5 {
                if (bits & (1 << (4 - col))) != 0 {
                    for sy in 0..s {
                        for sx in 0..s {
                            img.blend_pixel(gx + col * s + sx, y + (ry as i32) * s + sy, fg);
                        }
                    }
                }
            }
        }
    }
}

fn draw_text_badge(
    img: &mut ImageBuffer,
    x: i32,
    y: i32,
    text: &str,
    scale: u32,
    fg: [u8; 4],
    bg: [u8; 4],
) {
    let s = scale.max(1) as i32;
    let len = text.chars().count() as i32;
    if len == 0 {
        return;
    }
    let pad_x = 3 * s;
    let pad_y = 2 * s;
    let text_w = len * 6 * s - s;
    let text_h = 7 * s;
    img.fill_rect(x, y, text_w + pad_x * 2, text_h + pad_y * 2, bg);
    draw_text_5x7(img, x + pad_x, y + pad_y, text, scale, fg);
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{Easing, Transform};
    use crate::mesh::{Mesh, ProceduralPattern};
    use crate::scene::{Keyframe, NodeAnimation, SceneNode};

    fn make_cube(material: Material) -> Mesh {
        let mut m = Mesh::new();
        m.material = material;
        let h = 0.6_f32;
        let corners = [
            Vec3::new(-h, -h, h),
            Vec3::new(h, -h, h),
            Vec3::new(h, h, h),
            Vec3::new(-h, h, h),
            Vec3::new(-h, -h, -h),
            Vec3::new(h, -h, -h),
            Vec3::new(h, h, -h),
            Vec3::new(-h, h, -h),
        ];
        for c in corners {
            m.push_vertex(c, c.normalize(), Vec2::ZERO);
        }
        m.push_quad(0, 1, 2, 3);
        m.push_quad(5, 4, 7, 6);
        m.push_quad(4, 0, 3, 7);
        m.push_quad(1, 5, 6, 2);
        m.push_quad(3, 2, 6, 7);
        m.push_quad(4, 5, 1, 0);
        m.recompute_flat_normals();
        m.ensure_box_uvs();
        m
    }

    fn make_test_scene() -> Scene {
        let mut scene = Scene::new();
        scene.duration = 2.0;
        let mat = Material {
            name: "checker_metal".to_string(),
            color: [0.85, 0.35, 0.22],
            metallic: 0.35,
            roughness: 0.32,
            emissive: [0.05, 0.01, 0.0],
            opacity: 1.0,
            pattern: ProceduralPattern::Checker {
                scale: 3.0,
                color2: [0.92, 0.88, 0.82],
            },
            voxel_seam: false,
        };
        scene.upsert_node(SceneNode {
            name: "hero".to_string(),
            parent: None,
            transform: Transform {
                position: Vec3::new(0.0, 0.6, 0.0),
                rotation_deg: Vec3::new(0.0, 28.0, 0.0),
                ..Default::default()
            },
            mesh: Some(make_cube(mat)),
            armature: None,
            anim: NodeAnimation {
                pos: vec![
                    Keyframe {
                        time: 0.0,
                        value: Vec3::new(-0.8, 0.6, 0.0),
                        easing: Easing::EaseInOut,
                    },
                    Keyframe {
                        time: 2.0,
                        value: Vec3::new(0.8, 0.6, 0.0),
                        easing: Easing::Linear,
                    },
                ],
                ..Default::default()
            },
            visible: true,
        });

        let glass = Material {
            name: "glass".to_string(),
            color: [0.25, 0.72, 0.96],
            metallic: 0.1,
            roughness: 0.15,
            emissive: [0.0, 0.05, 0.08],
            opacity: 0.45,
            pattern: ProceduralPattern::Solid,
            voxel_seam: false,
        };
        scene.upsert_node(SceneNode {
            name: "glass_box".to_string(),
            parent: None,
            transform: Transform {
                position: Vec3::new(0.0, 0.6, 1.4),
                scale: Vec3::new(0.5, 0.5, 0.5),
                ..Default::default()
            },
            mesh: Some(make_cube(glass)),
            armature: None,
            anim: NodeAnimation::default(),
            visible: true,
        });
        scene
    }

    fn has_color_variation(img: &ImageBuffer) -> bool {
        if img.rgba.len() < 8 {
            return false;
        }
        let first = &img.rgba[0..3];
        img.rgba.chunks_exact(4).any(|px| &px[0..3] != first)
    }

    #[test]
    fn single_frame_render_and_ssaa_and_wireframe() {
        let scene = make_test_scene();
        let cfg = RenderConfig {
            width: 160,
            height: 120,
            ssaa: 1,
            shadows: true,
            ssao: true,
            wireframe: false,
        };
        let img = render_frame(&scene, 0.5, &cfg);
        assert_eq!(img.width, 160);
        assert_eq!(img.height, 120);
        assert_eq!(img.rgba.len(), 160 * 120 * 4);
        assert!(img.rgba.chunks_exact(4).all(|px| px[3] == 255));
        assert!(has_color_variation(&img));

        let cfg2 = RenderConfig {
            width: 96,
            height: 72,
            ssaa: 2,
            shadows: true,
            ssao: true,
            wireframe: true,
        };
        let img2 = render_frame(&scene, 1.0, &cfg2);
        assert_eq!(img2.width, 96);
        assert_eq!(img2.height, 72);
        assert!(has_color_variation(&img2));

        // Near-plane clipping stress test: camera right inside the cube
        let mut inside_scene = make_test_scene();
        inside_scene.camera.position = Vec3::new(0.0, 0.6, 0.25);
        inside_scene.camera.target = Vec3::new(0.0, 0.6, -2.0);
        let clipped = render_frame(&inside_scene, 0.0, &cfg);
        assert_eq!(clipped.rgba.len(), 160 * 120 * 4);
    }

    #[test]
    fn quad_render_layout_and_variation() {
        let scene = make_test_scene();
        let cfg = RenderConfig {
            width: 240,
            height: 180,
            ssaa: 1,
            shadows: true,
            ssao: true,
            wireframe: false,
        };
        let quad = render_quad(&scene, 0.5, &cfg);
        assert_eq!(quad.width, 240);
        assert_eq!(quad.height, 180);
        assert_eq!(quad.rgba.len(), 240 * 180 * 4);
        assert!(has_color_variation(&quad));

        // Verify divider line pixel at x = 120 is opaque.
        let idx = (90 * 240 + 120) * 4;
        assert_eq!(quad.rgba[idx + 3], 255);
    }

    #[test]
    fn storyboard_dimensions_and_non_empty_pixels() {
        let scene = make_test_scene();
        let sb = render_storyboard(&scene, 5, 3, 96, 72);
        assert_eq!(sb.width, 3 * 96);
        assert_eq!(sb.height, 2 * 72);
        assert_eq!(sb.rgba.len(), (3 * 96 * 2 * 72 * 4) as usize);
        assert!(has_color_variation(&sb));

        // First tile and last tile should differ because hero moves along X over [0, 2].
        let mut sum_a = 0u64;
        let mut sum_b = 0u64;
        for y in 16..64 {
            for x in 16..80 {
                let ia = (y * sb.width as usize + x) * 4;
                let ib = ((y + 72) * sb.width as usize + (x + 96)) * 4;
                sum_a += sb.rgba[ia] as u64 + sb.rgba[ia + 1] as u64 + sb.rgba[ia + 2] as u64;
                sum_b += sb.rgba[ib] as u64 + sb.rgba[ib + 1] as u64 + sb.rgba[ib + 2] as u64;
            }
        }
        assert_ne!(sum_a, sum_b, "storyboard tiles should reflect animation progress");
    }

    #[test]
    fn png_encoding_roundtrip_signature() {
        let scene = make_test_scene();
        let img = render_frame(
            &scene,
            0.0,
            &RenderConfig {
                width: 64,
                height: 48,
                ..Default::default()
            },
        );
        let bytes = img.encode_png_bytes().expect("PNG encode must succeed");
        assert!(bytes.len() > 64);
        assert_eq!(
            &bytes[..8],
            &[137, 80, 78, 71, 13, 10, 26, 10],
            "must start with PNG magic signature"
        );

        let decoder = png::Decoder::new(bytes.as_slice());
        let reader = decoder.read_info().expect("PNG header must decode");
        assert_eq!(reader.info().width, 64);
        assert_eq!(reader.info().height, 48);
        assert_eq!(reader.info().color_type, png::ColorType::Rgba);
    }

    #[test]
    fn vertex_colors_multiply_material_albedo() {
        let mut scene = Scene::new();
        scene.show_floor = false;
        scene.background = [0.0, 0.0, 0.0];
        scene.camera.position = Vec3::new(0.0, 0.0, 3.0);
        scene.camera.target = Vec3::ZERO;

        let mut red_quad = Mesh::new();
        red_quad.material = Material {
            color: [1.0, 1.0, 1.0],
            roughness: 0.9,
            metallic: 0.0,
            ..Default::default()
        };
        let v0 = red_quad.push_vertex_colored(Vec3::new(-1.0, -1.0, 0.0), Vec3::Z, Vec2::new(0.0, 0.0), [1.0, 0.0, 0.0]);
        let v1 = red_quad.push_vertex_colored(Vec3::new(1.0, -1.0, 0.0), Vec3::Z, Vec2::new(1.0, 0.0), [0.0, 0.0, 1.0]);
        let v2 = red_quad.push_vertex_colored(Vec3::new(1.0, 1.0, 0.0), Vec3::Z, Vec2::new(1.0, 1.0), [0.0, 0.0, 1.0]);
        let v3 = red_quad.push_vertex_colored(Vec3::new(-1.0, 1.0, 0.0), Vec3::Z, Vec2::new(0.0, 1.0), [1.0, 0.0, 0.0]);
        red_quad.push_quad(v0, v1, v2, v3);

        scene.upsert_node(SceneNode {
            name: "colored_quad".to_string(),
            parent: None,
            transform: Transform::default(),
            mesh: Some(red_quad),
            armature: None,
            anim: NodeAnimation::default(),
            visible: true,
        });

        let img = render_frame(
            &scene,
            0.0,
            &RenderConfig {
                width: 64,
                height: 64,
                shadows: false,
                ssao: false,
                ..Default::default()
            },
        );
        let left_idx = (32 * 64 + 18) * 4;
        let right_idx = (32 * 64 + 46) * 4;
        assert!(
            img.rgba[left_idx] > img.rgba[left_idx + 2] + 30,
            "left side should be red-tinted: {:?}",
            &img.rgba[left_idx..left_idx + 3]
        );
        assert!(
            img.rgba[right_idx + 2] > img.rgba[right_idx] + 30,
            "right side should be blue-tinted: {:?}",
            &img.rgba[right_idx..right_idx + 3]
        );
    }

    #[test]
    fn voxel_seam_darkens_border_glints_bevel_and_fades_with_distance() {
        let glossy = Material {
            color: [1.0, 1.0, 1.0],
            roughness: 0.25,
            voxel_seam: true,
            ..Default::default()
        };
        let (border_alb, _, _, border_glint) =
            eval_surface_material(&glossy, Vec2::new(0.005, 0.5), Vec3::ZERO, Vec3::Y, Vec3::ONE, 0.01);
        let (bevel_alb, _, _, bevel_glint) =
            eval_surface_material(&glossy, Vec2::new(0.044, 0.5), Vec3::ZERO, Vec3::Y, Vec3::ONE, 0.01);
        let (center_alb, _, _, center_glint) =
            eval_surface_material(&glossy, Vec2::new(0.5, 0.5), Vec3::ZERO, Vec3::Y, Vec3::ONE, 0.01);
        let (far_border_alb, _, _, far_glint) =
            eval_surface_material(&glossy, Vec2::new(0.005, 0.5), Vec3::ZERO, Vec3::Y, Vec3::ONE, 0.30);

        assert!(border_alb.x < 0.84 && border_alb.x >= 0.62);
        assert!(center_alb.x > 0.99);
        assert!(bevel_alb.x > border_alb.x && bevel_alb.x <= center_alb.x);
        assert!(bevel_glint > 0.5, "glint should peak on bright glossy bevel band");
        assert!(border_glint < 0.1 && center_glint < 0.01);
        assert!(
            far_border_alb.x > 0.99 && far_glint < 0.01,
            "distant voxels must attenuate seam and glint to prevent moire"
        );

        let dark_matte = Material {
            color: [0.05, 0.05, 0.06],
            roughness: 0.85,
            voxel_seam: true,
            ..Default::default()
        };
        let (_, _, _, dark_glint) =
            eval_surface_material(&dark_matte, Vec2::new(0.044, 0.5), Vec3::ZERO, Vec3::Y, Vec3::ONE, 0.01);
        assert!(
            dark_glint < 1e-4,
            "dark matte voxels must never get glowing wireframe outlines, got {dark_glint}"
        );
    }

    #[test]
    fn wet_cobblestone_modulates_roughness_for_stone_mortar_and_puddles() {
        let mat = Material {
            color: [0.3, 0.32, 0.36],
            roughness: 0.5,
            pattern: ProceduralPattern::Cobblestone {
                scale: 2.0,
                color2: [0.05, 0.05, 0.06],
            },
            ..Default::default()
        };

        let mut min_rough = f32::INFINITY;
        let mut max_rough = f32::NEG_INFINITY;
        let mut saw_wet_stone = false;
        let mut saw_perturbed_normal = false;
        for iz in 0..24 {
            for ix in 0..24 {
                let p = Vec3::new(ix as f32 * 0.7, 0.0, iz as f32 * 0.7);
                let (_, n_stone, r_stone, _) =
                    eval_surface_material(&mat, Vec2::new(0.5, 0.25), p, Vec3::Y, Vec3::ONE, 0.01);
                let (_, _, r_mortar, _) =
                    eval_surface_material(&mat, Vec2::new(0.0, 0.0), p, Vec3::Y, Vec3::ONE, 0.01);
                min_rough = min_rough.min(r_stone).min(r_mortar);
                max_rough = max_rough.max(r_stone).max(r_mortar);
                if (0.20..=0.35).contains(&r_stone) {
                    saw_wet_stone = true;
                }
                if (n_stone - Vec3::Y).length() > 0.005 {
                    saw_perturbed_normal = true;
                }
            }
        }
        assert!(min_rough <= 0.075, "expected mirror-wet puddle roughness 0.04..0.075, got {min_rough}");
        assert!(max_rough >= 0.80, "expected dry rough mortar grooves ~0.85, got {max_rough}");
        assert!(saw_wet_stone, "expected glossy wet stone tops in 0.20..0.34 roughness");
        assert!(saw_perturbed_normal, "expected cobblestone normal perturbation for lamp streaks");

        // Hue-preserving ACES roll-off should retain rich warm amber separation on hot lanterns.
        let hot_amber = aces_tonemap(Vec3::new(6.0, 3.4, 0.88));
        assert!(
            hot_amber.x - hot_amber.z > 0.30,
            "warm amber highlights should not clip to sterile white: {hot_amber:?}"
        );
    }

    #[test]
    fn camera_roll_and_frustum_culling_behave_correctly() {
        let mut cam_eval = EvaluatedCamera {
            position: Vec3::new(0.0, 0.0, 5.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_deg: 50.0,
            roll_deg: 0.0,
        };
        let flat = ViewCamera::from_evaluated(&cam_eval, 160, 90);
        cam_eval.roll_deg = 30.0;
        let rolled = ViewCamera::from_evaluated(&cam_eval, 160, 90);
        assert!((flat.forward - rolled.forward).length() < 1e-5);
        assert!((flat.up.dot(rolled.up) - 30.0_f32.to_radians().cos()).abs() < 1e-4);

        let planes = flat.frustum_planes();
        let visible_box = Aabb {
            min: Vec3::new(-1.0, -1.0, -1.0),
            max: Vec3::new(1.0, 1.0, 1.0),
        };
        let offscreen_box = Aabb {
            min: Vec3::new(50.0, 50.0, -2.0),
            max: Vec3::new(52.0, 52.0, 2.0),
        };
        let behind_box = Aabb {
            min: Vec3::new(-1.0, -1.0, 10.0),
            max: Vec3::new(1.0, 1.0, 12.0),
        };
        assert!(!aabb_outside_frustum(&visible_box, &planes, 0.15));
        assert!(aabb_outside_frustum(&offscreen_box, &planes, 0.15));
        assert!(aabb_outside_frustum(&behind_box, &planes, 0.15));
    }

    #[test]
    fn night_atmosphere_fog_exposure_bloom_and_point_light_cutoff() {
        let mut scene = Scene::new();
        scene.show_floor = false;
        scene.background = [0.005, 0.008, 0.02];
        scene.ambient_color = [0.08, 0.12, 0.25];
        scene.ambient_intensity = 0.08;
        scene.exposure = 1.0;
        scene.fog_color = [0.06, 0.08, 0.18];
        scene.fog_start = 2.0;
        scene.fog_end = 10.0;
        scene.bloom_strength = 0.0;
        scene.bloom_threshold = 0.9;
        scene.camera.position = Vec3::new(0.0, 0.0, 4.0);
        scene.camera.target = Vec3::ZERO;
        scene.lights = vec![crate::scene::Light {
            name: "far_lamp".to_string(),
            kind: LightKind::Point,
            position: Vec3::new(0.0, 0.0, 40.0),
            direction: Vec3::NEG_Y,
            color: [1.0, 0.7, 0.3],
            intensity: 100.0,
            cast_shadow: false,
            pos_keys: Vec::new(),
            intensity_keys: Vec::new(),
        }];

        let lamp_mat = Material {
            name: "lamp".to_string(),
            color: [1.0, 0.8, 0.4],
            emissive: [4.0, 2.8, 1.0],
            roughness: 0.4,
            ..Default::default()
        };
        scene.upsert_node(SceneNode {
            name: "lamp_box".to_string(),
            parent: None,
            transform: Transform {
                scale: Vec3::splat(0.5),
                ..Default::default()
            },
            mesh: Some(make_cube(lamp_mat)),
            armature: None,
            anim: NodeAnimation::default(),
            visible: true,
        });

        let cfg = RenderConfig {
            width: 96,
            height: 72,
            ssaa: 1,
            shadows: false,
            ssao: false,
            wireframe: false,
        };
        let no_bloom = render_frame(&scene, 0.0, &cfg);

        scene.bloom_strength = 0.9;
        let with_bloom = render_frame(&scene, 0.0, &cfg);

        // Pixels just outside the glowing lamp cube should brighten warmly with bloom enabled.
        let halo_idx = (36 * 96 + 32) * 4;
        let sum_no = no_bloom.rgba[halo_idx] as u32
            + no_bloom.rgba[halo_idx + 1] as u32
            + no_bloom.rgba[halo_idx + 2] as u32;
        let sum_yes = with_bloom.rgba[halo_idx] as u32
            + with_bloom.rgba[halo_idx + 1] as u32
            + with_bloom.rgba[halo_idx + 2] as u32;
        assert!(
            sum_yes > sum_no + 8,
            "bloom should add warm glow halo around bright emissive lamp (no={sum_no}, yes={sum_yes})"
        );

        // Exposure scaling check.
        scene.bloom_strength = 0.0;
        scene.exposure = 2.0;
        let higher_exp = render_frame(&scene, 0.0, &cfg);
        let corner_no = no_bloom.rgba[0] as u32 + no_bloom.rgba[1] as u32 + no_bloom.rgba[2] as u32;
        let corner_hi =
            higher_exp.rgba[0] as u32 + higher_exp.rgba[1] as u32 + higher_exp.rgba[2] as u32;
        assert!(corner_hi > corner_no, "higher exposure must brighten output");

        // Point light beyond 28.0 should contribute zero radiance.
        let eval = scene.evaluate(0.0);
        let unlit = shade_pbr(
            Vec3::ZERO,
            Vec3::Z,
            Vec3::Z,
            Vec3::ONE,
            0.0,
            0.5,
            Vec3::ZERO,
            0.0,
            1.0,
            &eval,
            None,
            Vec3::Y,
            0.0,
        );
        assert!(unlit.max_element() < 0.05, "far point light > 28m must be skipped, got {unlit:?}");

        // Fog must resist ultra-bright emissive lights compared to non-emissive surfaces.
        let fogged_plain = apply_fog(Vec3::ZERO, Vec3::new(0.0, 0.0, -10.0), Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO, &eval);
        let fogged_em = apply_fog(Vec3::splat(3.0), Vec3::new(0.0, 0.0, -10.0), Vec3::new(0.0, 0.0, 4.0), Vec3::splat(3.0), &eval);
        assert!((fogged_plain - eval.fog_color).length() < 1e-4);
        assert!(fogged_em.x > eval.fog_color.x + 1.0);
    }

    #[test]
    fn storyboard_times_renders_requested_timestamps_and_handles_empty() {
        let scene = make_test_scene();
        let sb = render_storyboard_times(&scene, &[0.0, 1.0, 2.0], 2, 80, 60);
        assert_eq!(sb.width, 160);
        assert_eq!(sb.height, 120);
        assert!(has_color_variation(&sb));

        let empty_sb = render_storyboard_times(&scene, &[], 2, 64, 48);
        assert_eq!(empty_sb.width, 64);
        assert_eq!(empty_sb.height, 48);
        assert!(has_color_variation(&empty_sb));
    }
}
