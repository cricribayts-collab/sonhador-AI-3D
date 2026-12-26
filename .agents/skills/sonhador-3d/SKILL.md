---
name: sonhador-3d
description: >-
  Model, animate, rig, score audio, and render 3D scenes, characters, and short films
  using Sonhador AI 3D (sonhador.exe) — an ultra-lightweight pure-Rust 3D & animation
  engine designed for AI agents. Use whenever the user asks to create 3D models,
  character turnarounds, voxel/low-poly animations, animated GLB/STL/OBJ exports,
  storyboards, or MP4/GIF videos with sound using Sonhador instead of Blender.
---

# Sonhador AI 3D — Production Modeling, Animation & Audio Workflow

**Sonhador** (`sonhador.exe`, ~1.7 MB pure Rust, zero GPU required) is an AI-native 3D modeling, rigging, animation, CPU PBR rendering, and audio-muxing engine. Always use this workflow when creating or iterating on 3D assets or animated short films in Sonhador.

## 1. Core CLI Commands

```powershell
# Evaluate script + inspect summary (fast syntax & topology check)
.\sonhador.exe eval scene.sonh [--strict] [--json]

# Render single frame or 4-view studio quad (no GPU needed)
.\sonhador.exe render scene.sonh --out preview.png [--time 0.0] [--quad] [--width 640] [--height 480] [--ssaa 1|2]

# Render multi-frame storyboard at EXACT timestamps (ideal for AI visual self-audit!)
.\sonhador.exe storyboard scene.sonh --times 0.5,3.0,6.5,10.5,14.5,18.0 --cols 3 --tile-width 480 --tile-height 270 --out grid.png

# Render full MP4 / WebM / GIF (automatically mixes & muxes AAC/Opus audio if scene has `audio` tracks!)
.\sonhador.exe animate scene.sonh --out video.mp4 --width 960 --height 540 --fps 24

# Export standalone mixed stereo WAV audio
.\sonhador.exe audio scene.sonh --out mix.wav

# Export 3D assets & technical blueprint
.\sonhador.exe export scene.sonh --out model.glb   # Animated glTF 2.0 (hierarchy, skins, COLOR_0, animations)
.\sonhador.exe export scene.sonh --out model.stl   # Binary STL (3D printing)
.\sonhador.exe export scene.sonh --out model.obj   # Wavefront OBJ + MTL
.\sonhador.exe draw   scene.sonh --out plan.svg    # 4-view technical SVG blueprint with motion paths

# Inspect geometry invariants (watertight, non-manifold, contacts) + temporal collision audit
.\sonhador.exe inspect scene.sonh --audit

# Start interactive 3D web preview with timeline & hot-reload
.\sonhador.exe preview scene.sonh --port 8765

# Print full compact DSL cheat-sheet
.\sonhador.exe docs
```

## 2. Hard-Won Technical Gotchas (READ BEFORE WRITING `.sonh`!)

1. **Colors are evaluated in LINEAR space (not sRGB!):**
   - Sonhador applies ACES tonemapping + linear-to-sRGB gamma on output. Passing raw sRGB tuples like `(0.85, 0.25, 0.20)` makes renders look washed-out/pastel!
   - Always convert design sRGB colors to linear (`c ** 2.2` or exact sRGB-to-linear) in your Python scene generator so reds, navies, skin tones, and dark charcoals render rich and true.
2. **`| move(x,y,z)` bakes into mesh vertices — NOT `node.transform.position`:**
   - When building articulated hierarchies (`parent(child, parent)`), NEVER mix `| move()` offsets with absolute `anim pos=` coordinates without setting explicit joint pivots!
   - Best practice: construct articulated limbs in rest-space, attach via `parent(child, parent)`, set exact joint rotation centers with `pivot(node, jx, jy, jz)`, and animate child `rot=(rx,ry,rz)` with delta `pos=(0,0,0)`.
3. **Never use `hidden()` on root anchor nodes:**
   - `hidden()` hides the node **and propagates to all children**. For invisible character/group roots, use a tiny `box(0.01, 0.01, 0.01) | mat("anchor", opacity=0.0)`.
4. **360° Turntable Rotations & Quaternion SLERP:**
   - Keyframing `0.0s -> rot=(0,0,0)` directly to `4.0s -> rot=(0,360,0)` takes the shortest quaternion arc (0° = no spin!).
   - Always keyframe in ≤ 90° steps (`0° -> 90° -> 180° -> 270° -> 360°`, `ease=linear`) for smooth full-circle turntables!
5. **`cyl` vs `cone` argument signatures:**
   - `cyl(radius, height, segs)` takes **3** arguments.
   - `cone(r_bottom, r_top, height, segs)` takes **4** arguments — use `cone` for tapered limbs, poles, pine tiers, and trunks!
6. **Faceted Low-Poly vs Smooth Organic vs Voxel Aesthetics:**
   - **Faceted Low-Poly:** append `| flat()` (alias `| faceted()`) to `cone`, `loft`, `box | bevel`, `box | noise`, `sphere`, or `prism` for crisp stylized low-poly facets.
   - **MagicaVoxel / Micro-Voxel:** use `voxels(size=0.06, jitter=0.04) { palette { ... } fill ... clear ... slice z=N at=(x,y) [...] }` — automatically performs hidden-face culling, 3-neighbor corner AO, and subtle `voxel_seam` bevel grooves.
   - **Dark eyes / pupils:** use higher roughness (`0.75–0.85`) on dark irises/pupils so bright studio sky reflections don't wash dark eyes out to pale grey.
7. **Hard Cinematic Camera Cuts:**
   - Put `ease=step` on the keyframe **right before** each cut (`4.74s -> ... ease=step`, then `4.75s -> ... ease=ease_in_out`) across ALL animated camera channels (`pos`, `target`, `fov`, `roll`) so cuts snap cleanly in 1 frame with zero whip-pan blur.

## 3. Multi-Agent Quality Loop (Mandatory for Hero Models & Short Films)

For complex characters or multi-shot animations, NEVER settle for Round 1. Run an iterative multi-agent loop:

1. **Generator-Script Architecture:** Write a clean Python generator script (in `scratch/`) that emits the `.sonh` file (with an `srgb_to_lin` helper, reusable builders for trees/buildings/props, and parameterized keyframes). This makes each polish round take seconds instead of hand-editing 1,500 lines.
2. **Tiered Multi-Agent Roles:**
   - **Scene / Character Artist (`pro`):** Builds & iterates the generator script, renders `--times` storyboards (and `520×520` macro face close-ups for hero characters), and self-checks before handing off.
   - **Independent Visual Evaluator (`visual-evaluator`, `pro`, read-only):** Inspects renders at `MediaResolution: "high"` side-by-side against reference images/turnarounds, scores 6 concrete dimensions (1–10), separates **`ENGINE_UPGRADES_NEEDED`** (Rust fixes in `src/`) from **`SCENE_FIXES_NEEDED`**, and only issues **`VERDICT: PASS`** when average ≥ 8.2/10 and min dimension ≥ 7.5/10!
   - **Rust Engine Upgrader (`pro`):** Whenever the Evaluator or Artist hits a true engine limitation, upgrade the Rust source (`src/render.rs`, `src/primitives.rs`, `src/dsl.rs`, `src/scene.rs`, `src/audio.rs`), run `cargo test`, and rebuild `sonhador.exe` (`cargo build --release`).
   - **Composer / Sound Designer (`pro` or `flash`):** Either declare built-in procedural SFX (`audio name synth="dark_drone|rain|wind|wet_step|heartbeat|horror_sting|monster_roar|gasp|whoosh|impact|chime|laser|beep|tone" ...`) OR synthesize a custom 44.1 kHz stereo WAV soundtrack externally and link it with `audio soundtrack file="demos/ost.wav" at=0.0s volume=1.0`.
3. **Final Delivery & Verification:**
   - Render final MP4/GIF via `sonhador animate`, verify both `h264` video and `aac` stereo audio streams with `ffprobe` (and `volumedetect` / listening via `read_file` with `AudioOptions`), and export `.glb`/`.stl`/`.obj` as requested.
   - Present results cleanly with clickable links and a live `sonhador preview` URL when helpful.
