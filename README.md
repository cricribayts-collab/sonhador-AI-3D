# Sonhador AI 3D (v0.3.0)

**Sonhador AI 3D** é um motor 3D, de animação e de áudio ultraleve escrito inteiramente em **Rust** (~1,73 MB em release, zero dependências C/GPU), projetado nativamente para ser operado por **agentes de IA**. Inspirado na leveza e sintaxe declarativa do Sculta, o Sonhador vai muito além: adiciona **animação completa por keyframes, cortes cinematográficos de câmera (`ease=step` + `roll`), modelagem nativa de Voxels com Corner-AO, low-poly facetado (`| flat()`), rigging esquelético com Cinemática Inversa (IK) analítica, física, partículas, renderizador PBR em CPU com Bloom HDR, neblina atmosférica, motor de áudio procedural estéreo + mixer FFmpeg, storyboards para auditoria visual por IA, exportação de vídeo MP4/WebM com som, GLB animado, STL/OBJ/SVG, viewer 3D web integrado e servidor MCP nativo**.

---

## 🎬 Galeria v0.3 — Curtas & Personagens 100% Modelados e Renderizados no Sonhador (CPU sem GPU)

### 1. Winter Explorer — Modelo 3D Action Figure (`examples/winter_explorer.sonh`)
`333 nós`, `18.608 triângulos` — esculpido 100% via código no Sonhador e aprovado em turnaround 4 vistas + macro do rosto (`8,30 / 10`):

![Winter Explorer — Turnaround 4 Vistas no Sonhador AI 3D](demos/winter_explorer_r6_turnaround.png)

### 2. Yeti Chase — Curta Low-Poly de 22s com Trilha Sonora (`examples/yeti_chase.sonh`)
`1.160 nós`, 5 atos completos (descida alpina, aparição do Yeti, perseguição com *Dutch tilt*, salto sobre o penhasco, queda no abismo e vitória), aprovado com **`8,4 / 10`**:

![Yeti Chase Storyboard — Sonhador AI 3D v0.3](demos/yeti_r4_storyboard.png)

### 3. Skull Alley — Curta Voxel de 21,5s com Sonoplastia Procedural (`examples/skull_alley.sonh`)
`1.606 nós`, 5 cortes de câmera, 12 postes com Bloom HDR, paralelepípedos molhados reflexivos e 20 trilhas de áudio sintetizadas em Rust puro (`8,50 / 10`):

![Skull Alley Storyboard — Sonhador AI 3D](demos/skull_r3_storyboard.png)

### 4. Outras Demonstrações
| Robô Acenando (`examples/robot_wave.sonh`) | Braço Robótico com IK 2-Ossos (`examples/rigged_arm.sonh`) |
| :---: | :---: |
| ![Robot Wave Storyboard](demos/robot_wave_storyboard.png) | ![Rigged Arm IK Storyboard](demos/rigged_arm_storyboard.png) |

| Sistema Solar & Partículas (`examples/solar_system.sonh`) | Mecanismo CSG + Deformadores + Texto 3D (`examples/bouncing_mech.sonh`) |
| :---: | :---: |
| ![Solar System Storyboard](demos/solar_system_storyboard.png) | ![Bouncing Mech 4-View Quad](demos/bouncing_mech_quad.png) |

---

## 🚀 Funcionalidades Principais (v0.3.0)

- **Linguagem Declarativa Sonhador-Pipe (`.sonh`)**: Sintaxe compacta em *pipe* (`|`) otimizada para gastar poucos tokens, com seletores semânticos (`top_rim`, `bottom_rim`, `outer_rim`), posicionamento relativo (`ground()`, `on()`, `front_of()`, `align()`) e modo `--strict` com rollback transacional.
- **Modelagem CAD + Low-Poly Facetado + Voxel Art + CSG Booleano**:
  - Primitivas: `box`, `sphere`, `cyl`, `cone`, `torus`, `capsule`, `plane`, `prism`, `pyramid`, `lathe`, `extrude`, `loft`, `sweep`, `text3d`, `voxels`.
  - Modificadores & Deformadores: `flat()` (low-poly facetado nítido), `bevel`, `shell`, `subdiv` (*Loop*), `smooth` (*Taubin*), `mirror`, `pattern_linear`, `pattern_radial`, `twist`, `bend`, `taper`, `wave`, `noise`, `inflate`, booleanos CSG *watertight* (`union`, `cut`, `intersect`) e *morph targets* (`morph`).
  - **Voxels com Corner-AO**: `voxels(size, jitter) { palette / fill / clear / slice }` com *hidden-face culling*, Ambient Occlusion de 3 vizinhos, frestas MagicaVoxel (`voxel_seam`) e cores por vértice (`COLOR_0` no GLB).
- **Motor de Animação, Rigging & Física**:
  - Keyframes com rotação SLERP, visibilidade (`visible`), curvas (`linear`, `step`, `ease_in`, `ease_out`, `ease_in_out`, `cubic`, `spring`, `bounce`, `elastic`) e loops (`once`, `loop`, `pingpong`).
  - Movimentos procedurais: `spin`, `orbit`, `oscillate`, `follow_path`, `look_at`, `bounce_physics`.
  - **Rigging & Esqueleto**: `rig`, `bone`, `ik` (IK analítico de 2 ossos) e `bind` (skinning automático).
  - **Partículas determinísticas**: `sparks`, `fountain`, `snow`, `explosion`, `orbit_swarm`.
  - **Câmera cinematográfica multi-shot**: cortes secos (`ease=step`), *Dutch tilt* (`roll`), órbita e *tracking*.
- **Motor de Áudio Procedural + Mixer Externo (Novo na v0.3!)**:
  - Sintetizador estéreo 44,1 kHz em Rust puro com **14 presets** (`dark_drone`, `rain`, `wind`, `wet_step`/`footstep`, `heartbeat`, `horror_sting`, `monster_roar`, `gasp`, `whoosh`, `impact`, `chime`, `laser`, `beep`, `tone`), panning estéreo, *fades*, loop e *soft limiter*.
  - Suporte a arquivos externos (`audio tema file="trilha.mp3" ...`) mixados e muxados automaticamente em AAC/Opus nos vídeos `.mp4`/`.webm` via FFmpeg, além do comando `sonhador audio` para exportar WAV.
- **Renderizador PBR CPU Zero-GPU & Exportação Universal**:
  - PBR Cook-Torrance paralelizado com `rayon`, sombras PCF 3×3, SSAO-lite, **Bloom HDR**, **neblina atmosférica (`fog`)**, padrões `brick`/`cobblestone` molhado e *frustum AABB culling*.
  - **Storyboard** (`--times 0.5,3.0,...`) para auditoria visual por agentes de IA, **MP4/WebM/GIF**, **GLB animado**, **OBJ+MTL**, **STL binário** e **Blueprint SVG**.
- **Servidor MCP Nativo, Preview 3D Web & Skill para Agentes de IA**:
  - Servidor MCP (`sonhador mcp`) com 7 ferramentas + viewer 3D web (`sonhador preview`) + skill pronta em [`.agents/skills/sonhador-3d/SKILL.md`](.agents/skills/sonhador-3d/SKILL.md).

---

## 📦 Compilação e Uso (CLI)

Requer Rust 2021+ (e `ffmpeg` no `PATH` apenas para exportar vídeos MP4/WebM/GIF e mixar arquivos de áudio externos):

```bash
cargo build --release
```

```bash
# Renderizar animação completa já com som embutido (MP4/WebM)
sonhador animate examples/skull_alley.sonh --out skull_alley.mp4 --width 854 --height 480 --fps 24
sonhador animate examples/yeti_chase.sonh  --out yeti_chase.mp4  --width 960 --height 540 --fps 24

# Exportar apenas a trilha sonora mixada em WAV estéreo
sonhador audio examples/skull_alley.sonh --out skull_audio.wav

# Gerar turnaround / storyboard em timestamps exatos
sonhador storyboard examples/winter_explorer.sonh --times 0.0,0.39,1.0,2.0 --cols 4 --tile-width 380 --tile-height 480 --out turnaround.png

# Exportar modelo 3D (GLB animado, STL para impressão 3D, OBJ ou SVG técnico)
sonhador export examples/winter_explorer.sonh --out winter_explorer.glb
sonhador export examples/winter_explorer.sonh --out winter_explorer.stl

# Abrir viewer 3D interativo no navegador com linha do tempo e hot-reload
sonhador preview examples/winter_explorer.sonh --port 8765

# Iniciar servidor MCP para agentes de IA
sonhador mcp
```

---

## 📄 Licença

MIT
