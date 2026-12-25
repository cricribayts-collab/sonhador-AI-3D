# Sonhador AI 3D

**Sonhador AI 3D** é um motor 3D e de animação ultraleve escrito inteiramente em **Rust** (~1,67 MB em release, zero dependências C/GPU), projetado nativamente para ser operado por **agentes de IA**. Inspirado na leveza e sintaxe declarativa do Sculta, o Sonhador vai muito além: adiciona **animação completa por keyframes, cortes cinematográficos de câmera (`ease=step` + `roll`), modelagem nativa de Voxels com Corner-AO, rigging esquelético com Cinemática Inversa (IK) analítica, física, partículas, renderizador PBR em CPU com Bloom HDR, neblina atmosférica, paralelepípedos molhados reflexivos, storyboards para auditoria visual por IA, exportação de vídeo MP4/GIF, GLB animado, viewer 3D web integrado e servidor MCP nativo**.

---

## 🎬 Destaque v0.2 — Curta Cinematográfico Voxel (`examples/skull_alley.sonh`)

Cena de **21,5 segundos @ 24 fps** com **1.606 nós, 28.216 triângulos, 5 cortes de câmera, 12 postes com Bloom HDR, rua molhada de paralelepípedos, garoto voxel animado e caveira encapuzada com mandíbula articulada** — modelada via linguagem Sonhador-Pipe e renderizada em CPU pura sem GPU (aprovada com nota **8,50 / 10** em loop multi-agente de avaliação visual):

![Skull Alley Storyboard — Sonhador AI 3D v0.2](demos/skull_r3_storyboard.png)

---

## 🖼️ Galeria de Demonstrações (renderizadas em CPU sem GPU)

| Robô Acenando (`examples/robot_wave.sonh`) | Braço Robótico com IK 2-Ossos (`examples/rigged_arm.sonh`) |
| :---: | :---: |
| ![Robot Wave Storyboard](demos/robot_wave_storyboard.png) | ![Rigged Arm IK Storyboard](demos/rigged_arm_storyboard.png) |

| Sistema Solar & Partículas (`examples/solar_system.sonh`) | Mecanismo CSG + Deformadores + Texto 3D (`examples/bouncing_mech.sonh`) |
| :---: | :---: |
| ![Solar System Storyboard](demos/solar_system_storyboard.png) | ![Bouncing Mech 4-View Quad](demos/bouncing_mech_quad.png) |

---

## 🚀 Funcionalidades Principais

- **Linguagem Declarativa Sonhador-Pipe (`.sonh`)**: Sintaxe compacta em *pipe* (`|`) otimizada para gastar poucos tokens, com seletores semânticos (`top_rim`, `bottom_rim`, `outer_rim`) e posicionamento relativo (`ground()`, `on()`, `front_of()`, `align()`).
- **Motor Nativo de Voxel Art (`voxels { ... }`)**:
  - Blocos declarativos `palette`, `fill`, `clear`, `set` e pintura em fatias ASCII 2D (`slice x/y/z`).
  - *Hidden-face culling* automático, **Corner Ambient Occlusion** (3 vizinhos por vértice), micro-chanfro estilo MagicaVoxel (`voxel_seam`) e exportação de cores por vértice (`COLOR_0` no GLB).
- **Modelagem CAD + Orgânica + CSG Booleano**:
  - Primitivas: `box`, `sphere`, `cyl`, `cone`, `torus`, `capsule`, `plane`, `prism`, `pyramid`, `lathe`, `extrude`, `loft`, `sweep`, `text3d`, `voxels`.
  - Modificadores & Deformadores: `bevel`, `shell`, `subdiv` (*Loop*), `smooth` (*Taubin*), `mirror`, `pattern_linear`, `pattern_radial`, `twist`, `bend`, `taper`, `wave`, `noise`, `inflate`, além de booleanos CSG *watertight* (`union`, `cut`, `intersect`) e *morph targets* (`morph`).
  - Modo `--strict` com checagem de invariantes geométricos (*watertight*, *non-manifold*, genus, volume, contatos) e rollback transacional automático.
- **Motor de Animação, Rigging & Física**:
  - Keyframes com rotação SLERP (quaternions), visibilidade (`visible`) e curvas de *easing* (`linear`, `step`, `ease_in`, `ease_out`, `ease_in_out`, `cubic`, `spring`, `bounce`, `elastic`) + modos de loop (`once`, `loop`, `pingpong`).
  - Movimentos procedurais em 1 linha: `spin`, `orbit`, `oscillate`, `follow_path`, `look_at`, `bounce_physics`.
  - **Rigging & Esqueleto**: `rig`, `bone`, `ik` (IK analítico de 2 ossos com vetor polo) e `bind` (skinning automático por distância em cápsula).
  - **Partículas determinísticas**: `sparks`, `fountain`, `snow`, `explosion`, `orbit_swarm`.
  - **Câmera cinematográfica multi-shot**: cortes secos (`ease=step`), inclinação lateral (`roll` / *Dutch tilt*), órbita, *tracking* e luzes `directional`, `point` e `spot`.
- **Renderização CPU Zero-GPU & Exportação Universal**:
  - Renderizador PBR Cook-Torrance paralelizado com `rayon`, sombras PCF 3×3, SSAO-lite, **Bloom HDR**, **neblina atmosférica (`fog`)**, padrões procedurais (`brick`, `cobblestone` molhado com poças reflexivas e micro-relevo), *frustum AABB culling* e tonemapping ACES preservando tons quentes.
  - **Storyboard / Contact-Sheet** (`storyboard`, inclusive com `--times 0.5,3.0,...`) com timestamps por quadro para que IAs multimodais inspecionem a animação inteira em uma única imagem.
  - Exportação para **GLB / glTF 2.0 animado** (com hierarquia, skins, morphs, `COLOR_0` e canais de animação), **MP4 / WebM / GIF** (via FFmpeg), **OBJ + MTL**, **STL binário** e **Blueprint técnico SVG** com cotas e trajetórias.
- **Servidor MCP Nativo & Preview 3D Web**:
  - Servidor JSON-RPC 2.0 via stdio (`sonhador mcp`) expondo 7 ferramentas (`sonhador_eval`, `sonhador_inspect`, `sonhador_render`, `sonhador_animate`, `sonhador_export`, `sonhador_tx`, `sonhador_docs`) com retorno de imagem inline em base64.
  - Viewer 3D web embutido (`sonhador preview`) com play/pause, linha do tempo, controle orbital e *hot-reload*.

---

## 📦 Compilação e Uso (CLI)

Requer Rust 2021+ (e `ffmpeg` no `PATH` apenas para exportar vídeos MP4/WebM/GIF):

```bash
cargo build --release
```

### Comandos principais

```bash
# Renderizar o curta cinematográfico voxel completo (21,5s @ 24 fps)
sonhador animate examples/skull_alley.sonh --out skull_alley.mp4 --width 854 --height 480 --fps 24

# Gerar storyboard em timestamps exatos para auditoria visual por IA
sonhador storyboard examples/skull_alley.sonh \
  --times 0.5,3.0,6.5,10.5,11.8,14.5,16.3,18.0,20.5 \
  --cols 3 --tile-width 480 --tile-height 270 \
  --out skull_storyboard.png

# Avaliar e gerar GLB animado, storyboard, blueprint SVG e vídeo MP4 de uma vez
sonhador eval examples/robot_wave.sonh \
  --out robo.glb \
  --storyboard robo_storyboard.png \
  --draw robo_blueprint.svg \
  --video robo.mp4

# Renderizar preview estúdio 4-vistas (Perspectiva, Frente, Direita, Topo)
sonhador render examples/bouncing_mech.sonh --quad --out quad.png --width 800 --height 600

# Inspecionar malha (watertight, contatos) e auditar colisões ao longo da animação
sonhador inspect examples/robot_wave.sonh --audit

# Abrir viewer 3D interativo no navegador com linha do tempo e hot-reload
sonhador preview examples/rigged_arm.sonh --port 8765

# Iniciar servidor MCP para agentes de IA
sonhador mcp
```

---

## 📄 Licença

MIT
