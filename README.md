# Sonhador AI 3D

**Sonhador AI 3D** é um motor 3D e de animação ultraleve escrito inteiramente em **Rust** (~1,56 MB em release, zero dependências C/GPU), projetado nativamente para ser operado por **agentes de IA**. Inspirado na leveza e sintaxe declarativa do Sculta, o Sonhador vai além: adiciona **animação completa por keyframes, rigging esquelético com Cinemática Inversa (IK) analítica, física, partículas, renderizador PBR em CPU com sombras/SSAO, storyboards para auditoria visual por IA, exportação de vídeo MP4/GIF, GLB animado, viewer 3D web integrado e servidor MCP nativo**.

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
- **Modelagem CAD + Orgânica + CSG Booleano**:
  - Primitivas: `box`, `sphere`, `cyl`, `cone`, `torus`, `capsule`, `plane`, `prism`, `pyramid`, `lathe`, `extrude`, `loft`, `sweep`, `text3d`.
  - Modificadores & Deformadores: `bevel`, `shell`, `subdiv` (*Loop*), `smooth` (*Taubin*), `mirror`, `pattern_linear`, `pattern_radial`, `twist`, `bend`, `taper`, `wave`, `noise`, `inflate`, além de booleanos CSG *watertight* (`union`, `cut`, `intersect`) e *morph targets* (`morph`).
  - Modo `--strict` com checagem de invariantes geométricos (*watertight*, *non-manifold*, genus, volume, contatos) e rollback transacional automático.
- **Motor de Animação, Rigging & Física**:
  - Keyframes com rotação SLERP (quaternions) e curvas de *easing* (`linear`, `step`, `ease_in`, `ease_out`, `ease_in_out`, `cubic`, `spring`, `bounce`, `elastic`) + modos de loop (`once`, `loop`, `pingpong`).
  - Movimentos procedurais em 1 linha: `spin`, `orbit`, `oscillate`, `follow_path`, `look_at`, `bounce_physics`.
  - **Rigging & Esqueleto**: `rig`, `bone`, `ik` (IK analítico de 2 ossos com vetor polo) e `bind` (skinning automático por distância em cápsula).
  - **Partículas determinísticas**: `sparks`, `fountain`, `snow`, `explosion`, `orbit_swarm`.
  - **Câmera e Iluminação animáveis**: luzes `directional` (com sombras), `point` e `spot`, órbita de câmera e *tracking* de objetos.
- **Renderização CPU Zero-GPU & Exportação Universal**:
  - Renderizador PBR Cook-Torrance paralelizado com `rayon`, sombras PCF 3×3, SSAO-lite, chão de estúdio e ACES tonemapping.
  - **Storyboard / Contact-Sheet** (`storyboard`) com timestamps por quadro para que IAs multimodais inspecionem a animação inteira em uma única imagem.
  - Exportação para **GLB / glTF 2.0 animado** (com hierarquia, skins, morphs e canais de animação), **MP4 / WebM / GIF** (via FFmpeg), **OBJ + MTL**, **STL binário** e **Blueprint técnico SVG** com cotas e trajetórias.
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
# Avaliar e gerar GLB animado, storyboard, blueprint SVG e vídeo MP4 de uma vez
sonhador eval examples/robot_wave.sonh \
  --out robo.glb \
  --storyboard robo_storyboard.png \
  --draw robo_blueprint.svg \
  --video robo.mp4

# Renderizar preview estúdio 4-vistas (Perspectiva, Frente, Direita, Topo)
sonhador render examples/bouncing_mech.sonh --quad --out quad.png --width 800 --height 600

# Gerar storyboard 3x3 (9 frames) da animação para revisão por IA
sonhador storyboard examples/rigged_arm.sonh --out arm_grid.png --frames 9 --cols 3

# Exportar vídeo MP4 / GIF
sonhador animate examples/solar_system.sonh --out solar.mp4 --width 640 --height 480 --fps 24

# Inspecionar malha (watertight, contatos) e auditar colisões ao longo da animação
sonhador inspect examples/robot_wave.sonh --audit

# Abrir viewer 3D interativo no navegador com linha do tempo e hot-reload
sonhador preview examples/rigged_arm.sonh --port 8765

# Iniciar servidor MCP para agentes de IA
sonhador mcp

# Ver guia compacto da linguagem Sonhador-Pipe
sonhador docs
```

---

## 📜 Exemplo Rápido da DSL (`.sonh`)

```text
scene duration=4.0 fps=24 bg=(0.04, 0.06, 0.10) floor=true

base = cyl(0.85, 0.4, 32) | bevel(0.06, "top_rim") | mat("metal", color=(0.2, 0.23, 0.28), metallic=0.8, roughness=0.3) | ground()
orb  = sphere(0.22, 20) | mat("neon", color=(1.0, 0.25, 0.45), emissive=(2.2, 0.35, 0.6))

anim orb loop=loop {
    0.0s -> pos=(1.2, 1.9, 0.5) ease=ease_in_out
    2.0s -> pos=(-1.1, 1.7, 0.4) ease=ease_in_out
    4.0s -> pos=(1.2, 1.9, 0.5)
}

arm = loft([(0.4, 0.24, 0.24), (1.4, 0.18, 0.18), (2.4, 0.09, 0.09)], 24) | mat("steel", color=(0.86, 0.90, 0.95), metallic=0.88, roughness=0.22)

rig arm_rig {
    bone upper parent=none pos=(0, 0.4, 0) length=1.0
    bone lower parent=upper pos=(0, 1.0, 0) length=1.0
    ik lower target=orb pole=(0, 1.6, 2.0)
}
bind(arm, arm_rig)
```

---

## 📄 Licença

MIT
