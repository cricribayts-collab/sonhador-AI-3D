use crate::dsl::{eval_script, EvalOptions};
use crate::export::encode_glb_bytes;
use crate::scene::Scene;
use serde::Serialize;
use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime};

struct PreviewState {
    script_path: Option<PathBuf>,
    last_mtime: Option<SystemTime>,
    version: u64,
    last_error: Option<String>,
    scene: Scene,
}

impl PreviewState {
    fn new(script_path: Option<&Path>, initial_scene: Scene) -> Self {
        let last_mtime = script_path
            .and_then(|p| fs::metadata(p).ok())
            .and_then(|m| m.modified().ok());
        Self {
            script_path: script_path.map(Path::to_path_buf),
            last_mtime,
            version: 1,
            last_error: None,
            scene: initial_scene,
        }
    }

    fn refresh(&mut self, force: bool) {
        let Some(path) = self.script_path.clone() else {
            return;
        };
        let cur_mtime = fs::metadata(&path).ok().and_then(|m| m.modified().ok());
        if !force && cur_mtime == self.last_mtime {
            return;
        }
        self.last_mtime = cur_mtime;
        match fs::read_to_string(&path) {
            Ok(src) => match eval_script(&src, &EvalOptions { strict: false }) {
                Ok(res) => {
                    self.scene = res.scene;
                    self.last_error = None;
                    self.version = self.version.saturating_add(1);
                    eprintln!(
                        "[preview] Hot-reloaded '{}' (v{})",
                        path.display(),
                        self.version
                    );
                }
                Err(err) => {
                    self.last_error = Some(err.clone());
                    eprintln!("[preview] Script error in '{}': {}", path.display(), err);
                }
            },
            Err(err) => {
                self.last_error = Some(format!("Failed to read '{}': {}", path.display(), err));
            }
        }
    }
}

#[derive(Serialize)]
struct VersionResponse {
    version: u64,
    error: Option<String>,
    watching: bool,
    script: Option<String>,
}

#[derive(Serialize)]
struct PreviewMeshJson {
    name: String,
    color: [f32; 3],
    metallic: f32,
    roughness: f32,
    emissive: [f32; 3],
    opacity: f32,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<[u32; 3]>,
}

#[derive(Serialize)]
struct PreviewSceneJson {
    version: u64,
    time: f32,
    duration: f32,
    fps: u32,
    background: [f32; 3],
    show_floor: bool,
    camera: crate::scene::EvaluatedCamera,
    report: crate::scene::SceneReport,
    meshes: Vec<PreviewMeshJson>,
}

/// Starts a zero-dependency local HTTP preview server for a Sonhador scene.
///
/// Serves an interactive 3D studio viewer on `127.0.0.1:<port>` with Three.js GLB
/// playback, an automatic offline HTML5 Canvas 3D fallback, and live `.sonh` hot-reload.
pub fn serve_preview(
    script_path: Option<&Path>,
    initial_scene: Scene,
    port: u16,
) -> Result<(), String> {
    let listener = TcpListener::bind(("127.0.0.1", port))
        .map_err(|e| format!("Failed to bind 127.0.0.1:{}: {}", port, e))?;

    let state = Arc::new(Mutex::new(PreviewState::new(script_path, initial_scene)));
    eprintln!(
        "Sonhador 3D Studio Preview listening at http://127.0.0.1:{}",
        port
    );
    if let Some(p) = script_path {
        eprintln!("Watching '{}' for live hot-reload...", p.display());
    }

    for incoming in listener.incoming() {
        let Ok(stream) = incoming else {
            continue;
        };
        let state_ref = Arc::clone(&state);
        thread::spawn(move || {
            handle_connection(stream, &state_ref);
        });
    }
    Ok(())
}

fn handle_connection(mut stream: TcpStream, state: &Mutex<PreviewState>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));

    let Some(req) = read_http_request(&mut stream) else {
        return;
    };

    if req.method != "GET" && req.method != "HEAD" {
        let body = b"Method Not Allowed";
        write_http_response(
            &mut stream,
            "405 Method Not Allowed",
            "text/plain; charset=utf-8",
            if req.method == "HEAD" { &[] } else { body },
            body.len(),
            &[("Allow", "GET, HEAD")],
        );
        return;
    }

    let is_head = req.method == "HEAD";
    let (path, query_str) = match req.target.split_once('?') {
        Some((p, q)) => (p, q),
        None => (req.target.as_str(), ""),
    };
    let query = parse_query(query_str);

    match path {
        "/" | "/index.html" => {
            let body = INDEX_HTML.as_bytes();
            write_http_response(
                &mut stream,
                "200 OK",
                "text/html; charset=utf-8",
                if is_head { &[] } else { body },
                body.len(),
                &[],
            );
        }
        "/version" => {
            let force = query.get("force").copied() == Some("1");
            let payload = {
                let Ok(mut st) = state.lock() else {
                    send_error(&mut stream, "500 Internal Server Error", "Lock poisoned");
                    return;
                };
                st.refresh(force);
                VersionResponse {
                    version: st.version,
                    error: st.last_error.clone(),
                    watching: st.script_path.is_some(),
                    script: st
                        .script_path
                        .as_ref()
                        .map(|p| p.display().to_string()),
                }
            };
            send_json(&mut stream, &payload, is_head);
        }
        "/scene.glb" => {
            let glb_res = {
                let Ok(mut st) = state.lock() else {
                    send_error(&mut stream, "500 Internal Server Error", "Lock poisoned");
                    return;
                };
                st.refresh(false);
                encode_glb_bytes(&st.scene)
            };
            match glb_res {
                Ok(bytes) => {
                    let download = query.get("download").copied() == Some("1");
                    let extra: Vec<(&str, &str)> = if download {
                        vec![(
                            "Content-Disposition",
                            "attachment; filename=\"sonhador_scene.glb\"",
                        )]
                    } else {
                        Vec::new()
                    };
                    write_http_response(
                        &mut stream,
                        "200 OK",
                        "model/gltf-binary",
                        if is_head { &[] } else { &bytes },
                        bytes.len(),
                        &extra,
                    );
                }
                Err(e) => send_error(&mut stream, "500 Internal Server Error", &e),
            }
        }
        "/scene.json" => {
            let payload = {
                let Ok(mut st) = state.lock() else {
                    send_error(&mut stream, "500 Internal Server Error", "Lock poisoned");
                    return;
                };
                st.refresh(false);
                let dur = st.scene.duration.max(0.0);
                let t = query
                    .get("t")
                    .and_then(|v| v.parse::<f32>().ok())
                    .unwrap_or(0.0)
                    .clamp(0.0, dur.max(0.0));
                build_scene_json(&st.scene, st.version, t)
            };
            send_json(&mut stream, &payload, is_head);
        }
        _ => {
            let body = b"Not Found";
            write_http_response(
                &mut stream,
                "404 Not Found",
                "text/plain; charset=utf-8",
                if is_head { &[] } else { body },
                body.len(),
                &[],
            );
        }
    }
}

fn build_scene_json(scene: &Scene, version: u64, t: f32) -> PreviewSceneJson {
    let eval = scene.evaluate(t);
    let report = scene.inspect(t);
    let meshes = eval
        .instances
        .iter()
        .map(|inst| {
            let world_mesh = inst.mesh.transformed(inst.world_matrix);
            PreviewMeshJson {
                name: inst.name.clone(),
                color: inst.material.color,
                metallic: inst.material.metallic,
                roughness: inst.material.roughness,
                emissive: inst.material.emissive,
                opacity: inst.material.opacity,
                positions: world_mesh.positions.iter().map(|v| [v.x, v.y, v.z]).collect(),
                normals: world_mesh.normals.iter().map(|v| [v.x, v.y, v.z]).collect(),
                indices: world_mesh.indices.clone(),
            }
        })
        .collect();

    PreviewSceneJson {
        version,
        time: t,
        duration: scene.duration,
        fps: scene.fps,
        background: scene.background,
        show_floor: scene.show_floor,
        camera: eval.camera,
        report,
        meshes,
    }
}

struct HttpRequest {
    method: String,
    target: String,
}

fn read_http_request(stream: &mut TcpStream) -> Option<HttpRequest> {
    let mut buf = Vec::with_capacity(2048);
    let mut chunk = [0u8; 1024];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if buf.windows(4).any(|w| w == b"\r\n\r\n") || buf.len() >= 16_384 {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    if buf.is_empty() {
        return None;
    }
    let header_str = String::from_utf8_lossy(&buf);
    let first_line = header_str.lines().next()?.trim();
    let mut parts = first_line.split_whitespace();
    let method = parts.next()?.to_ascii_uppercase();
    let target = parts.next()?.to_string();
    Some(HttpRequest { method, target })
}

fn parse_query(query: &str) -> HashMap<&str, &str> {
    let mut map = HashMap::new();
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        if let Some((k, v)) = pair.split_once('=') {
            map.insert(k, v);
        } else {
            map.insert(pair, "");
        }
    }
    map
}

fn send_json<T: Serialize>(stream: &mut TcpStream, value: &T, is_head: bool) {
    match serde_json::to_vec(value) {
        Ok(bytes) => write_http_response(
            stream,
            "200 OK",
            "application/json; charset=utf-8",
            if is_head { &[] } else { &bytes },
            bytes.len(),
            &[],
        ),
        Err(e) => send_error(stream, "500 Internal Server Error", &e.to_string()),
    }
}

fn send_error(stream: &mut TcpStream, status: &str, msg: &str) {
    let body = msg.as_bytes();
    write_http_response(
        stream,
        status,
        "text/plain; charset=utf-8",
        body,
        body.len(),
        &[],
    );
}

fn write_http_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
    content_length: usize,
    extra_headers: &[(&str, &str)],
) {
    let mut header = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {content_length}\r\n\
         Cache-Control: no-store, no-cache, must-revalidate\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Connection: close\r\n"
    );
    for (k, v) in extra_headers {
        header.push_str(k);
        header.push_str(": ");
        header.push_str(v);
        header.push_str("\r\n");
    }
    header.push_str("\r\n");
    let _ = stream.write_all(header.as_bytes());
    if !body.is_empty() {
        let _ = stream.write_all(body);
    }
    let _ = stream.flush();
}

const INDEX_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Sonhador 3D Studio Preview</title>
<style>
  :root {
    --bg: #0a0d14;
    --panel: rgba(16, 21, 32, 0.88);
    --border: rgba(130, 155, 205, 0.18);
    --text: #e6ecf7;
    --muted: #8a99b5;
    --accent: #4f8cff;
    --accent2: #22d3ee;
    --ok: #22c55e;
    --warn: #f59e0b;
    --err: #ef4444;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { width: 100%; height: 100%; overflow: hidden; background: var(--bg); color: var(--text); font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
  #app { position: relative; width: 100%; height: 100%; display: flex; flex-direction: column; }
  header {
    position: absolute; top: 12px; left: 12px; right: 12px; z-index: 20;
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    padding: 10px 14px; border-radius: 12px;
    background: var(--panel); border: 1px solid var(--border); backdrop-filter: blur(12px);
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; letter-spacing: 0.02em; font-size: 14px; }
  .brand-dot { width: 10px; height: 10px; border-radius: 50%; background: linear-gradient(135deg, var(--accent), var(--accent2)); box-shadow: 0 0 10px var(--accent); }
  .stats { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
  .pill {
    padding: 4px 9px; border-radius: 999px; background: rgba(255,255,255,0.05);
    border: 1px solid var(--border); color: var(--text); white-space: nowrap;
  }
  .pill.ok { border-color: rgba(34,197,94,0.45); color: #86efac; background: rgba(34,197,94,0.12); }
  .pill.warn { border-color: rgba(245,158,11,0.45); color: #fcd34d; background: rgba(245,158,11,0.12); }
  .pill.info { border-color: rgba(34,211,238,0.4); color: #67e8f9; background: rgba(34,211,238,0.1); }
  #viewport { position: relative; flex: 1; width: 100%; height: 100%; }
  #fallback-canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: none; cursor: grab; }
  #fallback-canvas:active { cursor: grabbing; }
  #inspector {
    position: absolute; top: 72px; right: 12px; width: 256px; max-height: calc(100% - 164px);
    overflow-y: auto; z-index: 15; padding: 12px; border-radius: 12px;
    background: var(--panel); border: 1px solid var(--border); backdrop-filter: blur(12px);
    font-size: 12px;
  }
  #inspector h3 { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin-bottom: 8px; }
  .node-row {
    display: flex; justify-content: space-between; align-items: center;
    padding: 5px 6px; border-radius: 6px; margin-bottom: 4px;
    background: rgba(255,255,255,0.03); font-family: ui-monospace, monospace; font-size: 11px;
  }
  .node-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 145px; }
  .node-meta { color: var(--muted); }
  #error-banner {
    position: absolute; top: 72px; left: 12px; max-width: 520px; z-index: 25;
    padding: 10px 14px; border-radius: 10px; display: none;
    background: rgba(127, 29, 29, 0.92); border: 1px solid rgba(248, 113, 113, 0.5);
    color: #fecaca; font-family: ui-monospace, monospace; font-size: 12px; white-space: pre-wrap;
  }
  footer {
    position: absolute; bottom: 12px; left: 12px; right: 12px; z-index: 20;
    display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
    padding: 10px 14px; border-radius: 12px;
    background: var(--panel); border: 1px solid var(--border); backdrop-filter: blur(12px);
  }
  button, select, a.btn {
    appearance: none; border: 1px solid var(--border); background: rgba(255,255,255,0.06);
    color: var(--text); padding: 6px 11px; border-radius: 8px; font-size: 12px; font-weight: 600;
    cursor: pointer; text-decoration: none; display: inline-flex; align-items: center; gap: 5px;
    transition: background 0.15s, border-color 0.15s;
  }
  button:hover, select:hover, a.btn:hover { background: rgba(79, 140, 255, 0.2); border-color: rgba(79, 140, 255, 0.55); }
  button.active { background: rgba(79, 140, 255, 0.28); border-color: var(--accent); color: #fff; }
  .timeline-wrap { flex: 1; min-width: 180px; display: flex; align-items: center; gap: 10px; }
  input[type="range"] { flex: 1; accent-color: var(--accent); cursor: pointer; }
  .time-readout { font-family: ui-monospace, monospace; font-size: 12px; color: var(--muted); min-width: 108px; text-align: right; }
  @media (max-width: 780px) { #inspector { display: none; } }
</style>
</head>
<body>
<div id="app">
  <header>
    <div class="brand">
      <span class="brand-dot"></span>
      <span>Sonhador 3D Studio Preview</span>
      <span id="renderer-badge" class="pill info">Loading...</span>
    </div>
    <div class="stats">
      <span id="stat-nodes" class="pill">0 nodes</span>
      <span id="stat-tris" class="pill">0 tris</span>
      <span id="stat-wt" class="pill">WT: --</span>
      <span id="stat-fps" class="pill">0 FPS</span>
      <span id="stat-watch" class="pill" style="display:none">Live Watch</span>
    </div>
  </header>

  <div id="error-banner"></div>
  <div id="viewport">
    <canvas id="fallback-canvas"></canvas>
  </div>

  <aside id="inspector">
    <h3>Scene Nodes</h3>
    <div id="node-list"></div>
  </aside>

  <footer>
    <button id="btn-play" title="Play / Pause (Space)">Play</button>
    <button id="btn-loop" class="active" title="Toggle Loop">Loop</button>
    <select id="sel-speed" title="Playback Speed">
      <option value="0.5">0.5x</option>
      <option value="1" selected>1x</option>
      <option value="2">2x</option>
    </select>
    <div class="timeline-wrap">
      <input id="scrubber" type="range" min="0" max="4" step="0.01" value="0">
      <span id="time-readout" class="time-readout">0.00s / 4.00s</span>
    </div>
    <button id="btn-wire" title="Wireframe (W)">Wireframe</button>
    <button id="btn-cam" title="Reset Camera (R)">Reset Cam</button>
    <button id="btn-reload" title="Reload Scene">Reload</button>
    <a class="btn" href="/scene.glb?download=1" download="sonhador_scene.glb">Download .glb</a>
  </footer>
</div>

<script type="module">
  const els = {
    viewport: document.getElementById('viewport'),
    fallbackCanvas: document.getElementById('fallback-canvas'),
    rendererBadge: document.getElementById('renderer-badge'),
    statNodes: document.getElementById('stat-nodes'),
    statTris: document.getElementById('stat-tris'),
    statWt: document.getElementById('stat-wt'),
    statFps: document.getElementById('stat-fps'),
    statWatch: document.getElementById('stat-watch'),
    nodeList: document.getElementById('node-list'),
    errorBanner: document.getElementById('error-banner'),
    btnPlay: document.getElementById('btn-play'),
    btnLoop: document.getElementById('btn-loop'),
    selSpeed: document.getElementById('sel-speed'),
    scrubber: document.getElementById('scrubber'),
    timeReadout: document.getElementById('time-readout'),
    btnWire: document.getElementById('btn-wire'),
    btnCam: document.getElementById('btn-cam'),
    btnReload: document.getElementById('btn-reload'),
  };

  const state = {
    playing: true,
    loop: true,
    speed: 1.0,
    wireframe: false,
    time: 0.0,
    duration: 4.0,
    version: 0,
    watching: false,
    mode: 'loading',
    sceneJson: null,
    fetchingFrame: false,
    lastFrameFetchMs: 0,
  };

  function updateHud(data) {
    if (!data) return;
    state.sceneJson = data;
    state.duration = Math.max(0.01, data.duration || 4.0);
    els.scrubber.max = String(state.duration);
    if (state.time > state.duration) state.time = 0;

    const r = data.report || {};
    els.statNodes.textContent = `${r.node_count ?? 0} nodes`;
    els.statTris.textContent = `${r.total_triangles ?? 0} tris`;
    els.statWt.textContent = r.all_watertight ? 'WATERTIGHT' : 'OPEN/CHECK';
    els.statWt.className = 'pill ' + (r.all_watertight ? 'ok' : 'warn');

    els.nodeList.innerHTML = '';
    for (const n of (r.nodes || [])) {
      const row = document.createElement('div');
      row.className = 'node-row';
      const wtTag = n.stats && n.stats.watertight ? 'WT' : 'OPEN';
      row.innerHTML = `<span class="node-name" title="${n.name}">${n.name}</span><span class="node-meta">${n.stats ? n.stats.triangles : 0}t · ${wtTag}</span>`;
      els.nodeList.appendChild(row);
    }
    updateTimeUi();
  }

  function updateTimeUi() {
    els.scrubber.value = state.time.toFixed(3);
    els.timeReadout.textContent = `${state.time.toFixed(2)}s / ${state.duration.toFixed(2)}s`;
  }

  async function fetchSceneJson(t = null) {
    const url = t === null ? '/scene.json' : `/scene.json?t=${t.toFixed(3)}`;
    const resp = await fetch(url, { cache: 'no-store' });
    if (!resp.ok) throw new Error('Failed to fetch scene.json');
    return await resp.json();
  }

  // ---- Three.js WebGL Viewer ----
  let threeCtx = null;

  async function initThree() {
    const timeout = new Promise((_, rej) => setTimeout(() => rej(new Error('CDN timeout')), 4500));
    const loaderPromise = Promise.all([
      import('https://esm.sh/three@0.170.0'),
      import('https://esm.sh/three@0.170.0/examples/jsm/controls/OrbitControls.js'),
      import('https://esm.sh/three@0.170.0/examples/jsm/loaders/GLTFLoader.js'),
    ]);
    const [THREE, { OrbitControls }, { GLTFLoader }] = await Promise.race([loaderPromise, timeout]);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(els.viewport.clientWidth, els.viewport.clientHeight);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.1;
    renderer.shadowMap.enabled = true;
    els.viewport.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0a0d14);

    const camera = new THREE.PerspectiveCamera(45, els.viewport.clientWidth / els.viewport.clientHeight, 0.05, 500);
    camera.position.set(4.5, 3.0, 6.0);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.target.set(0, 0.8, 0);

    const hemi = new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.75);
    scene.add(hemi);
    const key = new THREE.DirectionalLight(0xfff5e4, 2.2);
    key.position.set(6, 9, 6);
    key.castShadow = true;
    scene.add(key);
    const rim = new THREE.DirectionalLight(0x93c5fd, 0.9);
    rim.position.set(-5, 4, -6);
    scene.add(rim);

    const grid = new THREE.GridHelper(24, 24, 0x3b82f6, 0x1e293b);
    scene.add(grid);

    const gltfLoader = new GLTFLoader();
    threeCtx = { THREE, renderer, scene, camera, controls, gltfLoader, grid, root: null, mixer: null, camInitialized: false };

    window.addEventListener('resize', () => {
      const w = els.viewport.clientWidth, h = els.viewport.clientHeight;
      camera.aspect = w / Math.max(1, h);
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });

    state.mode = 'three';
    els.rendererBadge.textContent = 'WebGL (Three.js)';
  }

  async function loadThreeScene(preserveCamera) {
    const data = await fetchSceneJson(null);
    updateHud(data);
    if (!threeCtx) return;
    const { THREE, scene, camera, controls, gltfLoader, grid } = threeCtx;
    if (data.background) {
      scene.background = new THREE.Color(data.background[0], data.background[1], data.background[2]);
    }
    grid.visible = data.show_floor !== false;

    if (!preserveCamera || !threeCtx.camInitialized) {
      if (data.camera) {
        camera.fov = data.camera.fov_deg || 45;
        camera.position.set(data.camera.position[0], data.camera.position[1], data.camera.position[2]);
        controls.target.set(data.camera.target[0], data.camera.target[1], data.camera.target[2]);
        camera.updateProjectionMatrix();
        controls.update();
      }
      threeCtx.camInitialized = true;
    }

    const gltf = await gltfLoader.loadAsync('/scene.glb?v=' + Date.now());
    if (threeCtx.root) {
      scene.remove(threeCtx.root);
    }
    threeCtx.root = gltf.scene;
    threeCtx.root.traverse((obj) => {
      if (obj.isMesh) {
        obj.castShadow = true;
        obj.receiveShadow = true;
        if (obj.material) {
          obj.material.wireframe = state.wireframe;
        }
      }
    });
    scene.add(threeCtx.root);

    threeCtx.mixer = null;
    if (gltf.animations && gltf.animations.length > 0) {
      threeCtx.mixer = new THREE.AnimationMixer(threeCtx.root);
      for (const clip of gltf.animations) {
        threeCtx.mixer.clipAction(clip).play();
      }
      threeCtx.mixer.setTime(state.time);
    }
  }

  // ---- Offline Canvas 2D/3D Fallback Viewer ----
  const fb = {
    yaw: 0.72,
    pitch: 0.38,
    dist: 7.5,
    target: [0, 0.8, 0],
    dragging: false,
    lastX: 0,
    lastY: 0,
  };

  function activateFallbackViewer() {
    state.mode = 'fallback';
    els.fallbackCanvas.style.display = 'block';
    els.rendererBadge.textContent = 'Offline Canvas 3D';
    const c = els.fallbackCanvas;

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      c.width = Math.max(1, Math.floor(els.viewport.clientWidth * dpr));
      c.height = Math.max(1, Math.floor(els.viewport.clientHeight * dpr));
    };
    resize();
    window.addEventListener('resize', resize);

    c.addEventListener('pointerdown', (e) => { fb.dragging = true; fb.lastX = e.clientX; fb.lastY = e.clientY; c.setPointerCapture(e.pointerId); });
    c.addEventListener('pointermove', (e) => {
      if (!fb.dragging) return;
      fb.yaw -= (e.clientX - fb.lastX) * 0.008;
      fb.pitch = Math.max(-1.45, Math.min(1.45, fb.pitch + (e.clientY - fb.lastY) * 0.008));
      fb.lastX = e.clientX; fb.lastY = e.clientY;
    });
    c.addEventListener('pointerup', () => { fb.dragging = false; });
    c.addEventListener('wheel', (e) => {
      e.preventDefault();
      fb.dist = Math.max(1.2, Math.min(60, fb.dist * (1 + e.deltaY * 0.001)));
    }, { passive: false });
  }

  function resetFallbackCamera() {
    const cam = state.sceneJson && state.sceneJson.camera;
    if (cam) {
      const dx = cam.position[0] - cam.target[0];
      const dy = cam.position[1] - cam.target[1];
      const dz = cam.position[2] - cam.target[2];
      fb.dist = Math.max(1.5, Math.hypot(dx, dy, dz));
      fb.yaw = Math.atan2(dx, dz);
      fb.pitch = Math.asin(Math.max(-0.98, Math.min(0.98, dy / fb.dist)));
      fb.target = [...cam.target];
    } else {
      fb.yaw = 0.72; fb.pitch = 0.38; fb.dist = 7.5; fb.target = [0, 0.8, 0];
    }
  }

  function renderFallbackCanvas() {
    const c = els.fallbackCanvas;
    const ctx = c.getContext('2d');
    const w = c.width, h = c.height;
    const data = state.sceneJson;
    const bg = (data && data.background) || [0.06, 0.08, 0.12];
    ctx.fillStyle = `rgb(${Math.round(bg[0]*255)}, ${Math.round(bg[1]*255)}, ${Math.round(bg[2]*255)})`;
    ctx.fillRect(0, 0, w, h);

    const cp = Math.cos(fb.pitch), sp = Math.sin(fb.pitch);
    const cy = Math.cos(fb.yaw), sy = Math.sin(fb.yaw);
    const camPos = [
      fb.target[0] + fb.dist * cp * sy,
      fb.target[1] + fb.dist * sp,
      fb.target[2] + fb.dist * cp * cy,
    ];
    // Camera basis
    let fx = fb.target[0] - camPos[0], fy = fb.target[1] - camPos[1], fz = fb.target[2] - camPos[2];
    const fl = Math.hypot(fx, fy, fz) || 1;
    fx /= fl; fy /= fl; fz /= fl;
    let rx = -fz, ry = 0, rz = fx;
    const rl = Math.hypot(rx, rz) || 1;
    rx /= rl; rz /= rl;
    const ux = ry * fz - rz * fy;
    const uy = rz * fx - rx * fz;
    const uz = rx * fy - ry * fx;
    const fov = ((data && data.camera && data.camera.fov_deg) || 45) * Math.PI / 180;
    const focal = (h * 0.5) / Math.tan(fov * 0.5);

    const project = (p) => {
      const vx = p[0] - camPos[0], vy = p[1] - camPos[1], vz = p[2] - camPos[2];
      const cx = vx * rx + vy * ry + vz * rz;
      const cyy = vx * ux + vy * uy + vz * uz;
      const cz = vx * fx + vy * fy + vz * fz;
      if (cz <= 0.08) return null;
      return [w * 0.5 + (cx / cz) * focal, h * 0.5 - (cyy / cz) * focal, cz];
    };

    if (!data || data.show_floor !== false) {
      ctx.strokeStyle = 'rgba(100, 130, 185, 0.22)';
      ctx.lineWidth = 1;
      for (let g = -6; g <= 6; g++) {
        const a = project([g, 0, -6]), b = project([g, 0, 6]);
        if (a && b) { ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); }
        const d = project([-6, 0, g]), e = project([6, 0, g]);
        if (d && e) { ctx.beginPath(); ctx.moveTo(d[0], d[1]); ctx.lineTo(e[0], e[1]); ctx.stroke(); }
      }
    }

    if (!data || !data.meshes) return;
    const lightDir = [0.45, 0.78, 0.42];
    const tris = [];
    for (const m of data.meshes) {
      const pos = m.positions;
      const col = m.color || [0.75, 0.78, 0.85];
      const em = m.emissive || [0, 0, 0];
      for (const idx of m.indices) {
        const p0 = pos[idx[0]], p1 = pos[idx[1]], p2 = pos[idx[2]];
        if (!p0 || !p1 || !p2) continue;
        const s0 = project(p0), s1 = project(p1), s2 = project(p2);
        if (!s0 || !s1 || !s2) continue;
        const uxv = p1[0] - p0[0], uyv = p1[1] - p0[1], uzv = p1[2] - p0[2];
        const vxv = p2[0] - p0[0], vyv = p2[1] - p0[1], vzv = p2[2] - p0[2];
        let nx = uyv * vzv - uzv * vyv, ny = uzv * vxv - uxv * vzv, nz = uxv * vyv - uyv * vxv;
        const nl = Math.hypot(nx, ny, nz) || 1;
        nx /= nl; ny /= nl; nz /= nl;
        const ndotl = Math.max(0.14, nx * lightDir[0] + ny * lightDir[1] + nz * lightDir[2]);
        const r = Math.min(255, Math.round((col[0] * ndotl + em[0] * 0.6) * 255));
        const g = Math.min(255, Math.round((col[1] * ndotl + em[1] * 0.6) * 255));
        const b = Math.min(255, Math.round((col[2] * ndotl + em[2] * 0.6) * 255));
        tris.push({
          depth: (s0[2] + s1[2] + s2[2]) / 3,
          s0, s1, s2,
          fill: `rgb(${r},${g},${b})`,
        });
      }
    }
    tris.sort((a, b) => b.depth - a.depth);
    for (const t of tris) {
      ctx.beginPath();
      ctx.moveTo(t.s0[0], t.s0[1]);
      ctx.lineTo(t.s1[0], t.s1[1]);
      ctx.lineTo(t.s2[0], t.s2[1]);
      ctx.closePath();
      if (!state.wireframe) {
        ctx.fillStyle = t.fill;
        ctx.fill();
        ctx.strokeStyle = 'rgba(0,0,0,0.08)';
        ctx.lineWidth = 0.6;
        ctx.stroke();
      } else {
        ctx.strokeStyle = '#67e8f9';
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }
  }

  // ---- Controls & Hot-Reload ----
  async function reloadAll(preserveCamera = true, forceServer = false) {
    try {
      if (forceServer) {
        await fetch('/version?force=1', { cache: 'no-store' });
      }
      if (state.mode === 'three') {
        await loadThreeScene(preserveCamera);
      } else {
        const data = await fetchSceneJson(state.time);
        updateHud(data);
        if (!preserveCamera) resetFallbackCamera();
      }
    } catch (e) {
      console.error(e);
    }
  }

  els.btnPlay.addEventListener('click', () => {
    state.playing = !state.playing;
    els.btnPlay.textContent = state.playing ? 'Pause' : 'Play';
    els.btnPlay.classList.toggle('active', state.playing);
  });
  els.btnLoop.addEventListener('click', () => {
    state.loop = !state.loop;
    els.btnLoop.classList.toggle('active', state.loop);
  });
  els.selSpeed.addEventListener('change', () => {
    state.speed = parseFloat(els.selSpeed.value) || 1.0;
  });
  els.scrubber.addEventListener('input', () => {
    state.time = parseFloat(els.scrubber.value) || 0;
    updateTimeUi();
    if (threeCtx && threeCtx.mixer) {
      threeCtx.mixer.setTime(state.time);
    } else if (state.mode === 'fallback' && !state.fetchingFrame) {
      state.fetchingFrame = true;
      fetchSceneJson(state.time).then(updateHud).finally(() => { state.fetchingFrame = false; });
    }
  });
  els.btnWire.addEventListener('click', () => {
    state.wireframe = !state.wireframe;
    els.btnWire.classList.toggle('active', state.wireframe);
    if (threeCtx && threeCtx.root) {
      threeCtx.root.traverse((obj) => {
        if (obj.isMesh && obj.material) obj.material.wireframe = state.wireframe;
      });
    }
  });
  els.btnCam.addEventListener('click', () => {
    if (state.mode === 'three') {
      loadThreeScene(false);
    } else {
      resetFallbackCamera();
    }
  });
  els.btnReload.addEventListener('click', () => reloadAll(true, true));

  window.addEventListener('keydown', (e) => {
    if (e.code === 'Space') { e.preventDefault(); els.btnPlay.click(); }
    else if (e.key === 'w' || e.key === 'W') els.btnWire.click();
    else if (e.key === 'r' || e.key === 'R') els.btnCam.click();
  });

  async function pollVersion() {
    try {
      const resp = await fetch('/version', { cache: 'no-store' });
      const info = await resp.json();
      state.watching = !!info.watching;
      els.statWatch.style.display = info.watching ? 'inline-block' : 'none';
      if (info.error) {
        els.errorBanner.style.display = 'block';
        els.errorBanner.textContent = 'Hot-reload error:\n' + info.error;
      } else {
        els.errorBanner.style.display = 'none';
      }
      if (state.version !== 0 && info.version !== state.version) {
        state.version = info.version;
        await reloadAll(true, false);
      } else if (state.version === 0) {
        state.version = info.version;
      }
    } catch (_) {}
  }

  let lastTs = performance.now();
  let fpsAccum = 0, fpsCount = 0;

  function tick(now) {
    const dt = Math.min(0.1, (now - lastTs) / 1000);
    lastTs = now;
    fpsAccum += dt;
    fpsCount += 1;
    if (fpsAccum >= 0.5) {
      els.statFps.textContent = `${Math.round(fpsCount / fpsAccum)} FPS`;
      fpsAccum = 0;
      fpsCount = 0;
    }

    if (state.playing && state.duration > 0) {
      state.time += dt * state.speed;
      if (state.time >= state.duration) {
        if (state.loop) state.time = state.time % state.duration;
        else { state.time = state.duration; state.playing = false; els.btnPlay.textContent = 'Play'; els.btnPlay.classList.remove('active'); }
      }
      updateTimeUi();
    }

    if (state.mode === 'three' && threeCtx) {
      if (threeCtx.mixer) threeCtx.mixer.setTime(state.time);
      threeCtx.controls.update();
      threeCtx.renderer.render(threeCtx.scene, threeCtx.camera);
    } else if (state.mode === 'fallback') {
      if (state.playing && !state.fetchingFrame && now - state.lastFrameFetchMs > 120) {
        state.fetchingFrame = true;
        state.lastFrameFetchMs = now;
        fetchSceneJson(state.time).then(updateHud).finally(() => { state.fetchingFrame = false; });
      }
      renderFallbackCanvas();
    }
    requestAnimationFrame(tick);
  }

  (async () => {
    try {
      await initThree();
      await loadThreeScene(false);
    } catch (_) {
      activateFallbackViewer();
      const data = await fetchSceneJson(0).catch(() => null);
      if (data) { updateHud(data); resetFallbackCamera(); }
    }
    els.btnPlay.textContent = state.playing ? 'Pause' : 'Play';
    els.btnPlay.classList.toggle('active', state.playing);
    await pollVersion();
    setInterval(pollVersion, 1200);
    requestAnimationFrame(tick);
  })();
</script>
</body>
</html>
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Transform;
    use crate::mesh::{Material, Mesh};
    use crate::scene::{NodeAnimation, SceneNode};

    #[test]
    fn parse_query_and_scene_json_snapshot() {
        let q = parse_query("t=1.5&force=1&empty");
        assert_eq!(q.get("t").copied(), Some("1.5"));
        assert_eq!(q.get("force").copied(), Some("1"));
        assert_eq!(q.get("empty").copied(), Some(""));

        let mut scene = Scene::new();
        let mut m = Mesh::new();
        m.material = Material::default();
        m.push_vertex(glam::Vec3::ZERO, glam::Vec3::Y, glam::Vec2::ZERO);
        m.push_vertex(glam::Vec3::X, glam::Vec3::Y, glam::Vec2::X);
        m.push_vertex(glam::Vec3::Z, glam::Vec3::Y, glam::Vec2::Y);
        m.push_tri(0, 1, 2);
        scene.upsert_node(SceneNode {
            name: "tri".to_string(),
            parent: None,
            transform: Transform::default(),
            mesh: Some(m),
            armature: None,
            anim: NodeAnimation::default(),
            visible: true,
        });

        let snap = build_scene_json(&scene, 7, 0.25);
        assert_eq!(snap.version, 7);
        assert_eq!(snap.meshes.len(), 1);
        assert_eq!(snap.meshes[0].name, "tri");
        assert_eq!(snap.meshes[0].indices.len(), 1);
    }
}
