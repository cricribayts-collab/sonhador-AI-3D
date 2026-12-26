use sonhador::dsl::{dsl_cheat_sheet, eval_script, EvalOptions};
use sonhador::export::{export_glb, export_obj, export_stl, export_svg_blueprint};
use sonhador::mcp::run_mcp_server;
use sonhador::preview::serve_preview;
use sonhador::render::{
    render_frame, render_quad, render_storyboard, render_storyboard_times, render_video_ffmpeg,
    RenderConfig,
};
use std::env;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
        print_help();
        return;
    }
    if args[0] == "-V" || args[0] == "--version" || args[0] == "version" {
        println!("sonhador 0.3.0");
        return;
    }

    let result = match args[0].as_str() {
        "eval" => cmd_eval(&args[1..]),
        "inspect" => cmd_inspect(&args[1..]),
        "render" => cmd_render(&args[1..]),
        "storyboard" => cmd_storyboard(&args[1..]),
        "animate" => cmd_animate(&args[1..]),
        "audio" => cmd_audio(&args[1..]),
        "draw" => cmd_draw(&args[1..]),
        "export" => cmd_export(&args[1..]),
        "preview" => cmd_preview(&args[1..]),
        "mcp" => run_mcp_server(),
        "docs" => {
            println!("{}", dsl_cheat_sheet());
            Ok(())
        }
        other => Err(format!(
            "Comando desconhecido '{}'. Use `sonhador --help` para ver as opções.",
            other
        )),
    };

    if let Err(err) = result {
        eprintln!("Erro: {}", err);
        process::exit(1);
    }
}

fn print_help() {
    println!(
        r#"Sonhador 0.3.0 — Motor 3D e de Animação ultraleve em Rust para Agentes de IA

USO:
  sonhador <comando> [opções]

COMANDOS:
  eval <script.sonh|-|--code "...">   Avalia cena e opcionalmente exporta/renderiza tudo de uma vez
      --strict                        Rejeita malhas não-manifold / abertas
      --out <arquivo.glb|obj|stl>     Exporta malha/animação 3D
      --render <arquivo.png>          Renderiza um frame PBR sem GPU
      --quad <arquivo.png>            Renderiza preview estúdio 4-vistas
      --storyboard <arquivo.png>      Renderiza grade de quadros da animação para revisão por IA
      --video <arquivo.mp4|gif|webm>  Renderiza vídeo completo via FFmpeg
      --audio <arquivo.wav>           Exporta mix de áudio da cena em WAV
      --draw <arquivo.svg>            Gera blueprint técnico 2D com trajetórias
      --time <seg>                    Instante de tempo para render/export estático (padrão: 0.0)
      --width <px> --height <px>      Resolução de render (padrão: 640x480)
      --frames <n> --cols <c>         Configuração do storyboard (padrão: 9 frames, 3 colunas)
      --fps <n>                       FPS do vídeo (sobrescreve o da cena)
      --json                          Saída resumida em JSON

  inspect <script.sonh>               Inspeciona geometria, invariantes manifold e contatos
      --time <seg>                    Instante para inspeção (padrão: 0.0)
      --audit                         Executa auditoria temporal ao longo da animação
      --samples <n>                   Amostras da auditoria temporal (padrão: 16)
      --json                          Saída em JSON estruturado

  render <script.sonh> --out <img.png> [--time 0.0] [--quad] [--width 640] [--height 480] [--ssaa 1] [--wireframe]
  storyboard <script.sonh> --out <grid.png> [--frames 9] [--cols 3] [--tile-width 320] [--tile-height 240]
  animate <script.sonh> --out <video.mp4|gif|webm> [--width 640] [--height 480] [--fps 24] [--ssaa 1]
  audio <script.sonh> --out <mix.wav> Exporta mix de áudio (synth/arquivos) em WAV
  draw <script.sonh> --out <blueprint.svg> [--time 0.0]
  export <script.sonh> --out <modelo.glb|obj|stl|svg> [--time 0.0]
  preview <script.sonh> [--port 8765] Abre viewer 3D interativo com linha do tempo no navegador
  mcp                                 Inicia servidor MCP (JSON-RPC 2.0 via stdio) para agentes de IA
  docs                                Mostra guia compacto da linguagem Sonhador-Pipe
"#
    );
}

fn load_source(args: &[String]) -> Result<(String, Option<PathBuf>), String> {
    if let Some(code) = get_opt(args, "--code") {
        return Ok((code, None));
    }
    let pos = first_positional(args).ok_or_else(|| {
        "Informe um arquivo .sonh, '-' para stdin, ou --code \"...\"".to_string()
    })?;
    if pos == "-" {
        let mut buf = String::new();
        std::io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| format!("Falha ao ler stdin: {}", e))?;
        Ok((buf, None))
    } else {
        let p = PathBuf::from(&pos);
        let content = fs::read_to_string(&p)
            .map_err(|e| format!("Não foi possível ler '{}': {}", p.display(), e))?;
        Ok((content, Some(p)))
    }
}

fn first_positional(args: &[String]) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-" {
            return Some(a.clone());
        }
        if a.starts_with("--") {
            if takes_value(a) {
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        return Some(a.clone());
    }
    None
}

fn takes_value(flag: &str) -> bool {
    matches!(
        flag,
        "--code"
            | "--out"
            | "--render"
            | "--quad"
            | "--storyboard"
            | "--video"
            | "--audio"
            | "--draw"
            | "--time"
            | "--width"
            | "--height"
            | "--tile-width"
            | "--tile-height"
            | "--frames"
            | "--cols"
            | "--times"
            | "--fps"
            | "--ssaa"
            | "--port"
            | "--samples"
    )
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn get_opt(args: &[String], flag: &str) -> Option<String> {
    for i in 0..args.len() {
        if args[i] == flag && i + 1 < args.len() {
            return Some(args[i + 1].clone());
        }
    }
    None
}

fn get_f32(args: &[String], flag: &str, default: f32) -> f32 {
    get_opt(args, flag)
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(default)
}

fn get_u32(args: &[String], flag: &str, default: u32) -> u32 {
    get_opt(args, flag)
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(default)
}

fn get_usize(args: &[String], flag: &str, default: usize) -> usize {
    get_opt(args, flag)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default)
}

fn export_by_ext(scene: &sonhador::scene::Scene, time: f32, path: &Path) -> Result<(), String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "glb" | "gltf" => export_glb(scene, path),
        "obj" => export_obj(scene, time, path),
        "stl" => export_stl(scene, time, path),
        "svg" => export_svg_blueprint(scene, time, path),
        _ => Err(format!(
            "Formato não suportado '{}'. Use .glb, .obj, .stl ou .svg.",
            path.display()
        )),
    }
}

fn cmd_eval(args: &[String]) -> Result<(), String> {
    let t0 = Instant::now();
    let (src, _) = load_source(args)?;
    let strict = has_flag(args, "--strict");
    let res = eval_script(&src, &EvalOptions { strict })?;
    let time = get_f32(args, "--time", 0.0);

    let cfg = RenderConfig {
        width: get_u32(args, "--width", 640),
        height: get_u32(args, "--height", 480),
        ssaa: get_u32(args, "--ssaa", 1).clamp(1, 2),
        shadows: true,
        ssao: true,
        wireframe: has_flag(args, "--wireframe"),
    };

    if let Some(out) = get_opt(args, "--out") {
        export_by_ext(&res.scene, time, Path::new(&out))?;
    }
    if let Some(render_out) = get_opt(args, "--render") {
        let img = render_frame(&res.scene, time, &cfg);
        img.save_png(Path::new(&render_out))?;
    }
    if let Some(quad_out) = get_opt(args, "--quad") {
        let img = render_quad(&res.scene, time, &cfg);
        img.save_png(Path::new(&quad_out))?;
    }
    if let Some(sb_out) = get_opt(args, "--storyboard") {
        let cols = get_usize(args, "--cols", 3);
        let tw = get_u32(args, "--tile-width", 320);
        let th = get_u32(args, "--tile-height", 240);
        let img = if let Some(times_str) = get_opt(args, "--times") {
            let times = parse_times_list(&times_str)?;
            render_storyboard_times(&res.scene, &times, cols, tw, th)
        } else {
            let frames = get_usize(args, "--frames", 9);
            render_storyboard(&res.scene, frames, cols, tw, th)
        };
        img.save_png(Path::new(&sb_out))?;
    }
    if let Some(vid_out) = get_opt(args, "--video") {
        let fps = get_opt(args, "--fps").and_then(|s| s.parse::<u32>().ok());
        render_video_ffmpeg(&res.scene, Path::new(&vid_out), &cfg, fps)?;
    }
    if let Some(audio_out) = get_opt(args, "--audio") {
        let exported = sonhador::audio::export_scene_audio_wav(&res.scene, Path::new(&audio_out))?;
        if !exported && !has_flag(args, "--json") {
            eprintln!(
                "Aviso: cena não possui trilhas de áudio; '{}' não foi gerado.",
                audio_out
            );
        }
    }
    if let Some(draw_out) = get_opt(args, "--draw") {
        export_svg_blueprint(&res.scene, time, Path::new(&draw_out))?;
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if has_flag(args, "--json") {
        let report = res.scene.inspect(time);
        let payload = serde_json::json!({
            "summary": res.delta_summary,
            "warnings": res.warnings,
            "elapsed_ms": elapsed_ms,
            "report": report,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).unwrap_or_default()
        );
    } else {
        println!("{} ({:.1} ms)", res.delta_summary, elapsed_ms);
        for w in &res.warnings {
            eprintln!("Aviso: {}", w);
        }
    }
    Ok(())
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    let (src, _) = load_source(args)?;
    let res = eval_script(&src, &EvalOptions { strict: false })?;
    let time = get_f32(args, "--time", 0.0);
    let report = res.scene.inspect(time);
    let audit = if has_flag(args, "--audit") {
        let samples = get_usize(args, "--samples", 16);
        Some(res.scene.audit_animation(samples))
    } else {
        None
    };

    if has_flag(args, "--json") {
        let payload = serde_json::json!({
            "report": report,
            "audit": audit,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).unwrap_or_default()
        );
    } else {
        println!(
            "Cena @ t={:.2}s | nós={} | vértices={} | triângulos={} | watertight={}",
            report.time,
            report.node_count,
            report.total_vertices,
            report.total_triangles,
            if report.all_watertight { "SIM" } else { "NAO" }
        );
        for n in &report.nodes {
            println!(
                "  - {:16} tris={:<5} WT={:<5} NM={} shells={} vol={:.3} bbox=({:.2},{:.2},{:.2})..({:.2},{:.2},{:.2})",
                n.name,
                n.stats.triangles,
                n.stats.watertight,
                n.stats.non_manifold_edges,
                n.stats.shells,
                n.stats.volume,
                n.world_bbox.min.x,
                n.world_bbox.min.y,
                n.world_bbox.min.z,
                n.world_bbox.max.x,
                n.world_bbox.max.y,
                n.world_bbox.max.z
            );
        }
        if !report.contacts.is_empty() {
            println!("Contatos relevantes:");
            for c in &report.contacts {
                println!("  - {} <-> {}: {:?} (gap={:.4})", c.a, c.b, c.kind, c.gap);
            }
        }
        if let Some(a) = audit {
            println!(
                "Auditoria temporal ({} amostras, {:.2}s): clean={} | floor_hits={} | jumps={} | collisions={}",
                a.samples,
                a.duration,
                a.clean,
                a.floor_penetrations.len(),
                a.teleport_jumps.len(),
                a.collisions.len()
            );
        }
    }
    Ok(())
}

fn cmd_render(args: &[String]) -> Result<(), String> {
    let t0 = Instant::now();
    let (src, _) = load_source(args)?;
    let out = get_opt(args, "--out").ok_or_else(|| "Informe --out <imagem.png>".to_string())?;
    let res = eval_script(&src, &EvalOptions { strict: false })?;
    let time = get_f32(args, "--time", 0.0);
    let cfg = RenderConfig {
        width: get_u32(args, "--width", 640),
        height: get_u32(args, "--height", 480),
        ssaa: get_u32(args, "--ssaa", 1).clamp(1, 2),
        shadows: true,
        ssao: true,
        wireframe: has_flag(args, "--wireframe"),
    };
    let img = if has_flag(args, "--quad") {
        render_quad(&res.scene, time, &cfg)
    } else {
        render_frame(&res.scene, time, &cfg)
    };
    img.save_png(Path::new(&out))?;
    println!(
        "Renderizado '{}' ({}x{}) em {:.1} ms",
        out,
        img.width,
        img.height,
        t0.elapsed().as_secs_f64() * 1000.0
    );
    Ok(())
}

fn cmd_storyboard(args: &[String]) -> Result<(), String> {
    let t0 = Instant::now();
    let (src, _) = load_source(args)?;
    let out = get_opt(args, "--out").ok_or_else(|| "Informe --out <storyboard.png>".to_string())?;
    let res = eval_script(&src, &EvalOptions { strict: false })?;
    let cols = get_usize(args, "--cols", 3);
    let tw = get_u32(args, "--tile-width", 320);
    let th = get_u32(args, "--tile-height", 240);
    let (img, frame_count) = if let Some(times_str) = get_opt(args, "--times") {
        let times = parse_times_list(&times_str)?;
        let n = times.len();
        (render_storyboard_times(&res.scene, &times, cols, tw, th), n)
    } else {
        let frames = get_usize(args, "--frames", 9);
        (render_storyboard(&res.scene, frames, cols, tw, th), frames)
    };
    img.save_png(Path::new(&out))?;
    println!(
        "Storyboard '{}' ({} frames, {}x{}) gerado em {:.1} ms",
        out,
        frame_count,
        img.width,
        img.height,
        t0.elapsed().as_secs_f64() * 1000.0
    );
    Ok(())
}

fn parse_times_list(s: &str) -> Result<Vec<f32>, String> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let trimmed = part.trim().trim_end_matches('s');
        if trimmed.is_empty() {
            continue;
        }
        let val = trimmed
            .parse::<f32>()
            .map_err(|_| format!("Tempo inválido em --times: '{}'", part))?;
        out.push(val);
    }
    if out.is_empty() {
        return Err("Lista --times vazia".to_string());
    }
    Ok(out)
}

fn cmd_animate(args: &[String]) -> Result<(), String> {
    let t0 = Instant::now();
    let (src, _) = load_source(args)?;
    let out = get_opt(args, "--out").ok_or_else(|| "Informe --out <video.mp4|gif|webm>".to_string())?;
    let res = eval_script(&src, &EvalOptions { strict: false })?;
    let cfg = RenderConfig {
        width: get_u32(args, "--width", 640),
        height: get_u32(args, "--height", 480),
        ssaa: get_u32(args, "--ssaa", 1).clamp(1, 2),
        shadows: true,
        ssao: true,
        wireframe: has_flag(args, "--wireframe"),
    };
    let fps = get_opt(args, "--fps").and_then(|s| s.parse::<u32>().ok());
    let total = render_video_ffmpeg(&res.scene, Path::new(&out), &cfg, fps)?;
    println!(
        "Vídeo '{}' ({} frames, {}x{}) renderizado em {:.2} s",
        out,
        total,
        cfg.width,
        cfg.height,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn cmd_audio(args: &[String]) -> Result<(), String> {
    let t0 = Instant::now();
    let (src, _) = load_source(args)?;
    let out = get_opt(args, "--out").ok_or_else(|| "Informe --out <mix.wav>".to_string())?;
    let res = eval_script(&src, &EvalOptions { strict: false })?;
    let exported = sonhador::audio::export_scene_audio_wav(&res.scene, Path::new(&out))?;
    if exported {
        println!(
            "Áudio '{}' ({} trilhas) exportado em {:.1} ms",
            out,
            res.scene.audio_tracks.len(),
            t0.elapsed().as_secs_f64() * 1000.0
        );
    } else {
        println!("Cena não possui trilhas de áudio; nenhum arquivo gerado.");
    }
    Ok(())
}

fn cmd_draw(args: &[String]) -> Result<(), String> {
    let (src, _) = load_source(args)?;
    let out = get_opt(args, "--out").ok_or_else(|| "Informe --out <blueprint.svg>".to_string())?;
    let res = eval_script(&src, &EvalOptions { strict: false })?;
    let time = get_f32(args, "--time", 0.0);
    export_svg_blueprint(&res.scene, time, Path::new(&out))?;
    println!("Blueprint técnico '{}' gerado com sucesso.", out);
    Ok(())
}

fn cmd_export(args: &[String]) -> Result<(), String> {
    let (src, _) = load_source(args)?;
    let out = get_opt(args, "--out").ok_or_else(|| "Informe --out <arquivo.glb|obj|stl|svg>".to_string())?;
    let res = eval_script(&src, &EvalOptions { strict: false })?;
    let time = get_f32(args, "--time", 0.0);
    export_by_ext(&res.scene, time, Path::new(&out))?;
    println!("Exportado '{}' com sucesso.", out);
    Ok(())
}

fn cmd_preview(args: &[String]) -> Result<(), String> {
    let (src, path) = load_source(args)?;
    let res = eval_script(&src, &EvalOptions { strict: false })?;
    let port = get_u32(args, "--port", 8765) as u16;
    serve_preview(path.as_deref(), res.scene, port)
}
