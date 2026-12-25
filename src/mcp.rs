use crate::dsl::{dsl_cheat_sheet, eval_into_scene, EvalOptions};
use crate::export::{export_glb, export_obj, export_stl, export_svg_blueprint};
use crate::render::{
    render_frame, render_quad, render_storyboard, render_video_ffmpeg, RenderConfig,
};
use crate::scene::Scene;
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::Path;

const PROTOCOL_VERSION: &str = "2024-11-05";

/// Stateful MCP (Model Context Protocol) JSON-RPC 2.0 session for Sonhador.
pub struct McpSession {
    scene: Scene,
    tx_stack: Vec<Scene>,
}

impl Default for McpSession {
    fn default() -> Self {
        Self::new()
    }
}

impl McpSession {
    pub fn new() -> Self {
        Self {
            scene: Scene::new(),
            tx_stack: Vec::new(),
        }
    }

    pub fn scene(&self) -> &Scene {
        &self.scene
    }

    /// Handles a single parsed JSON-RPC 2.0 message, returning `None` for notifications.
    pub fn handle_request(&mut self, req: &Value) -> Option<Value> {
        let id = req.get("id").cloned();
        let method = match req.get("method").and_then(Value::as_str) {
            Some(m) => m,
            None => {
                return id.map(|req_id| {
                    json_rpc_error(req_id, -32600, "Invalid Request: missing 'method'")
                });
            }
        };

        // Notifications (no id, or explicit notifications/*) never produce a response.
        if method.starts_with("notifications/") || id.is_none() {
            return None;
        }
        let req_id = id.unwrap_or(Value::Null);
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        match method {
            "initialize" => Some(json_rpc_ok(
                req_id,
                json!({
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {}
                    },
                    "serverInfo": {
                        "name": "sonhador",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }),
            )),
            "ping" => Some(json_rpc_ok(req_id, json!({}))),
            "tools/list" => Some(json_rpc_ok(req_id, json!({ "tools": tool_definitions() }))),
            "tools/call" => {
                let Some(name) = params.get("name").and_then(Value::as_str) else {
                    return Some(json_rpc_error(
                        req_id,
                        -32602,
                        "Invalid params: missing tool 'name'",
                    ));
                };
                let args = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                match self.call_tool(name, &args) {
                    Ok(content) => Some(json_rpc_ok(
                        req_id,
                        json!({
                            "content": content,
                            "isError": false
                        }),
                    )),
                    Err(ToolDispatchError::UnknownTool(msg)) => {
                        Some(json_rpc_error(req_id, -32602, &msg))
                    }
                    Err(ToolDispatchError::Execution(msg)) => Some(json_rpc_ok(
                        req_id,
                        json!({
                            "content": [{ "type": "text", "text": msg }],
                            "isError": true
                        }),
                    )),
                }
            }
            other => Some(json_rpc_error(
                req_id,
                -32601,
                &format!("Method not found: '{}'", other),
            )),
        }
    }

    fn call_tool(&mut self, name: &str, args: &Value) -> Result<Vec<Value>, ToolDispatchError> {
        match name {
            "sonhador_eval" => self.tool_eval(args).map_err(ToolDispatchError::Execution),
            "sonhador_inspect" => self.tool_inspect(args).map_err(ToolDispatchError::Execution),
            "sonhador_render" => self.tool_render(args).map_err(ToolDispatchError::Execution),
            "sonhador_animate" => self.tool_animate(args).map_err(ToolDispatchError::Execution),
            "sonhador_export" => self.tool_export(args).map_err(ToolDispatchError::Execution),
            "sonhador_tx" => self.tool_tx(args).map_err(ToolDispatchError::Execution),
            "sonhador_docs" => Ok(vec![json!({
                "type": "text",
                "text": dsl_cheat_sheet()
            })]),
            other => Err(ToolDispatchError::UnknownTool(format!(
                "Unknown tool '{}'",
                other
            ))),
        }
    }

    fn tool_eval(&mut self, args: &Value) -> Result<Vec<Value>, String> {
        let code = args
            .get("code")
            .and_then(Value::as_str)
            .ok_or_else(|| "Missing required argument 'code' (string)".to_string())?;
        let strict = args.get("strict").and_then(Value::as_bool).unwrap_or(false);
        let reset = args.get("reset").and_then(Value::as_bool).unwrap_or(false);

        let mut next_scene = if reset {
            Scene::new()
        } else {
            self.scene.clone()
        };

        // Automatic rollback: `self.scene` is only replaced if evaluation succeeds.
        let res = eval_into_scene(&mut next_scene, code, &EvalOptions { strict })?;
        self.scene = res.scene;

        let node_names: Vec<&str> = self.scene.nodes.iter().map(|n| n.name.as_str()).collect();
        let summary = json!({
            "delta_summary": res.delta_summary,
            "warnings": res.warnings,
            "duration": self.scene.duration,
            "fps": self.scene.fps,
            "node_count": self.scene.nodes.len(),
            "nodes": node_names,
            "tx_depth": self.tx_stack.len(),
        });

        Ok(vec![json!({
            "type": "text",
            "text": serde_json::to_string_pretty(&summary).unwrap_or_default()
        })])
    }

    fn tool_inspect(&self, args: &Value) -> Result<Vec<Value>, String> {
        let time = args.get("time").and_then(Value::as_f64).unwrap_or(0.0) as f32;
        let audit_anim = args
            .get("audit_animation")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let samples = args
            .get("samples")
            .and_then(Value::as_u64)
            .unwrap_or(16)
            .clamp(2, 256) as usize;

        let report = self.scene.inspect(time);
        let audit = if audit_anim {
            Some(self.scene.audit_animation(samples))
        } else {
            None
        };

        let payload = json!({
            "report": report,
            "audit": audit,
        });
        Ok(vec![json!({
            "type": "text",
            "text": serde_json::to_string_pretty(&payload).unwrap_or_default()
        })])
    }

    fn tool_render(&self, args: &Value) -> Result<Vec<Value>, String> {
        let mode = args
            .get("mode")
            .and_then(Value::as_str)
            .unwrap_or("frame");
        let time = args.get("time").and_then(Value::as_f64).unwrap_or(0.0) as f32;
        let width_opt = args.get("width").and_then(Value::as_u64);
        let height_opt = args.get("height").and_then(Value::as_u64);
        let width = width_opt.unwrap_or(640).clamp(16, 2048) as u32;
        let height = height_opt.unwrap_or(480).clamp(16, 2048) as u32;
        let frames = args
            .get("frames")
            .and_then(Value::as_u64)
            .unwrap_or(9)
            .clamp(1, 64) as usize;
        let cols = args
            .get("cols")
            .and_then(Value::as_u64)
            .unwrap_or(3)
            .clamp(1, 16) as usize;
        let out_path = args.get("out_path").and_then(Value::as_str);
        let inline_image = args
            .get("inline_image")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        let cfg = RenderConfig {
            width,
            height,
            ssaa: 1,
            shadows: true,
            ssao: true,
            wireframe: false,
        };

        let img = match mode {
            "frame" => render_frame(&self.scene, time, &cfg),
            "quad" => render_quad(&self.scene, time, &cfg),
            "storyboard" => {
                let tw = width_opt.unwrap_or(320).clamp(64, 1024) as u32;
                let th = height_opt.unwrap_or(240).clamp(64, 1024) as u32;
                render_storyboard(&self.scene, frames, cols, tw, th)
            }
            other => {
                return Err(format!(
                    "Invalid render mode '{}'. Expected 'frame', 'quad', or 'storyboard'.",
                    other
                ));
            }
        };

        if let Some(p) = out_path {
            img.save_png(Path::new(p))?;
        }

        let mut content = vec![json!({
            "type": "text",
            "text": serde_json::to_string_pretty(&json!({
                "mode": mode,
                "time": time,
                "width": img.width,
                "height": img.height,
                "out_path": out_path,
            })).unwrap_or_default()
        })];

        if inline_image {
            let png_bytes = img.encode_png_bytes()?;
            let b64 = base64_encode(&png_bytes);
            content.push(json!({
                "type": "image",
                "data": b64,
                "mimeType": "image/png"
            }));
        }

        Ok(content)
    }

    fn tool_animate(&self, args: &Value) -> Result<Vec<Value>, String> {
        let out_path = args
            .get("out_path")
            .and_then(Value::as_str)
            .ok_or_else(|| "Missing required argument 'out_path' (string)".to_string())?;
        let width = args
            .get("width")
            .and_then(Value::as_u64)
            .unwrap_or(640)
            .clamp(32, 2048) as u32;
        let height = args
            .get("height")
            .and_then(Value::as_u64)
            .unwrap_or(480)
            .clamp(32, 2048) as u32;
        let fps = args
            .get("fps")
            .and_then(Value::as_u64)
            .map(|v| v.clamp(1, 120) as u32);

        let cfg = RenderConfig {
            width,
            height,
            ssaa: 1,
            shadows: true,
            ssao: true,
            wireframe: false,
        };
        let total_frames = render_video_ffmpeg(&self.scene, Path::new(out_path), &cfg, fps)?;
        Ok(vec![json!({
            "type": "text",
            "text": serde_json::to_string_pretty(&json!({
                "out_path": out_path,
                "frames": total_frames,
                "width": width,
                "height": height,
                "fps": fps.unwrap_or(self.scene.fps),
            })).unwrap_or_default()
        })])
    }

    fn tool_export(&self, args: &Value) -> Result<Vec<Value>, String> {
        let out_path = args
            .get("out_path")
            .and_then(Value::as_str)
            .ok_or_else(|| "Missing required argument 'out_path' (string)".to_string())?;
        let time = args.get("time").and_then(Value::as_f64).unwrap_or(0.0) as f32;
        let path = Path::new(out_path);
        let fmt = args
            .get("format")
            .and_then(Value::as_str)
            .map(str::to_ascii_lowercase)
            .unwrap_or_else(|| {
                path.extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("glb")
                    .to_ascii_lowercase()
            });

        match fmt.as_str() {
            "glb" | "gltf" => export_glb(&self.scene, path)?,
            "obj" => export_obj(&self.scene, time, path)?,
            "stl" => export_stl(&self.scene, time, path)?,
            "svg" => export_svg_blueprint(&self.scene, time, path)?,
            other => {
                return Err(format!(
                    "Unsupported export format '{}'. Use glb, obj, stl, or svg.",
                    other
                ));
            }
        }

        Ok(vec![json!({
            "type": "text",
            "text": serde_json::to_string_pretty(&json!({
                "exported": out_path,
                "format": fmt,
                "time": time,
            })).unwrap_or_default()
        })])
    }

    fn tool_tx(&mut self, args: &Value) -> Result<Vec<Value>, String> {
        let action = args
            .get("action")
            .and_then(Value::as_str)
            .ok_or_else(|| "Missing required argument 'action'".to_string())?;
        match action {
            "begin" => {
                self.tx_stack.push(self.scene.clone());
                Ok(vec![json!({
                    "type": "text",
                    "text": format!("Transaction checkpoint pushed (depth={}).", self.tx_stack.len())
                })])
            }
            "commit" => {
                if self.tx_stack.pop().is_none() {
                    return Err("No active transaction checkpoint to commit.".to_string());
                }
                Ok(vec![json!({
                    "type": "text",
                    "text": format!("Transaction committed (remaining depth={}).", self.tx_stack.len())
                })])
            }
            "rollback" => {
                let prev = self
                    .tx_stack
                    .pop()
                    .ok_or_else(|| "No active transaction checkpoint to roll back.".to_string())?;
                self.scene = prev;
                Ok(vec![json!({
                    "type": "text",
                    "text": format!(
                        "Rolled back to checkpoint (nodes={}, remaining depth={}).",
                        self.scene.nodes.len(),
                        self.tx_stack.len()
                    )
                })])
            }
            "reset" => {
                self.tx_stack.clear();
                self.scene = Scene::new();
                Ok(vec![json!({
                    "type": "text",
                    "text": "Scene and transaction stack reset to empty studio state."
                })])
            }
            other => Err(format!(
                "Unknown transaction action '{}'. Expected begin, commit, rollback, or reset.",
                other
            )),
        }
    }
}

enum ToolDispatchError {
    UnknownTool(String),
    Execution(String),
}

/// Runs the native MCP JSON-RPC 2.0 server over `stdin`/`stdout` (logs to `stderr`).
pub fn run_mcp_server() -> Result<(), String> {
    eprintln!(
        "Sonhador MCP server v{} ready (protocol {})",
        env!("CARGO_PKG_VERSION"),
        PROTOCOL_VERSION
    );
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let mut session = McpSession::new();

    for line_res in stdin.lock().lines() {
        let line = line_res.map_err(|e| format!("Failed reading stdin: {}", e))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err_resp = json_rpc_error(Value::Null, -32700, &format!("Parse error: {}", e));
                write_json_line(&mut out, &err_resp)?;
                continue;
            }
        };

        if let Some(resp) = session.handle_request(&req) {
            write_json_line(&mut out, &resp)?;
        }
    }
    Ok(())
}

fn write_json_line(out: &mut impl Write, val: &Value) -> Result<(), String> {
    let s = serde_json::to_string(val).map_err(|e| format!("JSON serialize error: {}", e))?;
    out.write_all(s.as_bytes())
        .map_err(|e| format!("Failed writing stdout: {}", e))?;
    out.write_all(b"\n")
        .map_err(|e| format!("Failed writing newline to stdout: {}", e))?;
    out.flush()
        .map_err(|e| format!("Failed flushing stdout: {}", e))?;
    Ok(())
}

fn json_rpc_ok(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    })
}

fn json_rpc_error(id: Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    })
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "sonhador_eval",
            "description": "Evaluates Sonhador-Pipe (.sonh) 3D modeling and animation code into the active stateful scene. Automatically rolls back on syntax/strict errors.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "code": { "type": "string", "description": "Sonhador-Pipe DSL script to evaluate." },
                    "strict": { "type": "boolean", "description": "Reject non-manifold or open meshes if true." },
                    "reset": { "type": "boolean", "description": "Reset the scene before evaluating if true." }
                },
                "required": ["code"]
            }
        },
        {
            "name": "sonhador_inspect",
            "description": "Inspects scene geometry (watertight status, manifold edges, volumes, bounding boxes, assembly contact graph) and optionally audits animation frames for collisions, floor penetrations, and teleport jumps.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "time": { "type": "number", "description": "Evaluation timestamp in seconds (default 0.0)." },
                    "audit_animation": { "type": "boolean", "description": "Run temporal animation audit across the scene duration." },
                    "samples": { "type": "integer", "description": "Number of time samples for temporal audit (default 16)." }
                }
            }
        },
        {
            "name": "sonhador_render",
            "description": "Renders a CPU PBR PNG image (single frame, 4-view studio quad, or animation storyboard grid) and returns it inline as a base64 PNG image so multimodal agents can inspect the result visually.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "mode": { "type": "string", "enum": ["frame", "quad", "storyboard"], "description": "Render mode (default 'frame')." },
                    "time": { "type": "number", "description": "Timestamp in seconds for frame/quad modes (default 0.0)." },
                    "width": { "type": "integer", "description": "Output image width (or tile width for storyboard)." },
                    "height": { "type": "integer", "description": "Output image height (or tile height for storyboard)." },
                    "frames": { "type": "integer", "description": "Frame count for storyboard mode (default 9)." },
                    "cols": { "type": "integer", "description": "Column count for storyboard mode (default 3)." },
                    "out_path": { "type": "string", "description": "Optional file path to save the rendered PNG." },
                    "inline_image": { "type": "boolean", "description": "Return base64-encoded PNG image block in response (default true)." }
                }
            }
        },
        {
            "name": "sonhador_animate",
            "description": "Renders the full animated scene timeline to MP4, WebM, or GIF video via FFmpeg.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "out_path": { "type": "string", "description": "Destination video file path (.mp4, .webm, or .gif)." },
                    "width": { "type": "integer", "description": "Video width in pixels (default 640)." },
                    "height": { "type": "integer", "description": "Video height in pixels (default 480)." },
                    "fps": { "type": "integer", "description": "Override frames per second." }
                },
                "required": ["out_path"]
            }
        },
        {
            "name": "sonhador_export",
            "description": "Exports the active 3D scene to animated GLB/glTF, OBJ, STL, or a 2D SVG technical blueprint.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "out_path": { "type": "string", "description": "Destination file path." },
                    "format": { "type": "string", "enum": ["glb", "obj", "stl", "svg"], "description": "Export format (inferred from out_path extension if omitted)." },
                    "time": { "type": "number", "description": "Timestamp in seconds for static exports (obj/stl/svg)." }
                },
                "required": ["out_path"]
            }
        },
        {
            "name": "sonhador_tx",
            "description": "Manages transactional scene checkpoints so AI agents can experiment safely and roll back changes.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["begin", "commit", "rollback", "reset"] }
                },
                "required": ["action"]
            }
        },
        {
            "name": "sonhador_docs",
            "description": "Returns the complete Sonhador-Pipe DSL cheat sheet (primitives, modifiers, keyframes, IK rigging, physics, particles, camera, lights).",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        }
    ])
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(((input.len() + 2) / 3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(triple & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_initialize_and_notifications() {
        let mut session = McpSession::new();
        let init_req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2024-11-05" }
        });
        let resp = session.handle_request(&init_req).expect("expected response");
        assert_eq!(resp["id"], 1);
        assert_eq!(resp["result"]["protocolVersion"], "2024-11-05");
        assert_eq!(resp["result"]["serverInfo"]["name"], "sonhador");
        assert!(resp["result"]["capabilities"]["tools"].is_object());

        let notif = json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        });
        assert!(session.handle_request(&notif).is_none());

        let ping = json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" });
        let ping_resp = session.handle_request(&ping).expect("expected pong");
        assert_eq!(ping_resp["id"], 2);
        assert!(ping_resp["result"].is_object());
    }

    #[test]
    fn mcp_tools_list_contains_all_seven_tools() {
        let mut session = McpSession::new();
        let req = json!({ "jsonrpc": "2.0", "id": 10, "method": "tools/list" });
        let resp = session.handle_request(&req).unwrap();
        let tools = resp["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 7);
        let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
        for expected in [
            "sonhador_eval",
            "sonhador_inspect",
            "sonhador_render",
            "sonhador_animate",
            "sonhador_export",
            "sonhador_tx",
            "sonhador_docs",
        ] {
            assert!(names.contains(&expected), "missing tool {}", expected);
        }
    }

    #[test]
    fn mcp_tx_and_docs_tools() {
        let mut session = McpSession::new();

        // sonhador_docs
        let docs_resp = session
            .handle_request(&json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": { "name": "sonhador_docs", "arguments": {} }
            }))
            .unwrap();
        assert_eq!(docs_resp["result"]["isError"], false);
        let docs_text = docs_resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(!docs_text.is_empty());

        // sonhador_tx begin -> mutate -> rollback -> reset
        let begin_resp = session
            .handle_request(&json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": { "name": "sonhador_tx", "arguments": { "action": "begin" } }
            }))
            .unwrap();
        assert_eq!(begin_resp["result"]["isError"], false);

        session.scene.duration = 9.5;
        let rb_resp = session
            .handle_request(&json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": { "name": "sonhador_tx", "arguments": { "action": "rollback" } }
            }))
            .unwrap();
        assert_eq!(rb_resp["result"]["isError"], false);
        assert!((session.scene.duration - 4.0).abs() < 1e-5);

        // Rollback on empty stack returns tool error
        let empty_rb = session
            .handle_request(&json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": { "name": "sonhador_tx", "arguments": { "action": "rollback" } }
            }))
            .unwrap();
        assert_eq!(empty_rb["result"]["isError"], true);

        // Reset works cleanly
        let reset_resp = session
            .handle_request(&json!({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": { "name": "sonhador_tx", "arguments": { "action": "reset" } }
            }))
            .unwrap();
        assert_eq!(reset_resp["result"]["isError"], false);
    }

    #[test]
    fn base64_rfc4648_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foob"), "Zm9vYg==");
        assert_eq!(base64_encode(b"fooba"), "Zm9vYmE=");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn mcp_eval_inspect_and_render_inline_image() {
        let mut session = McpSession::new();

        // 1. Evaluate valid geometry
        let eval_ok = session
            .handle_request(&json!({
                "jsonrpc": "2.0",
                "id": 20,
                "method": "tools/call",
                "params": {
                    "name": "sonhador_eval",
                    "arguments": { "code": "cube1 = box(1, 1, 1)", "strict": true }
                }
            }))
            .unwrap();
        assert_eq!(eval_ok["result"]["isError"], false);
        assert_eq!(session.scene().nodes.len(), 1);

        // 2. Syntax error rolls back without losing cube1
        let eval_err = session
            .handle_request(&json!({
                "jsonrpc": "2.0",
                "id": 21,
                "method": "tools/call",
                "params": {
                    "name": "sonhador_eval",
                    "arguments": { "code": "cube2 = unknown_prim(1, 2, 3)" }
                }
            }))
            .unwrap();
        assert_eq!(eval_err["result"]["isError"], true);
        assert_eq!(session.scene().nodes.len(), 1);
        assert_eq!(session.scene().nodes[0].name, "cube1");

        // 3. Inspect scene
        let inspect_resp = session
            .handle_request(&json!({
                "jsonrpc": "2.0",
                "id": 22,
                "method": "tools/call",
                "params": {
                    "name": "sonhador_inspect",
                    "arguments": { "time": 0.0, "audit_animation": true, "samples": 4 }
                }
            }))
            .unwrap();
        assert_eq!(inspect_resp["result"]["isError"], false);
        let inspect_text = inspect_resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(inspect_text.contains("\"all_watertight\": true"));

        // 4. Render frame with inline base64 PNG image
        let render_resp = session
            .handle_request(&json!({
                "jsonrpc": "2.0",
                "id": 23,
                "method": "tools/call",
                "params": {
                    "name": "sonhador_render",
                    "arguments": { "mode": "frame", "width": 64, "height": 48, "inline_image": true }
                }
            }))
            .unwrap();
        assert_eq!(render_resp["result"]["isError"], false);
        let content = render_resp["result"]["content"].as_array().unwrap();
        assert_eq!(content.len(), 2);
        assert_eq!(content[1]["type"], "image");
        assert_eq!(content[1]["mimeType"], "image/png");
        let b64 = content[1]["data"].as_str().unwrap();
        // PNG header bytes [137, 80, 78, 71, ...] start with "iVBORw0KGgo" in base64
        assert!(b64.starts_with("iVBORw0KGgo"));
    }
}
