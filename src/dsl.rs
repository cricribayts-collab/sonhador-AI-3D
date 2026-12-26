use crate::math::{Easing, Transform};
use crate::mesh::{Material, Mesh, MorphTarget, ProceduralPattern};
use crate::modifiers::{self, AlignMode, Side};
use crate::primitives;
use crate::scene::{
    Armature, AudioSource, AudioTrack, Bone, IkConstraint, Keyframe, Light, LightKind, LoopMode,
    MotionModifier, NodeAnimation, ParticleEmitter, ParticleKind, Scene, SceneNode,
};
use glam::{Mat4, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

// ============================================================================
// Public API
// ============================================================================

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EvalOptions {
    pub strict: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalResult {
    pub scene: Scene,
    pub warnings: Vec<String>,
    pub delta_summary: String,
}

pub fn eval_script(source: &str, opts: &EvalOptions) -> Result<EvalResult, String> {
    let mut scene = Scene::new();
    eval_into_scene(&mut scene, source, opts)
}

pub fn eval_into_scene(
    scene: &mut Scene,
    source: &str,
    opts: &EvalOptions,
) -> Result<EvalResult, String> {
    let snapshot = scene.clone();
    let prev_node_names: HashSet<String> = snapshot.nodes.iter().map(|n| n.name.clone()).collect();
    let prev_tris: usize = snapshot
        .nodes
        .iter()
        .filter_map(|n| n.mesh.as_ref())
        .map(|m| m.indices.len())
        .sum();

    let tokens = match tokenize(source) {
        Ok(t) => t,
        Err(e) => return Err(e),
    };

    let mut ctx = EvalContext {
        parser: Parser::new(tokens),
        scene,
        warnings: Vec::new(),
        modified_nodes: Vec::new(),
        modified_set: HashSet::new(),
        open_plane_nodes: HashSet::new(),
        replaced_default_lights: false,
        started_with_default_lights: is_default_studio_lights(&snapshot.lights),
    };

    if let Err(err) = ctx.run() {
        *ctx.scene = snapshot;
        return Err(err);
    }

    // Check strict topology invariants on newly created or modified nodes.
    let mut strict_errors = Vec::new();
    for node_name in &ctx.modified_nodes {
        let Some(node) = ctx.scene.get_node(node_name) else {
            continue;
        };
        let Some(mesh) = &node.mesh else {
            continue;
        };
        if ctx.open_plane_nodes.contains(node_name) {
            continue;
        }
        let stats = mesh.analyze();
        if stats.non_manifold_edges > 0 || !stats.watertight {
            let msg = format!(
                "Node '{}' topology check failed: watertight={}, boundary_edges={}, non_manifold_edges={}, tris={}",
                node_name,
                stats.watertight,
                stats.boundary_edges,
                stats.non_manifold_edges,
                stats.triangles
            );
            if opts.strict {
                strict_errors.push(msg);
            } else {
                ctx.warnings.push(msg);
            }
        }
    }

    if !strict_errors.is_empty() {
        let warnings = strict_errors.join("; ");
        *ctx.scene = snapshot;
        return Err(format!("Strict validation failed (rolled back): {warnings}"));
    }

    let delta_summary = build_delta_summary(
        ctx.scene,
        &prev_node_names,
        prev_tris,
        &ctx.modified_nodes,
        &ctx.open_plane_nodes,
    );

    Ok(EvalResult {
        scene: ctx.scene.clone(),
        warnings: ctx.warnings,
        delta_summary,
    })
}

pub fn dsl_cheat_sheet() -> &'static str {
    r#"SONHADOR-PIPE DSL (compact reference)
Comments: # or //   Statements separated by newline or ';'   Arithmetic: + - * /   Time: 1.5s or 1.5
Scene:    scene duration=4.0 fps=24 bg=(0.05,0.07,0.11) floor=true
          fog_color=(r,g,b) fog_start=10 fog_end=0 bloom=0 bloom_threshold=1.0
          exposure=1.0 ambient=(r,g,b) ambient_intensity=0.35
Modeling: name = <prim_or_node> | <mod> | ...   (multi-line pipes allowed with leading/trailing '|')
  Prims:  box(w,h,d) sphere(r,segs?) cyl(r,h,segs?) cone(r1,r2,h,segs?) torus(R,r,segs?,tube?)
          capsule(r,h,segs?) plane(w,d,segs?) prism(sides,r,h) pyramid(w,d,h)
          lathe([(r,y),...],segs?) extrude([(x,y),...],depth) loft([(y,rx,rz),...],segs?)
          sweep([(x,y,z),...],r,steps?,segs?,closed?) text3d("TXT",size?,depth?)
          voxels(size=0.1,jitter=0.03) {
            palette { r=(0.9,0.2,0.1) g=(0.2,0.8,0.2) }   # or: color k=(r,g,b)
            fill (x0,y0,z0)..(x1,y1,z1) r [hollow=true]
            clear (x0,y0,z0)..(x1,y1,z1)
            set (x,y,z) g                                # '_' or none removes voxel
            slice z=0 at=(0,0) [ "rr..", "..gg" ]        # '.'/space skip, '_' clear; also y=N, x=N
          }
  Xform:  move(x,y,z) rot(rx,ry,rz) scale(s|sx,sy,sz) center() ground() align(axis,min|center|max,v)
          on(t,gap?) under(t,gap?) left_of(t,gap?) right_of(t,gap?) front_of(t,gap?) behind(t,gap?)
  Geo:    bevel(amt,sel?) shell(t) subdiv(lvl) smooth(iters?,fac?) mirror(axis?,merge?)
          pattern_linear(n,dx,dy,dz) pattern_radial(n,r,axis?)
          twist(deg,axis?) bend(deg,axis?) taper(fac,axis?) wave(amp,freq,phase?,axis?)
          noise(amp,freq,seed?) inflate(amt)
  CSG:    union(mesh) cut(mesh,at=(x,y,z)|[(x,y,z),...]) intersect(mesh)
  Look:   mat(name?,color=(r,g,b),metallic=0..1,roughness=0..1,emissive=(r,g,b),opacity=0..1,
              pattern="solid|checker|stripes|grid|noise|brick|cobblestone",color2=(r,g,b),scale=4,
              voxel_seam=true|false)
  Other:  morph("name",mesh_or_pipe) hidden() visible(bool)   (use 'self' inside morph for base mesh)
Graph:    parent(child,parent|none)  pivot(node,x,y,z)  delete(node)
Anim:     anim target [loop=once|loop|pingpong|true|false] {
            0.0s -> pos=(x,y,z) rot=(rx,ry,rz) scale=(sx,sy,sz) color=(r,g,b) emissive=(r,g,b)
                    opacity=1.0 visible=true <morph>=0.5 ease=linear|step|ease_in|ease_out|ease_in_out|spring|bounce|elastic|cubic(x1,y1,x2,y2)
          }  (target: node, bone, or arm.bone)
Motion:   spin(node,axis=(0,1,0),speed=90)  orbit(node,center=(0,0,0),radius=3,speed=60,phase=0,axis=(0,1,0))
          oscillate(node,prop="pos",axis=(0,1,0),amp=0.3,freq=1,phase=0)
          follow_path(node,points=[...],duration=4,closed=false,orient=true)
          look_at(node,target)  bounce_physics(node,gravity=9.8,restitution=0.75,floor=0,vel=(0,0,0))
Rig/IK:   rig r { bone b parent=none|p pos=(x,y,z) rot=(rx,ry,rz) length=1.0; ik b target=node|(x,y,z) pole=(x,y,z) }
          bind(node,r)
FX/Cam:   particles name kind="sparks|fountain|snow|explosion|orbit_swarm|sparkle" origin=(x,y,z) count=40 size=0.04 speed=2 spread=0.5 gravity=3 lifetime=2 color=(r,g,b) emissive=(r,g,b)
          camera { pos=(...) target=(...) fov=42 roll=0 orbit=30 track=node; 0.0s -> pos=(...) target=(...) fov=45 roll=-4 ease=step|... }
          light name kind="directional|point|spot" pos=(...) dir=(...) color=(...) intensity=1.4 shadow=true
Audio:    audio name synth="dark_drone|rain|wind|footstep|heartbeat|horror_sting|monster_roar|gasp|whoosh|impact|chime|laser|beep|tone" at=0s duration=.. volume=1 pitch=1 pan=0 fade_in=0s fade_out=0s loop=false
          audio name file="path.mp3|wav" at=0s duration=.. volume=1 pan=0 fade_in=0s fade_out=0s loop=false
Strict:   EvalOptions{strict:true} rejects non-watertight/non-manifold meshes (plane exempt) and rolls back."#
}

// ============================================================================
// Delta Summary & Topology Helpers
// ============================================================================

fn is_default_studio_lights(lights: &[Light]) -> bool {
    if lights.len() != 3 {
        return false;
    }
    let approx3 = |a: [f32; 3], b: [f32; 3]| {
        (a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4 && (a[2] - b[2]).abs() < 1e-4
    };
    let approx_v = |a: Vec3, b: Vec3| a.distance(b) < 1e-4;
    let l0 = &lights[0];
    let l1 = &lights[1];
    let l2 = &lights[2];
    l0.name == "key"
        && l0.kind == LightKind::Directional
        && approx_v(l0.position, Vec3::new(6.0, 9.0, 6.0))
        && approx3(l0.color, [1.0, 0.95, 0.88])
        && (l0.intensity - 2.2).abs() < 1e-4
        && l0.pos_keys.is_empty()
        && l0.intensity_keys.is_empty()
        && l1.name == "fill"
        && l1.kind == LightKind::Directional
        && approx_v(l1.position, Vec3::new(-6.0, 4.0, 3.0))
        && approx3(l1.color, [0.65, 0.8, 1.0])
        && (l1.intensity - 0.75).abs() < 1e-4
        && l1.pos_keys.is_empty()
        && l1.intensity_keys.is_empty()
        && l2.name == "rim"
        && l2.kind == LightKind::Directional
        && approx_v(l2.position, Vec3::new(-2.0, 5.0, -7.0))
        && approx3(l2.color, [0.9, 0.92, 1.0])
        && (l2.intensity - 0.9).abs() < 1e-4
        && l2.pos_keys.is_empty()
        && l2.intensity_keys.is_empty()
}

fn is_anim_active(anim: &NodeAnimation) -> bool {
    !anim.pos.is_empty()
        || !anim.rot_deg.is_empty()
        || !anim.scale.is_empty()
        || !anim.color.is_empty()
        || !anim.emissive.is_empty()
        || !anim.opacity.is_empty()
        || !anim.visible_keys.is_empty()
        || !anim.morphs.is_empty()
        || !anim.modifiers.is_empty()
}

fn build_delta_summary(
    scene: &Scene,
    prev_node_names: &HashSet<String>,
    prev_tris: usize,
    modified_nodes: &[String],
    open_plane_nodes: &HashSet<String>,
) -> String {
    let curr_nodes = scene.nodes.len();
    let curr_tris: usize = scene
        .nodes
        .iter()
        .filter_map(|n| n.mesh.as_ref())
        .map(|m| m.indices.len())
        .sum();
    let node_delta = curr_nodes as isize - prev_node_names.len() as isize;
    let tri_delta = curr_tris as isize - prev_tris as isize;
    let updated_existing = modified_nodes
        .iter()
        .filter(|n| prev_node_names.contains(*n))
        .count();

    let mut open_count = 0usize;
    let mut mesh_node_count = 0usize;
    for node in &scene.nodes {
        let Some(mesh) = &node.mesh else {
            continue;
        };
        mesh_node_count += 1;
        if open_plane_nodes.contains(&node.name) {
            continue;
        }
        let stats = mesh.analyze();
        if !stats.watertight || stats.non_manifold_edges > 0 {
            open_count += 1;
        }
    }
    let wt_label = if mesh_node_count > 0 && open_count == 0 {
        "WT".to_string()
    } else if open_count > 0 {
        format!("OPEN({open_count})")
    } else {
        "OPEN".to_string()
    };

    let active_armatures: HashSet<&str> = scene
        .armatures
        .iter()
        .filter(|arm| !arm.ik_constraints.is_empty() || arm.bones.iter().any(|b| is_anim_active(&b.anim)))
        .map(|arm| arm.name.as_str())
        .collect();

    let animated_nodes = scene
        .nodes
        .iter()
        .filter(|n| {
            is_anim_active(&n.anim)
                || n.armature
                    .as_deref()
                    .map_or(false, |an| active_armatures.contains(an))
        })
        .count();

    let node_diff = if node_delta == 0 && updated_existing == 0 {
        String::new()
    } else if updated_existing > 0 {
        format!(" ({node_delta:+},~{updated_existing})")
    } else {
        format!(" ({node_delta:+})")
    };
    let tri_diff = if tri_delta == 0 {
        String::new()
    } else {
        format!(" ({tri_delta:+})")
    };

    format!(
        "nodes={curr_nodes}{node_diff} | tris={curr_tris}{tri_diff} | {wt_label} | anim={animated_nodes} | {:.1}s@{}fps",
        scene.duration, scene.fps
    )
}

// ============================================================================
// Lexer
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
enum TokKind {
    Ident(String),
    Num(f64),
    Time(f64),
    Str(String),
    Pipe,
    Eq,
    Arrow,
    Comma,
    Colon,
    Semi,
    Dot,
    DotDot,
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Plus,
    Minus,
    Star,
    Slash,
    Newline,
    Eof,
}

#[derive(Debug, Clone)]
struct Token {
    kind: TokKind,
    line: usize,
}

fn tokenize(src: &str) -> Result<Vec<Token>, String> {
    let mut chars = src.chars().peekable();
    let mut line = 1usize;
    let mut out = Vec::new();

    while let Some(&ch) = chars.peek() {
        match ch {
            ' ' | '\t' | '\r' => {
                chars.next();
            }
            '\n' => {
                chars.next();
                if out.last().map_or(false, |t: &Token| t.kind != TokKind::Newline) {
                    out.push(Token {
                        kind: TokKind::Newline,
                        line,
                    });
                }
                line += 1;
            }
            '#' => {
                while let Some(&c) = chars.peek() {
                    if c == '\n' {
                        break;
                    }
                    chars.next();
                }
            }
            '/' => {
                chars.next();
                if chars.peek() == Some(&'/') {
                    while let Some(&c) = chars.peek() {
                        if c == '\n' {
                            break;
                        }
                        chars.next();
                    }
                } else {
                    out.push(Token {
                        kind: TokKind::Slash,
                        line,
                    });
                }
            }
            '-' => {
                chars.next();
                if chars.peek() == Some(&'>') {
                    chars.next();
                    out.push(Token {
                        kind: TokKind::Arrow,
                        line,
                    });
                } else {
                    out.push(Token {
                        kind: TokKind::Minus,
                        line,
                    });
                }
            }
            '|' => {
                chars.next();
                out.push(Token { kind: TokKind::Pipe, line });
            }
            '=' => {
                chars.next();
                out.push(Token { kind: TokKind::Eq, line });
            }
            ',' => {
                chars.next();
                out.push(Token { kind: TokKind::Comma, line });
            }
            ':' => {
                chars.next();
                out.push(Token { kind: TokKind::Colon, line });
            }
            ';' => {
                chars.next();
                out.push(Token { kind: TokKind::Semi, line });
            }
            '.' => {
                // Support range operator '..' and leading-dot floats like '.5'.
                let mut look = chars.clone();
                look.next();
                if look.peek() == Some(&'.') {
                    chars.next();
                    chars.next();
                    out.push(Token {
                        kind: TokKind::DotDot,
                        line,
                    });
                } else if look.peek().map_or(false, |c| c.is_ascii_digit()) {
                    let (val, is_time) = lex_number(&mut chars, line)?;
                    out.push(Token {
                        kind: if is_time {
                            TokKind::Time(val)
                        } else {
                            TokKind::Num(val)
                        },
                        line,
                    });
                } else {
                    chars.next();
                    out.push(Token { kind: TokKind::Dot, line });
                }
            }
            '(' => {
                chars.next();
                out.push(Token { kind: TokKind::LParen, line });
            }
            ')' => {
                chars.next();
                out.push(Token { kind: TokKind::RParen, line });
            }
            '[' => {
                chars.next();
                out.push(Token { kind: TokKind::LBracket, line });
            }
            ']' => {
                chars.next();
                out.push(Token { kind: TokKind::RBracket, line });
            }
            '{' => {
                chars.next();
                out.push(Token { kind: TokKind::LBrace, line });
            }
            '}' => {
                chars.next();
                out.push(Token { kind: TokKind::RBrace, line });
            }
            '+' => {
                chars.next();
                out.push(Token { kind: TokKind::Plus, line });
            }
            '*' => {
                chars.next();
                out.push(Token { kind: TokKind::Star, line });
            }
            '"' | '\'' => {
                let quote = ch;
                let start_line = line;
                chars.next();
                let mut s = String::new();
                let mut closed = false;
                while let Some(c) = chars.next() {
                    if c == quote {
                        closed = true;
                        break;
                    } else if c == '\\' {
                        match chars.next() {
                            Some('n') => s.push('\n'),
                            Some('t') => s.push('\t'),
                            Some('r') => s.push('\r'),
                            Some('\\') => s.push('\\'),
                            Some('"') => s.push('"'),
                            Some('\'') => s.push('\''),
                            Some(other) => s.push(other),
                            None => {
                                return Err(format!("Line {start_line}: unterminated string escape"));
                            }
                        }
                    } else {
                        if c == '\n' {
                            line += 1;
                        }
                        s.push(c);
                    }
                }
                if !closed {
                    return Err(format!("Line {start_line}: unterminated string literal"));
                }
                out.push(Token {
                    kind: TokKind::Str(s),
                    line: start_line,
                });
            }
            c if c.is_ascii_digit() => {
                let (val, is_time) = lex_number(&mut chars, line)?;
                out.push(Token {
                    kind: if is_time {
                        TokKind::Time(val)
                    } else {
                        TokKind::Num(val)
                    },
                    line,
                });
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let mut id = String::new();
                while let Some(&c2) = chars.peek() {
                    if c2.is_ascii_alphanumeric() || c2 == '_' {
                        id.push(c2);
                        chars.next();
                    } else {
                        break;
                    }
                }
                out.push(Token {
                    kind: TokKind::Ident(id),
                    line,
                });
            }
            other => {
                return Err(format!("Line {line}: unexpected character '{other}'"));
            }
        }
    }

    out.push(Token {
        kind: TokKind::Eof,
        line,
    });
    Ok(out)
}

fn lex_number(
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
    line: usize,
) -> Result<(f64, bool), String> {
    let mut s = String::new();
    let mut seen_dot = false;
    while let Some(&c) = chars.peek() {
        if c.is_ascii_digit() {
            s.push(c);
            chars.next();
        } else if c == '.' && !seen_dot {
            seen_dot = true;
            s.push(c);
            chars.next();
        } else {
            break;
        }
    }
    if matches!(chars.peek(), Some('e' | 'E')) {
        let mut look = chars.clone();
        look.next();
        if matches!(look.peek(), Some('+' | '-' | '0'..='9')) {
            s.push(chars.next().unwrap());
            if matches!(chars.peek(), Some('+' | '-')) {
                s.push(chars.next().unwrap());
            }
            while let Some(&c) = chars.peek() {
                if c.is_ascii_digit() {
                    s.push(c);
                    chars.next();
                } else {
                    break;
                }
            }
        }
    }
    let val = s
        .parse::<f64>()
        .map_err(|_| format!("Line {line}: invalid number '{s}'"))?;

    let mut is_time = false;
    if chars.peek() == Some(&'s') {
        let mut look = chars.clone();
        look.next();
        let next_is_ident = look
            .peek()
            .map_or(false, |c| c.is_ascii_alphanumeric() || *c == '_');
        if !next_is_ident {
            chars.next();
            is_time = true;
        }
    }
    Ok((val, is_time))
}

// ============================================================================
// AST & Recursive Descent Parser
// ============================================================================

#[derive(Debug, Clone)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Debug, Clone)]
struct CallArgs {
    pos: Vec<Expr>,
    kw: Vec<(String, Expr)>,
}

impl CallArgs {
    fn get_kw(&self, names: &[&str]) -> Option<&Expr> {
        for (k, v) in &self.kw {
            if names.iter().any(|n| k.eq_ignore_ascii_case(n)) {
                return Some(v);
            }
        }
        None
    }

    fn get(&self, idx: usize, names: &[&str]) -> Option<&Expr> {
        self.get_kw(names).or_else(|| self.pos.get(idx))
    }
}

#[derive(Debug, Clone)]
enum VoxelStmt {
    PaletteColor {
        key: String,
        color: [f32; 3],
    },
    Fill {
        a: (i32, i32, i32),
        b: (i32, i32, i32),
        key: String,
        hollow: bool,
        line: usize,
    },
    Clear {
        a: (i32, i32, i32),
        b: (i32, i32, i32),
    },
    Set {
        pos: (i32, i32, i32),
        key: String,
        line: usize,
    },
    Slice {
        axis: char,
        plane: i32,
        at: (i32, i32),
        rows: Vec<String>,
        line: usize,
    },
}

#[derive(Debug, Clone)]
enum Expr {
    Num(f64),
    Bool(bool),
    None,
    Str(String),
    Ident(String),
    Tuple(Vec<Expr>),
    List(Vec<Expr>),
    Neg(Box<Expr>),
    BinOp(BinOp, Box<Expr>, Box<Expr>),
    Call { name: String, args: CallArgs },
    Voxels {
        args: CallArgs,
        stmts: Vec<VoxelStmt>,
        line: usize,
    },
    Pipe(Vec<Expr>),
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> &Token {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| self.tokens.last().unwrap())
    }

    fn peek_offset(&self, offset: usize) -> &Token {
        self.tokens
            .get(self.pos + offset)
            .unwrap_or_else(|| self.tokens.last().unwrap())
    }

    fn line(&self) -> usize {
        self.peek().line
    }

    fn next(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn skip_separators(&mut self) {
        while matches!(self.peek().kind, TokKind::Newline | TokKind::Semi) {
            self.next();
        }
    }

    fn skip_newlines(&mut self) {
        while matches!(self.peek().kind, TokKind::Newline) {
            self.next();
        }
    }

    fn at_stmt_end(&self) -> bool {
        matches!(
            self.peek().kind,
            TokKind::Newline | TokKind::Semi | TokKind::RBrace | TokKind::Eof
        )
    }

    fn expect(&mut self, expected: TokKind, label: &str) -> Result<Token, String> {
        let tok = self.next();
        if tok.kind == expected {
            Ok(tok)
        } else {
            Err(format!(
                "Line {}: expected {label}, got {:?}",
                tok.line, tok.kind
            ))
        }
    }

    fn expect_ident(&mut self, label: &str) -> Result<(String, usize), String> {
        let tok = self.next();
        match tok.kind {
            TokKind::Ident(s) => Ok((s, tok.line)),
            other => Err(format!("Line {}: expected {label}, got {other:?}", tok.line)),
        }
    }

    fn expect_target_name(&mut self, label: &str) -> Result<(String, usize), String> {
        let (first, line) = self.expect_ident(label)?;
        if self.peek().kind == TokKind::Dot {
            self.next();
            let (second, _) = self.expect_ident("bone name after '.'")?;
            Ok((format!("{first}.{second}"), line))
        } else {
            Ok((first, line))
        }
    }

    fn parse_call_args(&mut self) -> Result<CallArgs, String> {
        self.expect(TokKind::LParen, "'('")?;
        let mut pos = Vec::new();
        let mut kw = Vec::new();
        self.skip_newlines();
        while self.peek().kind != TokKind::RParen {
            if self.peek().kind == TokKind::Eof {
                return Err(format!("Line {}: unclosed '(' in argument list", self.line()));
            }
            if let TokKind::Ident(_) = self.peek().kind {
                if self.peek_offset(1).kind == TokKind::Eq {
                    let (k, _) = self.expect_ident("keyword name")?;
                    self.next(); // '='
                    self.skip_newlines();
                    let v = self.parse_pipe_expr(true)?;
                    kw.push((k, v));
                } else {
                    pos.push(self.parse_pipe_expr(true)?);
                }
            } else {
                pos.push(self.parse_pipe_expr(true)?);
            }
            self.skip_newlines();
            if self.peek().kind == TokKind::Comma {
                self.next();
                self.skip_newlines();
            } else {
                break;
            }
        }
        self.skip_newlines();
        self.expect(TokKind::RParen, "')'")?;
        Ok(CallArgs { pos, kw })
    }

    fn parse_pipe_expr(&mut self, allow_multiline_pipe: bool) -> Result<Expr, String> {
        let first = self.parse_add_expr()?;
        let mut stages = vec![first];
        loop {
            if self.peek().kind == TokKind::Pipe {
                self.next();
                self.skip_newlines();
                stages.push(self.parse_add_expr()?);
                continue;
            }
            if allow_multiline_pipe && self.peek().kind == TokKind::Newline {
                let saved = self.pos;
                self.skip_newlines();
                if self.peek().kind == TokKind::Pipe {
                    self.next();
                    self.skip_newlines();
                    stages.push(self.parse_add_expr()?);
                    continue;
                }
                self.pos = saved;
            }
            break;
        }
        if stages.len() == 1 {
            Ok(stages.pop().unwrap())
        } else {
            Ok(Expr::Pipe(stages))
        }
    }

    fn parse_add_expr(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_mul_expr()?;
        loop {
            let op = match self.peek().kind {
                TokKind::Plus => BinOp::Add,
                TokKind::Minus => BinOp::Sub,
                _ => break,
            };
            self.next();
            let right = self.parse_mul_expr()?;
            left = Expr::BinOp(op, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_mul_expr(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_unary_expr()?;
        loop {
            let op = match self.peek().kind {
                TokKind::Star => BinOp::Mul,
                TokKind::Slash => BinOp::Div,
                _ => break,
            };
            self.next();
            let right = self.parse_unary_expr()?;
            left = Expr::BinOp(op, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_unary_expr(&mut self) -> Result<Expr, String> {
        match self.peek().kind {
            TokKind::Minus => {
                self.next();
                Ok(Expr::Neg(Box::new(self.parse_unary_expr()?)))
            }
            TokKind::Plus => {
                self.next();
                self.parse_unary_expr()
            }
            _ => self.parse_primary_expr(),
        }
    }

    fn parse_primary_expr(&mut self) -> Result<Expr, String> {
        let tok = self.peek().clone();
        match tok.kind {
            TokKind::Num(v) | TokKind::Time(v) => {
                self.next();
                Ok(Expr::Num(v))
            }
            TokKind::Str(s) => {
                self.next();
                Ok(Expr::Str(s))
            }
            TokKind::Ident(id) => {
                self.next();
                if id.eq_ignore_ascii_case("voxels") {
                    let args = if self.peek().kind == TokKind::LParen {
                        self.parse_call_args()?
                    } else {
                        CallArgs {
                            pos: Vec::new(),
                            kw: Vec::new(),
                        }
                    };
                    self.skip_newlines();
                    if self.peek().kind != TokKind::LBrace {
                        return Err(format!(
                            "Line {}: expected '{{' to open voxels block",
                            self.line()
                        ));
                    }
                    let stmts = self.parse_voxel_block(tok.line)?;
                    Ok(Expr::Voxels {
                        args,
                        stmts,
                        line: tok.line,
                    })
                } else if self.peek().kind == TokKind::LParen {
                    let args = self.parse_call_args()?;
                    Ok(Expr::Call { name: id, args })
                } else {
                    match id.to_ascii_lowercase().as_str() {
                        "true" => Ok(Expr::Bool(true)),
                        "false" => Ok(Expr::Bool(false)),
                        "none" | "null" => Ok(Expr::None),
                        _ => Ok(Expr::Ident(id)),
                    }
                }
            }
            TokKind::LParen => {
                self.next();
                self.skip_newlines();
                if self.peek().kind == TokKind::RParen {
                    self.next();
                    return Ok(Expr::Tuple(Vec::new()));
                }
                let first = self.parse_pipe_expr(true)?;
                self.skip_newlines();
                if self.peek().kind == TokKind::Comma {
                    let mut items = vec![first];
                    while self.peek().kind == TokKind::Comma {
                        self.next();
                        self.skip_newlines();
                        if self.peek().kind == TokKind::RParen {
                            break;
                        }
                        items.push(self.parse_pipe_expr(true)?);
                        self.skip_newlines();
                    }
                    self.expect(TokKind::RParen, "')'")?;
                    Ok(Expr::Tuple(items))
                } else {
                    self.expect(TokKind::RParen, "')'")?;
                    Ok(first)
                }
            }
            TokKind::LBracket => {
                self.next();
                self.skip_newlines();
                let mut items = Vec::new();
                while self.peek().kind != TokKind::RBracket {
                    if self.peek().kind == TokKind::Eof {
                        return Err(format!("Line {}: unclosed '['", self.line()));
                    }
                    items.push(self.parse_pipe_expr(true)?);
                    self.skip_newlines();
                    if self.peek().kind == TokKind::Comma {
                        self.next();
                        self.skip_newlines();
                    } else {
                        break;
                    }
                }
                self.skip_newlines();
                self.expect(TokKind::RBracket, "']'")?;
                Ok(Expr::List(items))
            }
            other => Err(format!(
                "Line {}: expected expression, got {other:?}",
                tok.line
            )),
        }
    }

    fn parse_kv_pairs_until_eol(&mut self) -> Result<Vec<(String, Expr)>, String> {
        let mut out = Vec::new();
        while !self.at_stmt_end() {
            let (k, kline) = self.expect_ident("property name")?;
            if self.peek().kind == TokKind::Eq {
                self.next();
                let v = self.parse_add_expr()?;
                out.push((k, v));
            } else {
                // Allow space-separated `scene duration 4.0` form.
                let v = self.parse_add_expr().map_err(|e| {
                    format!("Line {kline}: expected '=' or value after '{k}': {e}")
                })?;
                out.push((k, v));
            }
            if self.peek().kind == TokKind::Comma {
                self.next();
            }
        }
        Ok(out)
    }

    fn parse_time_value(&mut self) -> Result<(f32, usize), String> {
        let tok = self.peek().clone();
        match tok.kind {
            TokKind::Time(v) | TokKind::Num(v) => {
                self.next();
                Ok((v as f32, tok.line))
            }
            TokKind::Minus => {
                self.next();
                match self.next().kind {
                    TokKind::Time(v) | TokKind::Num(v) => Ok((-v as f32, tok.line)),
                    other => Err(format!("Line {}: expected number after '-', got {other:?}", tok.line)),
                }
            }
            other => Err(format!("Line {}: expected timestamp, got {other:?}", tok.line)),
        }
    }

    fn parse_voxel_key(&mut self, label: &str) -> Result<(String, usize), String> {
        let tok = self.next();
        match tok.kind {
            TokKind::Ident(s) | TokKind::Str(s) => Ok((s, tok.line)),
            TokKind::Num(n) => {
                if (n - n.round()).abs() < 1e-9 {
                    Ok((format!("{}", n.round() as i64), tok.line))
                } else {
                    Err(format!("Line {}: expected {label}, got float {n}", tok.line))
                }
            }
            TokKind::Plus => Ok(("+".to_string(), tok.line)),
            TokKind::Minus => Ok(("-".to_string(), tok.line)),
            TokKind::Star => Ok(("*".to_string(), tok.line)),
            TokKind::Slash => Ok(("/".to_string(), tok.line)),
            TokKind::Colon => Ok((":".to_string(), tok.line)),
            other => Err(format!("Line {}: expected {label}, got {other:?}", tok.line)),
        }
    }

    fn parse_ivec2(&mut self, ctx: &str) -> Result<(i32, i32), String> {
        let line = self.line();
        let e = self.parse_primary_expr()?;
        let v = expr_vec2(&e, line, ctx)?;
        Ok((v.x.round() as i32, v.y.round() as i32))
    }

    fn parse_ivec3(&mut self, ctx: &str) -> Result<(i32, i32, i32), String> {
        let line = self.line();
        let e = self.parse_primary_expr()?;
        let v = expr_vec3(&e, line, ctx)?;
        Ok((v.x.round() as i32, v.y.round() as i32, v.z.round() as i32))
    }

    fn parse_voxel_block(&mut self, open_line: usize) -> Result<Vec<VoxelStmt>, String> {
        self.expect(TokKind::LBrace, "'{'")?;
        let mut stmts = Vec::new();
        loop {
            self.skip_separators();
            if self.peek().kind == TokKind::RBrace {
                self.next();
                break;
            }
            if self.peek().kind == TokKind::Eof {
                return Err(format!("Line {open_line}: unclosed voxels block"));
            }
            let (kw, kl) = self.expect_ident("voxel statement (palette|color|fill|clear|set|slice)")?;
            match kw.to_ascii_lowercase().as_str() {
                "palette" => {
                    self.skip_newlines();
                    self.expect(TokKind::LBrace, "'{'")?;
                    loop {
                        while matches!(
                            self.peek().kind,
                            TokKind::Newline | TokKind::Semi | TokKind::Comma
                        ) {
                            self.next();
                        }
                        if self.peek().kind == TokKind::RBrace {
                            self.next();
                            break;
                        }
                        if self.peek().kind == TokKind::Eof {
                            return Err(format!("Line {kl}: unclosed palette block"));
                        }
                        let (key, el) = self.parse_voxel_key("palette key")?;
                        self.expect(TokKind::Eq, "'='")?;
                        let col_expr = self.parse_add_expr()?;
                        let color = expr_rgb(&col_expr, el, "palette color")?;
                        stmts.push(VoxelStmt::PaletteColor { key, color });
                    }
                }
                "color" => {
                    let (key, el) = self.parse_voxel_key("palette key")?;
                    if self.peek().kind == TokKind::Eq {
                        self.next();
                    }
                    let col_expr = self.parse_add_expr()?;
                    let color = expr_rgb(&col_expr, el, "voxel color")?;
                    stmts.push(VoxelStmt::PaletteColor { key, color });
                }
                "fill" => {
                    let a = self.parse_ivec3("fill start")?;
                    self.expect(TokKind::DotDot, "'..'")?;
                    let b = self.parse_ivec3("fill end")?;
                    let mut hollow = false;
                    if matches!(self.peek().kind, TokKind::Ident(ref s) if s.eq_ignore_ascii_case("hollow"))
                        && self.peek_offset(1).kind == TokKind::Eq
                    {
                        self.next();
                        self.next();
                        let he = self.parse_add_expr()?;
                        hollow = expr_bool(&he, kl, "fill hollow")?;
                    }
                    let (key, _) = self.parse_voxel_key("fill palette key")?;
                    while !self.at_stmt_end() {
                        match self.peek().kind.clone() {
                            TokKind::Ident(s) if s.eq_ignore_ascii_case("hollow") => {
                                self.next();
                                if self.peek().kind == TokKind::Eq {
                                    self.next();
                                    let he = self.parse_add_expr()?;
                                    hollow = expr_bool(&he, kl, "fill hollow")?;
                                } else {
                                    hollow = true;
                                }
                            }
                            TokKind::Comma => {
                                self.next();
                            }
                            other => {
                                return Err(format!(
                                    "Line {kl}: unexpected token {other:?} in fill statement"
                                ));
                            }
                        }
                    }
                    stmts.push(VoxelStmt::Fill {
                        a,
                        b,
                        key,
                        hollow,
                        line: kl,
                    });
                }
                "clear" => {
                    let a = self.parse_ivec3("clear start")?;
                    self.expect(TokKind::DotDot, "'..'")?;
                    let b = self.parse_ivec3("clear end")?;
                    stmts.push(VoxelStmt::Clear { a, b });
                }
                "set" => {
                    let pos = self.parse_ivec3("set position")?;
                    let (key, _) = self.parse_voxel_key("set palette key")?;
                    stmts.push(VoxelStmt::Set { pos, key, line: kl });
                }
                "slice" => {
                    let (axis_id, _) = self.expect_ident("slice axis (x, y, or z)")?;
                    let axis = match axis_id.to_ascii_lowercase().as_str() {
                        "x" => 'x',
                        "y" => 'y',
                        "z" => 'z',
                        other => {
                            return Err(format!(
                                "Line {kl}: invalid slice axis '{other}' (expected x, y, or z)"
                            ));
                        }
                    };
                    self.expect(TokKind::Eq, "'='")?;
                    let plane_expr = self.parse_add_expr()?;
                    let plane = expr_i32(&plane_expr, kl, "slice plane")?;
                    let mut at = (0i32, 0i32);
                    if matches!(self.peek().kind, TokKind::Ident(ref s) if s.eq_ignore_ascii_case("at"))
                    {
                        self.next();
                        if self.peek().kind == TokKind::Eq {
                            self.next();
                        }
                        at = self.parse_ivec2("slice at")?;
                    }
                    self.skip_newlines();
                    self.expect(TokKind::LBracket, "'['")?;
                    let mut rows = Vec::new();
                    loop {
                        self.skip_newlines();
                        if self.peek().kind == TokKind::RBracket {
                            self.next();
                            break;
                        }
                        if self.peek().kind == TokKind::Eof {
                            return Err(format!("Line {kl}: unclosed '[' in slice"));
                        }
                        let tok = self.next();
                        match tok.kind {
                            TokKind::Str(s) => rows.push(s),
                            other => {
                                return Err(format!(
                                    "Line {}: expected row string in slice, got {other:?}",
                                    tok.line
                                ));
                            }
                        }
                        self.skip_newlines();
                        if self.peek().kind == TokKind::Comma {
                            self.next();
                        }
                    }
                    stmts.push(VoxelStmt::Slice {
                        axis,
                        plane,
                        at,
                        rows,
                        line: kl,
                    });
                }
                other => {
                    return Err(format!(
                        "Line {kl}: unknown voxel statement '{other}' (expected palette|color|fill|clear|set|slice)"
                    ));
                }
            }
        }
        Ok(stmts)
    }
}

// ============================================================================
// Expression Conversion Helpers
// ============================================================================

fn expr_f32(expr: &Expr, line: usize, ctx: &str) -> Result<f32, String> {
    match expr {
        Expr::Num(n) => Ok(*n as f32),
        Expr::Neg(inner) => Ok(-expr_f32(inner, line, ctx)?),
        Expr::BinOp(op, a, b) => {
            let l = expr_f32(a, line, ctx)?;
            let r = expr_f32(b, line, ctx)?;
            match op {
                BinOp::Add => Ok(l + r),
                BinOp::Sub => Ok(l - r),
                BinOp::Mul => Ok(l * r),
                BinOp::Div => {
                    if r.abs() < 1e-12 {
                        Err(format!("Line {line}: division by zero in {ctx}"))
                    } else {
                        Ok(l / r)
                    }
                }
            }
        }
        _ => Err(format!("Line {line}: expected number for {ctx}, got {expr:?}")),
    }
}

fn expr_i32(expr: &Expr, line: usize, ctx: &str) -> Result<i32, String> {
    Ok(expr_f32(expr, line, ctx)?.round() as i32)
}

fn expr_u32(expr: &Expr, line: usize, ctx: &str) -> Result<u32, String> {
    let v = expr_f32(expr, line, ctx)?;
    if v < 0.0 {
        return Err(format!("Line {line}: expected non-negative integer for {ctx}, got {v}"));
    }
    Ok(v.round() as u32)
}

fn expr_bool(expr: &Expr, line: usize, ctx: &str) -> Result<bool, String> {
    match expr {
        Expr::Bool(b) => Ok(*b),
        Expr::Num(n) => Ok(*n != 0.0),
        Expr::Str(s) | Expr::Ident(s) => match s.to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => Ok(true),
            "false" | "0" | "no" | "off" => Ok(false),
            _ => Err(format!("Line {line}: expected boolean for {ctx}, got '{s}'")),
        },
        _ => Err(format!("Line {line}: expected boolean for {ctx}, got {expr:?}")),
    }
}

fn expr_str(expr: &Expr, line: usize, ctx: &str) -> Result<String, String> {
    match expr {
        Expr::Str(s) | Expr::Ident(s) => Ok(s.clone()),
        Expr::Bool(b) => Ok(b.to_string()),
        Expr::None => Ok("none".to_string()),
        _ => Err(format!("Line {line}: expected string/identifier for {ctx}, got {expr:?}")),
    }
}

fn expr_opt_name(expr: &Expr, line: usize, ctx: &str) -> Result<Option<String>, String> {
    match expr {
        Expr::None => Ok(None),
        Expr::Str(s) | Expr::Ident(s) => {
            if matches!(s.to_ascii_lowercase().as_str(), "none" | "null") {
                Ok(None)
            } else {
                Ok(Some(s.clone()))
            }
        }
        _ => Err(format!("Line {line}: expected name or none for {ctx}, got {expr:?}")),
    }
}

fn expr_vec2(expr: &Expr, line: usize, ctx: &str) -> Result<Vec2, String> {
    match expr {
        Expr::Tuple(items) | Expr::List(items) if items.len() == 2 => Ok(Vec2::new(
            expr_f32(&items[0], line, ctx)?,
            expr_f32(&items[1], line, ctx)?,
        )),
        _ => Err(format!("Line {line}: expected 2-tuple (x, y) for {ctx}")),
    }
}

fn expr_vec3(expr: &Expr, line: usize, ctx: &str) -> Result<Vec3, String> {
    match expr {
        Expr::Tuple(items) | Expr::List(items) if items.len() == 3 => Ok(Vec3::new(
            expr_f32(&items[0], line, ctx)?,
            expr_f32(&items[1], line, ctx)?,
            expr_f32(&items[2], line, ctx)?,
        )),
        Expr::Neg(inner) => Ok(-expr_vec3(inner, line, ctx)?),
        _ => Err(format!("Line {line}: expected 3-tuple (x, y, z) for {ctx}")),
    }
}

fn expr_rgb(expr: &Expr, line: usize, ctx: &str) -> Result<[f32; 3], String> {
    let v = expr_vec3(expr, line, ctx)?;
    Ok([v.x, v.y, v.z])
}

fn expr_axis(expr: &Expr, line: usize, ctx: &str) -> Result<usize, String> {
    match expr {
        Expr::Num(_) | Expr::Neg(_) => {
            let n = expr_f32(expr, line, ctx)?.round() as i32;
            match n {
                0..=2 => Ok(n as usize),
                _ => Err(format!("Line {line}: axis must be 0, 1, 2 or x/y/z in {ctx}, got {n}")),
            }
        }
        Expr::Str(s) | Expr::Ident(s) => match s.to_ascii_lowercase().as_str() {
            "x" | "0" => Ok(0),
            "y" | "1" => Ok(1),
            "z" | "2" => Ok(2),
            other => Err(format!("Line {line}: invalid axis '{other}' in {ctx}")),
        },
        _ => Err(format!("Line {line}: invalid axis expression in {ctx}")),
    }
}

fn expr_scale_vec(args: &CallArgs, line: usize, ctx: &str) -> Result<Vec3, String> {
    if let Some(v) = args.get_kw(&["v", "vec", "scale"]) {
        if matches!(v, Expr::Tuple(_) | Expr::List(_)) {
            return expr_vec3(v, line, ctx);
        }
        return Ok(Vec3::splat(expr_f32(v, line, ctx)?));
    }
    match args.pos.len() {
        1 => match &args.pos[0] {
            Expr::Tuple(_) | Expr::List(_) => expr_vec3(&args.pos[0], line, ctx),
            other => Ok(Vec3::splat(expr_f32(other, line, ctx)?)),
        },
        3 => Ok(Vec3::new(
            expr_f32(&args.pos[0], line, ctx)?,
            expr_f32(&args.pos[1], line, ctx)?,
            expr_f32(&args.pos[2], line, ctx)?,
        )),
        _ => {
            let sx = match args.get_kw(&["x", "sx"]) {
                Some(e) => expr_f32(e, line, ctx)?,
                None => 1.0,
            };
            let sy = match args.get_kw(&["y", "sy"]) {
                Some(e) => expr_f32(e, line, ctx)?,
                None => 1.0,
            };
            let sz = match args.get_kw(&["z", "sz"]) {
                Some(e) => expr_f32(e, line, ctx)?,
                None => 1.0,
            };
            if args.kw.is_empty() {
                Err(format!(
                    "Line {line}: {ctx} expects 1 uniform value, 3 values (sx,sy,sz), or a 3-tuple"
                ))
            } else {
                Ok(Vec3::new(sx, sy, sz))
            }
        }
    }
}

fn expr_vec3_args(args: &CallArgs, line: usize, ctx: &str) -> Result<Vec3, String> {
    if args.pos.len() == 1 && matches!(args.pos[0], Expr::Tuple(_) | Expr::List(_)) {
        return expr_vec3(&args.pos[0], line, ctx);
    }
    let x = match args.get(0, &["x", "dx", "rx"]) {
        Some(e) => expr_f32(e, line, ctx)?,
        None => 0.0,
    };
    let y = match args.get(1, &["y", "dy", "ry"]) {
        Some(e) => expr_f32(e, line, ctx)?,
        None => 0.0,
    };
    let z = match args.get(2, &["z", "dz", "rz"]) {
        Some(e) => expr_f32(e, line, ctx)?,
        None => 0.0,
    };
    Ok(Vec3::new(x, y, z))
}

fn expr_easing(expr: &Expr, line: usize) -> Result<Easing, String> {
    match expr {
        Expr::Str(s) | Expr::Ident(s) => Easing::from_name(s)
            .ok_or_else(|| format!("Line {line}: unknown easing '{s}'")),
        Expr::Call { name, args } => match name.to_ascii_lowercase().as_str() {
            "cubic" | "cubic_bezier" | "bezier" => {
                if args.pos.len() != 4 {
                    return Err(format!(
                        "Line {line}: cubic() requires 4 arguments (x1, y1, x2, y2)"
                    ));
                }
                Ok(Easing::CubicBezier(
                    expr_f32(&args.pos[0], line, "cubic x1")?,
                    expr_f32(&args.pos[1], line, "cubic y1")?,
                    expr_f32(&args.pos[2], line, "cubic x2")?,
                    expr_f32(&args.pos[3], line, "cubic y2")?,
                ))
            }
            other => Err(format!("Line {line}: unknown easing function '{other}'")),
        },
        _ => Err(format!("Line {line}: invalid easing expression")),
    }
}

fn expr_loop_mode(expr: &Expr, line: usize) -> Result<LoopMode, String> {
    match expr {
        Expr::Bool(true) => Ok(LoopMode::Loop),
        Expr::Bool(false) => Ok(LoopMode::Once),
        Expr::Str(s) | Expr::Ident(s) => match s.to_ascii_lowercase().as_str() {
            "loop" | "true" | "repeat" => Ok(LoopMode::Loop),
            "once" | "false" | "clamp" => Ok(LoopMode::Once),
            "pingpong" | "ping_pong" | "yoyo" | "mirror" => Ok(LoopMode::PingPong),
            other => Err(format!(
                "Line {line}: unknown loop mode '{other}' (expected once|loop|pingpong|true|false)"
            )),
        },
        _ => Err(format!("Line {line}: invalid loop mode")),
    }
}

fn expr_point_list_3(expr: &Expr, line: usize, ctx: &str) -> Result<Vec<Vec3>, String> {
    match expr {
        Expr::List(items) => items
            .iter()
            .map(|item| expr_vec3(item, line, ctx))
            .collect(),
        Expr::Tuple(items) if items.len() == 3 && !matches!(items[0], Expr::Tuple(_) | Expr::List(_)) => {
            Ok(vec![expr_vec3(expr, line, ctx)?])
        }
        _ => Err(format!("Line {line}: expected point or list of (x,y,z) points for {ctx}")),
    }
}

fn expr_point_list_2(expr: &Expr, line: usize, ctx: &str) -> Result<Vec<Vec2>, String> {
    match expr {
        Expr::List(items) => items
            .iter()
            .map(|item| expr_vec2(item, line, ctx))
            .collect(),
        _ => Err(format!("Line {line}: expected list of (x,y) points for {ctx}")),
    }
}

fn expr_tuple3_list(expr: &Expr, line: usize, ctx: &str) -> Result<Vec<(f32, f32, f32)>, String> {
    match expr {
        Expr::List(items) => items
            .iter()
            .map(|item| {
                let v = expr_vec3(item, line, ctx)?;
                Ok((v.x, v.y, v.z))
            })
            .collect(),
        _ => Err(format!("Line {line}: expected list of (y,rx,rz) tuples for {ctx}")),
    }
}

fn make_pyramid_mesh(w: f32, d: f32, h: f32) -> Mesh {
    let mut m = Mesh::new();
    let hx = w * 0.5;
    let hz = d * 0.5;
    let hy = h * 0.5;
    let p0 = Vec3::new(-hx, -hy, hz);
    let p1 = Vec3::new(hx, -hy, hz);
    let p2 = Vec3::new(hx, -hy, -hz);
    let p3 = Vec3::new(-hx, -hy, -hz);
    let apex = Vec3::new(0.0, hy, 0.0);

    let push_face = |mesh: &mut Mesh, a: Vec3, b: Vec3, c: Vec3| {
        let n = (b - a).cross(c - a).normalize_or_zero();
        let i0 = mesh.push_vertex(a, n, Vec2::new(0.0, 0.0));
        let i1 = mesh.push_vertex(b, n, Vec2::new(1.0, 0.0));
        let i2 = mesh.push_vertex(c, n, Vec2::new(0.5, 1.0));
        mesh.push_tri(i0, i1, i2);
    };

    push_face(&mut m, p0, p1, apex); // +Z
    push_face(&mut m, p1, p2, apex); // +X
    push_face(&mut m, p2, p3, apex); // -Z
    push_face(&mut m, p3, p0, apex); // -X
    push_face(&mut m, p0, p3, p2); // -Y
    push_face(&mut m, p0, p2, p1); // -Y
    m.ensure_box_uvs();
    m
}

// ============================================================================
// Evaluator
// ============================================================================

struct MeshVal {
    mesh: Mesh,
    visible: bool,
    is_plane: bool,
}

struct EvalContext<'a> {
    parser: Parser,
    scene: &'a mut Scene,
    warnings: Vec<String>,
    modified_nodes: Vec<String>,
    modified_set: HashSet<String>,
    open_plane_nodes: HashSet<String>,
    replaced_default_lights: bool,
    started_with_default_lights: bool,
}

impl<'a> EvalContext<'a> {
    fn mark_modified(&mut self, name: &str, is_plane: bool) {
        if self.modified_set.insert(name.to_string()) {
            self.modified_nodes.push(name.to_string());
        }
        if is_plane {
            self.open_plane_nodes.insert(name.to_string());
        } else {
            self.open_plane_nodes.remove(name);
        }
    }

    fn run(&mut self) -> Result<(), String> {
        loop {
            self.parser.skip_separators();
            if self.parser.peek().kind == TokKind::Eof {
                break;
            }
            self.eval_statement()?;
        }
        Ok(())
    }

    fn eval_statement(&mut self) -> Result<(), String> {
        let (kw, line) = match self.parser.peek().kind.clone() {
            TokKind::Ident(id) => (id, self.parser.line()),
            other => {
                return Err(format!(
                    "Line {}: expected statement keyword or node name, got {other:?}",
                    self.parser.line()
                ));
            }
        };

        // Assignment: `name = <mesh_pipe>`
        if self.parser.peek_offset(1).kind == TokKind::Eq {
            let (name, nline) = self.parser.expect_ident("node name")?;
            self.parser.next(); // '='
            self.parser.skip_newlines();
            let expr = self.parser.parse_pipe_expr(true)?;
            let val = self.eval_mesh_expr(&expr, nline, None)?;
            self.scene.upsert_node(SceneNode {
                name: name.clone(),
                parent: None,
                transform: Transform::default(),
                mesh: Some(val.mesh),
                armature: None,
                anim: NodeAnimation::default(),
                visible: val.visible,
            });
            self.mark_modified(&name, val.is_plane);
            return Ok(());
        }

        match kw.to_ascii_lowercase().as_str() {
            "scene" => self.eval_scene_header(),
            "anim" => self.eval_anim_block(),
            "rig" => self.eval_rig_block(),
            "camera" => self.eval_camera_block(),
            "light" => self.eval_light_stmt(),
            "particles" => self.eval_particles_stmt(),
            "audio" => self.eval_audio_stmt(),
            "parent" | "pivot" | "delete" | "remove" | "bind" | "spin" | "orbit"
            | "oscillate" | "follow_path" | "look_at" | "bounce_physics" => {
                self.parser.next(); // keyword
                let args = self.parser.parse_call_args()?;
                self.eval_builtin_stmt(&kw.to_ascii_lowercase(), &args, line)
            }
            other => Err(format!(
                "Line {line}: unknown statement '{other}' (use 'name = ...' for modeling)"
            )),
        }
    }

    fn eval_scene_header(&mut self) -> Result<(), String> {
        let (_, line) = self.parser.expect_ident("scene")?;
        if self.parser.peek().kind == TokKind::LBrace {
            self.parser.next();
            loop {
                self.parser.skip_separators();
                if self.parser.peek().kind == TokKind::RBrace {
                    self.parser.next();
                    break;
                }
                if self.parser.peek().kind == TokKind::Eof {
                    return Err(format!("Line {line}: unclosed 'scene {{' block"));
                }
                let pairs = self.parser.parse_kv_pairs_until_eol()?;
                self.apply_scene_kv(&pairs, self.parser.line())?;
            }
        } else {
            let pairs = self.parser.parse_kv_pairs_until_eol()?;
            self.apply_scene_kv(&pairs, line)?;
        }
        Ok(())
    }

    fn apply_scene_kv(&mut self, pairs: &[(String, Expr)], line: usize) -> Result<(), String> {
        for (k, v) in pairs {
            match k.to_ascii_lowercase().as_str() {
                "duration" | "dur" => {
                    self.scene.duration = expr_f32(v, line, "scene duration")?.max(0.0);
                }
                "fps" => {
                    self.scene.fps = expr_u32(v, line, "scene fps")?.max(1);
                }
                "bg" | "background" => {
                    self.scene.background = expr_rgb(v, line, "scene bg")?;
                }
                "floor" | "show_floor" => {
                    self.scene.show_floor = expr_bool(v, line, "scene floor")?;
                }
                "fog_color" | "fog" => {
                    self.scene.fog_color = expr_rgb(v, line, "scene fog_color")?;
                }
                "fog_start" => {
                    self.scene.fog_start = expr_f32(v, line, "scene fog_start")?;
                }
                "fog_end" => {
                    self.scene.fog_end = expr_f32(v, line, "scene fog_end")?;
                }
                "bloom" | "bloom_strength" => {
                    self.scene.bloom_strength = expr_f32(v, line, "scene bloom")?.max(0.0);
                }
                "bloom_threshold" => {
                    self.scene.bloom_threshold =
                        expr_f32(v, line, "scene bloom_threshold")?.max(0.0);
                }
                "exposure" => {
                    self.scene.exposure = expr_f32(v, line, "scene exposure")?.max(0.01);
                }
                "ambient" | "ambient_color" => {
                    self.scene.ambient_color = expr_rgb(v, line, "scene ambient")?;
                }
                "ambient_intensity" => {
                    self.scene.ambient_intensity =
                        expr_f32(v, line, "scene ambient_intensity")?.max(0.0);
                }
                other => {
                    return Err(format!("Line {line}: unknown scene property '{other}'"));
                }
            }
        }
        Ok(())
    }

    fn eval_builtin_stmt(&mut self, name: &str, args: &CallArgs, line: usize) -> Result<(), String> {
        match name {
            "parent" => {
                let child = expr_str(
                    args.get(0, &["child", "node"])
                        .ok_or_else(|| format!("Line {line}: parent() requires child name"))?,
                    line,
                    "parent child",
                )?;
                let parent_opt = expr_opt_name(
                    args.get(1, &["parent", "to"])
                        .ok_or_else(|| format!("Line {line}: parent() requires parent name or none"))?,
                    line,
                    "parent target",
                )?;
                if self.scene.get_node(&child).is_none() {
                    return Err(format!("Line {line}: parent() unknown child node '{child}'"));
                }
                if let Some(ref p) = parent_opt {
                    if self.scene.get_node(p).is_none() {
                        return Err(format!("Line {line}: parent() unknown parent node '{p}'"));
                    }
                    if p == &child || self.would_create_cycle(&child, p) {
                        return Err(format!(
                            "Line {line}: parent({child}, {p}) would create a hierarchy cycle"
                        ));
                    }
                }
                self.scene.get_node_mut(&child).unwrap().parent = parent_opt;
                Ok(())
            }
            "pivot" => {
                let node_name = expr_str(
                    args.get(0, &["node", "name"])
                        .ok_or_else(|| format!("Line {line}: pivot() requires node name"))?,
                    line,
                    "pivot node",
                )?;
                let piv = if args.pos.len() == 2 && matches!(args.pos[1], Expr::Tuple(_) | Expr::List(_))
                {
                    expr_vec3(&args.pos[1], line, "pivot point")?
                } else if let Some(p_expr) = args.get_kw(&["pos", "pivot", "point"]) {
                    expr_vec3(p_expr, line, "pivot point")?
                } else {
                    Vec3::new(
                        expr_f32(
                            args.get(1, &["x"])
                                .ok_or_else(|| format!("Line {line}: pivot() requires x"))?,
                            line,
                            "pivot x",
                        )?,
                        expr_f32(
                            args.get(2, &["y"])
                                .ok_or_else(|| format!("Line {line}: pivot() requires y"))?,
                            line,
                            "pivot y",
                        )?,
                        expr_f32(
                            args.get(3, &["z"])
                                .ok_or_else(|| format!("Line {line}: pivot() requires z"))?,
                            line,
                            "pivot z",
                        )?,
                    )
                };
                let node = self
                    .scene
                    .get_node_mut(&node_name)
                    .ok_or_else(|| format!("Line {line}: pivot() unknown node '{node_name}'"))?;
                node.transform.pivot = piv;
                Ok(())
            }
            "delete" | "remove" => {
                let node_name = expr_str(
                    args.get(0, &["node", "name"])
                        .ok_or_else(|| format!("Line {line}: {name}() requires node name"))?,
                    line,
                    "delete node",
                )?;
                let before = self.scene.nodes.len();
                self.scene.nodes.retain(|n| n.name != node_name);
                if self.scene.nodes.len() == before {
                    self.warnings
                        .push(format!("Line {line}: {name}('{node_name}') found no matching node"));
                } else {
                    for n in &mut self.scene.nodes {
                        if n.parent.as_deref() == Some(node_name.as_str()) {
                            n.parent = None;
                        }
                    }
                    self.open_plane_nodes.remove(&node_name);
                    self.modified_nodes.retain(|n| n != &node_name);
                    self.modified_set.remove(&node_name);
                }
                Ok(())
            }
            "bind" => {
                let mesh_node = expr_str(
                    args.get(0, &["node", "mesh"])
                        .ok_or_else(|| format!("Line {line}: bind() requires node name"))?,
                    line,
                    "bind node",
                )?;
                let rig_name = expr_str(
                    args.get(1, &["rig", "armature"])
                        .ok_or_else(|| format!("Line {line}: bind() requires rig name"))?,
                    line,
                    "bind rig",
                )?;
                if self.scene.get_node(&mesh_node).is_none() {
                    return Err(format!("Line {line}: bind() unknown node '{mesh_node}'"));
                }
                if !self.scene.armatures.iter().any(|a| a.name == rig_name) {
                    return Err(format!("Line {line}: bind() unknown rig '{rig_name}'"));
                }
                self.scene.auto_skin_node(&mesh_node, &rig_name);
                Ok(())
            }
            "spin" => {
                let target = expr_str(
                    args.get(0, &["node", "target"])
                        .ok_or_else(|| format!("Line {line}: spin() requires node name"))?,
                    line,
                    "spin node",
                )?;
                let axis = match args.get_kw(&["axis"]) {
                    Some(e) => expr_vec3(e, line, "spin axis")?,
                    None => Vec3::Y,
                };
                let speed = match args.get_kw(&["speed", "deg_per_sec"]) {
                    Some(e) => expr_f32(e, line, "spin speed")?,
                    None => match args.pos.get(1) {
                        Some(e) if matches!(e, Expr::Tuple(_) | Expr::List(_)) => match args.pos.get(2)
                        {
                            Some(s) => expr_f32(s, line, "spin speed")?,
                            None => 90.0,
                        },
                        Some(s) => expr_f32(s, line, "spin speed")?,
                        None => 90.0,
                    },
                };
                let axis = if args.get_kw(&["axis"]).is_none()
                    && args
                        .pos
                        .get(1)
                        .map_or(false, |e| matches!(e, Expr::Tuple(_) | Expr::List(_)))
                {
                    expr_vec3(&args.pos[1], line, "spin axis")?
                } else {
                    axis
                };
                let anim = self.find_anim_mut(&target, line)?;
                anim.modifiers.push(MotionModifier::Spin {
                    axis,
                    deg_per_sec: speed,
                });
                Ok(())
            }
            "orbit" => {
                let target = expr_str(
                    args.get(0, &["node", "target"])
                        .ok_or_else(|| format!("Line {line}: orbit() requires node name"))?,
                    line,
                    "orbit node",
                )?;
                let center = match args.get(1, &["center"]) {
                    Some(e) if matches!(e, Expr::Tuple(_) | Expr::List(_)) => {
                        expr_vec3(e, line, "orbit center")?
                    }
                    _ => Vec3::ZERO,
                };
                let radius = match args.get(2, &["radius", "r"]) {
                    Some(e) => expr_f32(e, line, "orbit radius")?,
                    None => 3.0,
                };
                let speed = match args.get(3, &["speed", "deg_per_sec"]) {
                    Some(e) => expr_f32(e, line, "orbit speed")?,
                    None => 60.0,
                };
                let phase = match args.get(4, &["phase", "phase_deg"]) {
                    Some(e) => expr_f32(e, line, "orbit phase")?,
                    None => 0.0,
                };
                let axis = match args.get(5, &["axis"]) {
                    Some(e) => expr_vec3(e, line, "orbit axis")?,
                    None => Vec3::Y,
                };
                let anim = self.find_anim_mut(&target, line)?;
                anim.modifiers.push(MotionModifier::Orbit {
                    center,
                    radius,
                    deg_per_sec: speed,
                    phase_deg: phase,
                    axis,
                });
                Ok(())
            }
            "oscillate" => {
                let target = expr_str(
                    args.get(0, &["node", "target"])
                        .ok_or_else(|| format!("Line {line}: oscillate() requires node name"))?,
                    line,
                    "oscillate node",
                )?;
                let prop = match args.get(1, &["prop", "property"]) {
                    Some(e) => expr_str(e, line, "oscillate prop")?,
                    None => "pos".to_string(),
                };
                let axis = match args.get(2, &["axis"]) {
                    Some(e) => expr_vec3(e, line, "oscillate axis")?,
                    None => Vec3::Y,
                };
                let amp = match args.get(3, &["amp", "amplitude"]) {
                    Some(e) => expr_f32(e, line, "oscillate amp")?,
                    None => 0.3,
                };
                let freq = match args.get(4, &["freq", "freq_hz"]) {
                    Some(e) => expr_f32(e, line, "oscillate freq")?,
                    None => 1.0,
                };
                let phase = match args.get(5, &["phase", "phase_deg"]) {
                    Some(e) => expr_f32(e, line, "oscillate phase")?,
                    None => 0.0,
                };
                let anim = self.find_anim_mut(&target, line)?;
                anim.modifiers.push(MotionModifier::Oscillate {
                    prop,
                    axis,
                    amplitude: amp,
                    freq_hz: freq,
                    phase_deg: phase,
                });
                Ok(())
            }
            "follow_path" => {
                let target = expr_str(
                    args.get(0, &["node", "target"])
                        .ok_or_else(|| format!("Line {line}: follow_path() requires node name"))?,
                    line,
                    "follow_path node",
                )?;
                let points = expr_point_list_3(
                    args.get(1, &["points", "path"])
                        .ok_or_else(|| format!("Line {line}: follow_path() requires points=[...]"))?,
                    line,
                    "follow_path points",
                )?;
                let duration = match args.get(2, &["duration", "dur"]) {
                    Some(e) => expr_f32(e, line, "follow_path duration")?,
                    None => self.scene.duration.max(0.1),
                };
                let closed = match args.get(3, &["closed"]) {
                    Some(e) => expr_bool(e, line, "follow_path closed")?,
                    None => false,
                };
                let orient = match args.get(4, &["orient"]) {
                    Some(e) => expr_bool(e, line, "follow_path orient")?,
                    None => true,
                };
                let anim = self.find_anim_mut(&target, line)?;
                anim.modifiers.push(MotionModifier::FollowPath {
                    points,
                    duration,
                    closed,
                    orient,
                });
                Ok(())
            }
            "look_at" => {
                let node_name = expr_str(
                    args.get(0, &["node", "name"])
                        .ok_or_else(|| format!("Line {line}: look_at() requires node name"))?,
                    line,
                    "look_at node",
                )?;
                let target = expr_str(
                    args.get(1, &["target", "at"])
                        .ok_or_else(|| format!("Line {line}: look_at() requires target node"))?,
                    line,
                    "look_at target",
                )?;
                let anim = self.find_anim_mut(&node_name, line)?;
                anim.modifiers.push(MotionModifier::LookAt { target });
                Ok(())
            }
            "bounce_physics" => {
                let node_name = expr_str(
                    args.get(0, &["node", "name"])
                        .ok_or_else(|| format!("Line {line}: bounce_physics() requires node name"))?,
                    line,
                    "bounce_physics node",
                )?;
                let gravity = match args.get(1, &["gravity", "g"]) {
                    Some(e) => expr_f32(e, line, "bounce_physics gravity")?,
                    None => 9.8,
                };
                let restitution = match args.get(2, &["restitution", "bounce"]) {
                    Some(e) => expr_f32(e, line, "bounce_physics restitution")?,
                    None => 0.75,
                };
                let floor_y = match args.get(3, &["floor", "floor_y"]) {
                    Some(e) => expr_f32(e, line, "bounce_physics floor")?,
                    None => 0.0,
                };
                let initial_vel = match args.get(4, &["vel", "initial_vel"]) {
                    Some(e) => expr_vec3(e, line, "bounce_physics vel")?,
                    None => Vec3::ZERO,
                };
                let anim = self.find_anim_mut(&node_name, line)?;
                anim.modifiers.push(MotionModifier::BouncePhysics {
                    gravity,
                    restitution,
                    floor_y,
                    initial_vel,
                });
                Ok(())
            }
            other => Err(format!("Line {line}: unknown statement '{other}'")),
        }
    }

    fn eval_anim_block(&mut self) -> Result<(), String> {
        let (_, line) = self.parser.expect_ident("anim")?;
        let (target, _) = self.parser.expect_target_name("animation target")?;
        let mut loop_mode: Option<LoopMode> = None;
        while self.parser.peek().kind != TokKind::LBrace {
            if matches!(self.parser.peek().kind, TokKind::Eof | TokKind::Newline) {
                return Err(format!("Line {line}: expected '{{' to open anim block for '{target}'"));
            }
            let (k, kl) = self.parser.expect_ident("anim option")?;
            self.parser.expect(TokKind::Eq, "'='")?;
            let v = self.parser.parse_add_expr()?;
            match k.to_ascii_lowercase().as_str() {
                "loop" | "mode" => loop_mode = Some(expr_loop_mode(&v, kl)?),
                other => return Err(format!("Line {kl}: unknown anim option '{other}'")),
            }
        }
        self.parser.expect(TokKind::LBrace, "'{'")?;

        let mut pos_keys = Vec::new();
        let mut rot_keys = Vec::new();
        let mut scale_keys = Vec::new();
        let mut color_keys = Vec::new();
        let mut emissive_keys = Vec::new();
        let mut opacity_keys = Vec::new();
        let mut visible_keys = Vec::new();
        let mut morph_keys: HashMap<String, Vec<Keyframe<f32>>> = HashMap::new();

        loop {
            self.parser.skip_separators();
            if self.parser.peek().kind == TokKind::RBrace {
                self.parser.next();
                break;
            }
            if self.parser.peek().kind == TokKind::Eof {
                return Err(format!("Line {line}: unclosed anim block for '{target}'"));
            }
            let (time, kl) = self.parser.parse_time_value()?;
            self.parser.expect(TokKind::Arrow, "'->'")?;
            let pairs = self.parser.parse_kv_pairs_until_eol()?;

            let mut easing = Easing::EaseInOut;
            for (k, v) in &pairs {
                if k.eq_ignore_ascii_case("ease") || k.eq_ignore_ascii_case("easing") {
                    easing = expr_easing(v, kl)?;
                }
            }

            for (k, v) in &pairs {
                match k.to_ascii_lowercase().as_str() {
                    "ease" | "easing" => {}
                    "pos" | "position" => pos_keys.push(Keyframe {
                        time,
                        value: expr_vec3(v, kl, "anim pos")?,
                        easing,
                    }),
                    "rot" | "rotation" | "rot_deg" => rot_keys.push(Keyframe {
                        time,
                        value: expr_vec3(v, kl, "anim rot")?,
                        easing,
                    }),
                    "scale" => {
                        let s = if matches!(v, Expr::Tuple(_) | Expr::List(_)) {
                            expr_vec3(v, kl, "anim scale")?
                        } else {
                            Vec3::splat(expr_f32(v, kl, "anim scale")?)
                        };
                        scale_keys.push(Keyframe {
                            time,
                            value: s,
                            easing,
                        });
                    }
                    "color" => color_keys.push(Keyframe {
                        time,
                        value: expr_rgb(v, kl, "anim color")?,
                        easing,
                    }),
                    "emissive" | "glow" => emissive_keys.push(Keyframe {
                        time,
                        value: expr_rgb(v, kl, "anim emissive")?,
                        easing,
                    }),
                    "opacity" | "alpha" => opacity_keys.push(Keyframe {
                        time,
                        value: expr_f32(v, kl, "anim opacity")?,
                        easing,
                    }),
                    "visible" | "vis" => {
                        let vis = if expr_bool(v, kl, "anim visible")? {
                            1.0
                        } else {
                            0.0
                        };
                        visible_keys.push(Keyframe {
                            time,
                            value: vis,
                            easing,
                        });
                    }
                    _ => {
                        let w = expr_f32(v, kl, &format!("morph '{k}'"))?;
                        morph_keys.entry(k.clone()).or_default().push(Keyframe {
                            time,
                            value: w,
                            easing,
                        });
                    }
                }
            }
        }

        let sort_keys = |v: &mut Vec<Keyframe<Vec3>>| v.sort_by(|a, b| a.time.total_cmp(&b.time));
        let sort_rgb = |v: &mut Vec<Keyframe<[f32; 3]>>| v.sort_by(|a, b| a.time.total_cmp(&b.time));
        let sort_f = |v: &mut Vec<Keyframe<f32>>| v.sort_by(|a, b| a.time.total_cmp(&b.time));

        let anim = self.find_anim_mut(&target, line)?;
        if let Some(lm) = loop_mode {
            anim.loop_mode = lm;
        }
        if !pos_keys.is_empty() {
            sort_keys(&mut pos_keys);
            anim.pos = pos_keys;
        }
        if !rot_keys.is_empty() {
            sort_keys(&mut rot_keys);
            anim.rot_deg = rot_keys;
        }
        if !scale_keys.is_empty() {
            sort_keys(&mut scale_keys);
            anim.scale = scale_keys;
        }
        if !color_keys.is_empty() {
            sort_rgb(&mut color_keys);
            anim.color = color_keys;
        }
        if !emissive_keys.is_empty() {
            sort_rgb(&mut emissive_keys);
            anim.emissive = emissive_keys;
        }
        if !opacity_keys.is_empty() {
            sort_f(&mut opacity_keys);
            anim.opacity = opacity_keys;
        }
        if !visible_keys.is_empty() {
            sort_f(&mut visible_keys);
            anim.visible_keys = visible_keys;
        }
        for (mname, mut keys) in morph_keys {
            sort_f(&mut keys);
            anim.morphs.insert(mname, keys);
        }
        Ok(())
    }

    fn eval_rig_block(&mut self) -> Result<(), String> {
        let (_, line) = self.parser.expect_ident("rig")?;
        let (rig_name, _) = self.parser.expect_ident("rig name")?;
        self.parser.skip_newlines();
        self.parser.expect(TokKind::LBrace, "'{'")?;

        let mut arm = Armature {
            name: rig_name.clone(),
            bones: Vec::new(),
            ik_constraints: Vec::new(),
        };

        loop {
            self.parser.skip_separators();
            if self.parser.peek().kind == TokKind::RBrace {
                self.parser.next();
                break;
            }
            if self.parser.peek().kind == TokKind::Eof {
                return Err(format!("Line {line}: unclosed rig block '{rig_name}'"));
            }
            let (kind, kl) = self.parser.expect_ident("bone or ik")?;
            match kind.to_ascii_lowercase().as_str() {
                "bone" => {
                    let (bname, _) = self.parser.expect_ident("bone name")?;
                    let pairs = self.parser.parse_kv_pairs_until_eol()?;
                    let mut parent = None;
                    let mut rest_pos = Vec3::ZERO;
                    let mut rest_rot_deg = Vec3::ZERO;
                    let mut length = 1.0_f32;
                    for (k, v) in &pairs {
                        match k.to_ascii_lowercase().as_str() {
                            "parent" => parent = expr_opt_name(v, kl, "bone parent")?,
                            "pos" | "position" => rest_pos = expr_vec3(v, kl, "bone pos")?,
                            "rot" | "rotation" | "rot_deg" => {
                                rest_rot_deg = expr_vec3(v, kl, "bone rot")?
                            }
                            "length" | "len" => length = expr_f32(v, kl, "bone length")?,
                            other => {
                                return Err(format!("Line {kl}: unknown bone property '{other}'"));
                            }
                        }
                    }
                    arm.bones.push(Bone {
                        name: bname,
                        parent,
                        rest_pos,
                        rest_rot_deg,
                        length,
                        anim: NodeAnimation::default(),
                    });
                }
                "ik" => {
                    let (end_bone, _) = self.parser.expect_ident("ik end bone")?;
                    let pairs = self.parser.parse_kv_pairs_until_eol()?;
                    let mut target_node = None;
                    let mut target_pos = Vec3::ZERO;
                    let mut pole = Vec3::Z;
                    for (k, v) in &pairs {
                        match k.to_ascii_lowercase().as_str() {
                            "target" => match v {
                                Expr::Tuple(_) | Expr::List(_) => {
                                    target_pos = expr_vec3(v, kl, "ik target")?;
                                    target_node = None;
                                }
                                _ => {
                                    target_node = expr_opt_name(v, kl, "ik target")?;
                                }
                            },
                            "pole" => pole = expr_vec3(v, kl, "ik pole")?,
                            other => {
                                return Err(format!("Line {kl}: unknown ik property '{other}'"));
                            }
                        }
                    }
                    arm.ik_constraints.push(IkConstraint {
                        end_bone,
                        target_node,
                        target_pos,
                        target_track: Vec::new(),
                        pole,
                    });
                }
                other => {
                    return Err(format!(
                        "Line {kl}: expected 'bone' or 'ik' inside rig block, got '{other}'"
                    ));
                }
            }
        }

        if let Some(existing) = self.scene.armatures.iter_mut().find(|a| a.name == rig_name) {
            *existing = arm;
        } else {
            self.scene.armatures.push(arm);
        }
        Ok(())
    }

    fn eval_camera_block(&mut self) -> Result<(), String> {
        let (_, line) = self.parser.expect_ident("camera")?;
        self.parser.skip_newlines();
        self.parser.expect(TokKind::LBrace, "'{'")?;

        let mut pos_keys = Vec::new();
        let mut target_keys = Vec::new();
        let mut fov_keys = Vec::new();
        let mut roll_keys = Vec::new();

        loop {
            self.parser.skip_separators();
            if self.parser.peek().kind == TokKind::RBrace {
                self.parser.next();
                break;
            }
            if self.parser.peek().kind == TokKind::Eof {
                return Err(format!("Line {line}: unclosed camera block"));
            }
            let is_keyframe = matches!(
                self.parser.peek().kind,
                TokKind::Time(_) | TokKind::Num(_) | TokKind::Minus
            );
            if is_keyframe {
                let (time, kl) = self.parser.parse_time_value()?;
                self.parser.expect(TokKind::Arrow, "'->'")?;
                let pairs = self.parser.parse_kv_pairs_until_eol()?;
                let mut easing = Easing::EaseInOut;
                for (k, v) in &pairs {
                    if k.eq_ignore_ascii_case("ease") || k.eq_ignore_ascii_case("easing") {
                        easing = expr_easing(v, kl)?;
                    }
                }
                for (k, v) in &pairs {
                    match k.to_ascii_lowercase().as_str() {
                        "ease" | "easing" => {}
                        "pos" | "position" => pos_keys.push(Keyframe {
                            time,
                            value: expr_vec3(v, kl, "camera pos")?,
                            easing,
                        }),
                        "target" | "look_at" => target_keys.push(Keyframe {
                            time,
                            value: expr_vec3(v, kl, "camera target")?,
                            easing,
                        }),
                        "fov" => fov_keys.push(Keyframe {
                            time,
                            value: expr_f32(v, kl, "camera fov")?,
                            easing,
                        }),
                        "roll" | "roll_deg" => roll_keys.push(Keyframe {
                            time,
                            value: expr_f32(v, kl, "camera roll")?,
                            easing,
                        }),
                        other => {
                            return Err(format!(
                                "Line {kl}: unknown camera keyframe property '{other}'"
                            ));
                        }
                    }
                }
            } else {
                let kl = self.parser.line();
                let pairs = self.parser.parse_kv_pairs_until_eol()?;
                for (k, v) in &pairs {
                    match k.to_ascii_lowercase().as_str() {
                        "pos" | "position" => {
                            self.scene.camera.position = expr_vec3(v, kl, "camera pos")?;
                        }
                        "target" | "look_at" => {
                            self.scene.camera.target = expr_vec3(v, kl, "camera target")?;
                        }
                        "up" => {
                            self.scene.camera.up = expr_vec3(v, kl, "camera up")?;
                        }
                        "fov" | "fov_deg" => {
                            self.scene.camera.fov_deg = expr_f32(v, kl, "camera fov")?;
                        }
                        "roll" | "roll_deg" => {
                            self.scene.camera.roll_deg = expr_f32(v, kl, "camera roll")?;
                        }
                        "orbit" | "orbit_deg_per_sec" => {
                            self.scene.camera.orbit_deg_per_sec =
                                expr_f32(v, kl, "camera orbit")?;
                        }
                        "track" | "track_node" => {
                            self.scene.camera.track_node = expr_opt_name(v, kl, "camera track")?;
                        }
                        other => {
                            return Err(format!("Line {kl}: unknown camera property '{other}'"));
                        }
                    }
                }
            }
        }

        if !pos_keys.is_empty() {
            pos_keys.sort_by(|a, b| a.time.total_cmp(&b.time));
            self.scene.camera.pos_keys = pos_keys;
        }
        if !target_keys.is_empty() {
            target_keys.sort_by(|a, b| a.time.total_cmp(&b.time));
            self.scene.camera.target_keys = target_keys;
        }
        if !fov_keys.is_empty() {
            fov_keys.sort_by(|a, b| a.time.total_cmp(&b.time));
            self.scene.camera.fov_keys = fov_keys;
        }
        if !roll_keys.is_empty() {
            roll_keys.sort_by(|a, b| a.time.total_cmp(&b.time));
            self.scene.camera.roll_keys = roll_keys;
        }
        Ok(())
    }

    fn eval_light_stmt(&mut self) -> Result<(), String> {
        let (_, line) = self.parser.expect_ident("light")?;
        let (name, _) = self.parser.expect_ident("light name")?;
        let pairs = self.parser.parse_kv_pairs_until_eol()?;

        let mut kind = LightKind::Directional;
        let mut position = Vec3::new(4.0, 6.0, 4.0);
        let mut direction: Option<Vec3> = None;
        let mut color = [1.0, 0.98, 0.95];
        let mut intensity = 1.4_f32;
        let mut cast_shadow = false;

        for (k, v) in &pairs {
            match k.to_ascii_lowercase().as_str() {
                "kind" | "type" => {
                    let ks = expr_str(v, line, "light kind")?;
                    kind = match ks.to_ascii_lowercase().as_str() {
                        "directional" | "dir" | "sun" => LightKind::Directional,
                        "point" | "omni" => LightKind::Point,
                        "spot" => LightKind::Spot,
                        other => {
                            return Err(format!("Line {line}: unknown light kind '{other}'"));
                        }
                    };
                }
                "pos" | "position" => position = expr_vec3(v, line, "light pos")?,
                "dir" | "direction" => direction = Some(expr_vec3(v, line, "light dir")?),
                "color" => color = expr_rgb(v, line, "light color")?,
                "intensity" | "power" => intensity = expr_f32(v, line, "light intensity")?,
                "shadow" | "cast_shadow" => cast_shadow = expr_bool(v, line, "light shadow")?,
                other => return Err(format!("Line {line}: unknown light property '{other}'")),
            }
        }

        let dir_vec = direction.unwrap_or_else(|| {
            if position.length_squared() > 1e-6 {
                (-position).normalize()
            } else {
                Vec3::new(-0.5, -1.0, -0.4).normalize()
            }
        });

        if !self.replaced_default_lights && self.started_with_default_lights {
            self.scene.lights.clear();
            self.replaced_default_lights = true;
        }

        let light = Light {
            name: name.clone(),
            kind,
            position,
            direction: dir_vec,
            color,
            intensity,
            cast_shadow,
            pos_keys: Vec::new(),
            intensity_keys: Vec::new(),
        };
        if let Some(existing) = self.scene.lights.iter_mut().find(|l| l.name == name) {
            *existing = light;
        } else {
            self.scene.lights.push(light);
        }
        Ok(())
    }

    fn eval_particles_stmt(&mut self) -> Result<(), String> {
        let (_, line) = self.parser.expect_ident("particles")?;
        let (name, _) = self.parser.expect_ident("emitter name")?;
        let pairs = self.parser.parse_kv_pairs_until_eol()?;

        let mut kind = ParticleKind::Sparks;
        let mut origin = Vec3::ZERO;
        let mut count = 40usize;
        let mut size = 0.04_f32;
        let mut speed = 2.0_f32;
        let mut spread: Option<f32> = None;
        let mut gravity = 3.0_f32;
        let mut lifetime = 2.0_f32;
        let mut color = [1.0, 0.9, 0.7];
        let mut emissive = [0.0, 0.0, 0.0];

        for (k, v) in &pairs {
            match k.to_ascii_lowercase().as_str() {
                "kind" | "type" => {
                    let ks = expr_str(v, line, "particles kind")?;
                    kind = match ks.to_ascii_lowercase().as_str() {
                        "sparks" | "spark" => ParticleKind::Sparks,
                        "fountain" => ParticleKind::Fountain,
                        "snow" => ParticleKind::Snow,
                        "explosion" | "burst" => ParticleKind::Explosion,
                        "orbit_swarm" | "orbitswarm" | "swarm" | "sparkle" | "stardust" => {
                            ParticleKind::OrbitSwarm
                        }
                        other => {
                            return Err(format!("Line {line}: unknown particle kind '{other}'"));
                        }
                    };
                }
                "origin" | "pos" | "position" => origin = expr_vec3(v, line, "particles origin")?,
                "count" | "n" => count = expr_u32(v, line, "particles count")? as usize,
                "size" => size = expr_f32(v, line, "particles size")?,
                "speed" => speed = expr_f32(v, line, "particles speed")?,
                "spread" | "radius" => spread = Some(expr_f32(v, line, "particles spread")?),
                "gravity" | "g" => gravity = expr_f32(v, line, "particles gravity")?,
                "lifetime" | "life" => lifetime = expr_f32(v, line, "particles lifetime")?,
                "color" => color = expr_rgb(v, line, "particles color")?,
                "emissive" | "glow" => emissive = expr_rgb(v, line, "particles emissive")?,
                other => return Err(format!("Line {line}: unknown particle property '{other}'")),
            }
        }

        let default_spread = match kind {
            ParticleKind::OrbitSwarm => 5.5,
            ParticleKind::Snow => 4.0,
            _ => 0.5,
        };
        let emitter = ParticleEmitter {
            name: name.clone(),
            kind,
            origin,
            count,
            size,
            speed,
            spread: spread.unwrap_or(default_spread),
            gravity,
            lifetime,
            color,
            emissive,
        };
        if let Some(existing) = self.scene.emitters.iter_mut().find(|e| e.name == name) {
            *existing = emitter;
        } else {
            self.scene.emitters.push(emitter);
        }
        Ok(())
    }

    fn eval_audio_stmt(&mut self) -> Result<(), String> {
        let (_, line) = self.parser.expect_ident("audio")?;
        let name = match self.parser.peek().kind.clone() {
            TokKind::Ident(s) => {
                if self.parser.peek_offset(1).kind == TokKind::Eq {
                    return Err(format!(
                        "Line {line}: expected audio track name before '{s}='"
                    ));
                }
                self.parser.next();
                s
            }
            TokKind::Str(s) => {
                self.parser.next();
                s
            }
            other => {
                return Err(format!(
                    "Line {}: expected audio track name, got {other:?}",
                    self.parser.peek().line
                ));
            }
        };
        let pairs = self.parser.parse_kv_pairs_until_eol()?;

        let mut source: Option<AudioSource> = None;
        let mut start = 0.0_f32;
        let mut duration: Option<f32> = None;
        let mut volume = 1.0_f32;
        let mut pitch = 1.0_f32;
        let mut pan = 0.0_f32;
        let mut fade_in = 0.0_f32;
        let mut fade_out = 0.0_f32;
        let mut loop_audio = false;

        for (k, v) in &pairs {
            match k.to_ascii_lowercase().as_str() {
                "synth" | "preset" | "sfx" => {
                    if matches!(source, Some(AudioSource::File(_))) {
                        return Err(format!(
                            "Line {line}: audio '{name}' cannot specify both synth= and file="
                        ));
                    }
                    let s = expr_str(v, line, "audio synth")?;
                    if s.trim().is_empty() {
                        return Err(format!(
                            "Line {line}: audio '{name}' synth= cannot be empty"
                        ));
                    }
                    source = Some(AudioSource::Synth(s));
                }
                "file" | "path" | "src" => {
                    if matches!(source, Some(AudioSource::Synth(_))) {
                        return Err(format!(
                            "Line {line}: audio '{name}' cannot specify both synth= and file="
                        ));
                    }
                    let f = expr_str(v, line, "audio file")?;
                    if f.trim().is_empty() {
                        return Err(format!(
                            "Line {line}: audio '{name}' file= cannot be empty"
                        ));
                    }
                    source = Some(AudioSource::File(f));
                }
                "at" | "start" => start = expr_f32(v, line, "audio at")?.max(0.0),
                "duration" | "dur" => {
                    if matches!(v, Expr::None) {
                        duration = None;
                    } else {
                        duration = Some(expr_f32(v, line, "audio duration")?.max(0.0));
                    }
                }
                "volume" | "vol" => volume = expr_f32(v, line, "audio volume")?.max(0.0),
                "pitch" => pitch = expr_f32(v, line, "audio pitch")?.max(0.01),
                "pan" => pan = expr_f32(v, line, "audio pan")?.clamp(-1.0, 1.0),
                "fade_in" => fade_in = expr_f32(v, line, "audio fade_in")?.max(0.0),
                "fade_out" => fade_out = expr_f32(v, line, "audio fade_out")?.max(0.0),
                "loop" | "loop_audio" => loop_audio = expr_bool(v, line, "audio loop")?,
                other => return Err(format!("Line {line}: unknown audio property '{other}'")),
            }
        }

        let source = source.ok_or_else(|| {
            format!("Line {line}: audio '{name}' requires either synth= or file=")
        })?;

        let track = AudioTrack {
            name: name.clone(),
            source,
            start,
            duration,
            volume,
            pitch,
            pan,
            fade_in,
            fade_out,
            loop_audio,
        };
        if let Some(existing) = self
            .scene
            .audio_tracks
            .iter_mut()
            .find(|t| t.name == name)
        {
            *existing = track;
        } else {
            self.scene.audio_tracks.push(track);
        }
        Ok(())
    }

    fn find_anim_mut(&mut self, target: &str, line: usize) -> Result<&mut NodeAnimation, String> {
        if let Some((arm_name, bone_name)) = target.split_once('.') {
            let arm = self
                .scene
                .armatures
                .iter_mut()
                .find(|a| a.name == arm_name)
                .ok_or_else(|| format!("Line {line}: unknown armature '{arm_name}'"))?;
            let bone = arm
                .bones
                .iter_mut()
                .find(|b| b.name == bone_name)
                .ok_or_else(|| {
                    format!("Line {line}: unknown bone '{bone_name}' in armature '{arm_name}'")
                })?;
            return Ok(&mut bone.anim);
        }

        if let Some(idx) = self.scene.nodes.iter().position(|n| n.name == target) {
            return Ok(&mut self.scene.nodes[idx].anim);
        }

        for arm in &mut self.scene.armatures {
            if let Some(b_idx) = arm.bones.iter().position(|b| b.name == target) {
                return Ok(&mut arm.bones[b_idx].anim);
            }
        }

        Err(format!("Line {line}: unknown node or bone '{target}'"))
    }

    fn would_create_cycle(&self, child: &str, proposed_parent: &str) -> bool {
        let mut cur = Some(proposed_parent);
        let mut steps = 0usize;
        while let Some(name) = cur {
            if name == child {
                return true;
            }
            steps += 1;
            if steps > self.scene.nodes.len() + 1 {
                return true;
            }
            cur = self
                .scene
                .get_node(name)
                .and_then(|n| n.parent.as_deref());
        }
        false
    }

    fn node_world_matrix(&self, name: &str) -> Mat4 {
        let mut chain = Vec::new();
        let mut cur = Some(name);
        let mut visited = HashSet::new();
        while let Some(nname) = cur {
            if !visited.insert(nname) {
                break;
            }
            let Some(node) = self.scene.get_node(nname) else {
                break;
            };
            chain.push(node.transform.matrix());
            cur = node.parent.as_deref();
        }
        let mut m = Mat4::IDENTITY;
        for local in chain.into_iter().rev() {
            m *= local;
        }
        m
    }

    fn target_world_bbox(&self, name: &str, line: usize) -> Result<crate::math::Aabb, String> {
        let node = self
            .scene
            .get_node(name)
            .ok_or_else(|| format!("Line {line}: unknown target node '{name}'"))?;
        let mesh = node
            .mesh
            .as_ref()
            .ok_or_else(|| format!("Line {line}: target node '{name}' has no mesh"))?;
        let wm = self.node_world_matrix(name);
        Ok(mesh.bbox().transformed(wm))
    }

    fn eval_mesh_expr(
        &self,
        expr: &Expr,
        line: usize,
        self_mesh: Option<&MeshVal>,
    ) -> Result<MeshVal, String> {
        match expr {
            Expr::Pipe(stages) => {
                if stages.is_empty() {
                    return Err(format!("Line {line}: empty pipe expression"));
                }
                let mut cur = self.eval_mesh_expr(&stages[0], line, self_mesh)?;
                for stage in &stages[1..] {
                    cur = self.apply_pipe_mod(cur, stage, line)?;
                }
                Ok(cur)
            }
            Expr::Call { name, args } => self.eval_primitive(name, args, line),
            Expr::Voxels { args, stmts, line: vline } => self.eval_voxels(args, stmts, *vline),
            Expr::Ident(name) | Expr::Str(name) => {
                if matches!(name.as_str(), "self" | "_") {
                    if let Some(sm) = self_mesh {
                        return Ok(MeshVal {
                            mesh: sm.mesh.clone(),
                            visible: sm.visible,
                            is_plane: sm.is_plane,
                        });
                    }
                }
                let node = self
                    .scene
                    .get_node(name)
                    .ok_or_else(|| format!("Line {line}: unknown node or primitive '{name}'"))?;
                let mesh = node
                    .mesh
                    .clone()
                    .ok_or_else(|| format!("Line {line}: node '{name}' has no mesh to clone"))?;
                Ok(MeshVal {
                    mesh,
                    visible: node.visible,
                    is_plane: self.open_plane_nodes.contains(name),
                })
            }
            _ => Err(format!("Line {line}: expected primitive or node mesh expression")),
        }
    }

    fn eval_voxels(
        &self,
        args: &CallArgs,
        stmts: &[VoxelStmt],
        line: usize,
    ) -> Result<MeshVal, String> {
        let size = match args.get(0, &["size", "voxel_size"]) {
            Some(e) => expr_f32(e, line, "voxels size")?,
            None => 0.1,
        };
        let jitter = match args.get(1, &["jitter"]) {
            Some(e) => expr_f32(e, line, "voxels jitter")?,
            None => 0.03,
        };

        let is_clear_key = |k: &str| {
            k == "_" || k.eq_ignore_ascii_case("none") || k.eq_ignore_ascii_case("null")
        };

        let mut palette: HashMap<String, [f32; 3]> = HashMap::new();
        let mut grid: HashMap<(i32, i32, i32), [f32; 3]> = HashMap::new();

        for stmt in stmts {
            match stmt {
                VoxelStmt::PaletteColor { key, color } => {
                    palette.insert(key.clone(), *color);
                }
                VoxelStmt::Set { pos, key, line: sl } => {
                    if is_clear_key(key) {
                        grid.remove(pos);
                    } else {
                        let &col = palette.get(key).ok_or_else(|| {
                            format!("Line {sl}: unknown voxel palette key '{key}'")
                        })?;
                        grid.insert(*pos, col);
                    }
                }
                VoxelStmt::Fill {
                    a,
                    b,
                    key,
                    hollow,
                    line: sl,
                } => {
                    let (lx, hx) = (a.0.min(b.0), a.0.max(b.0));
                    let (ly, hy) = (a.1.min(b.1), a.1.max(b.1));
                    let (lz, hz) = (a.2.min(b.2), a.2.max(b.2));
                    let clear = is_clear_key(key);
                    let col = if clear {
                        [0.0; 3]
                    } else {
                        *palette.get(key).ok_or_else(|| {
                            format!("Line {sl}: unknown voxel palette key '{key}'")
                        })?
                    };
                    for x in lx..=hx {
                        for y in ly..=hy {
                            for z in lz..=hz {
                                if *hollow
                                    && x != lx
                                    && x != hx
                                    && y != ly
                                    && y != hy
                                    && z != lz
                                    && z != hz
                                {
                                    continue;
                                }
                                if clear {
                                    grid.remove(&(x, y, z));
                                } else {
                                    grid.insert((x, y, z), col);
                                }
                            }
                        }
                    }
                }
                VoxelStmt::Clear { a, b } => {
                    let (lx, hx) = (a.0.min(b.0), a.0.max(b.0));
                    let (ly, hy) = (a.1.min(b.1), a.1.max(b.1));
                    let (lz, hz) = (a.2.min(b.2), a.2.max(b.2));
                    for x in lx..=hx {
                        for y in ly..=hy {
                            for z in lz..=hz {
                                grid.remove(&(x, y, z));
                            }
                        }
                    }
                }
                VoxelStmt::Slice {
                    axis,
                    plane,
                    at,
                    rows,
                    line: sl,
                } => {
                    let num_rows = rows.len() as i32;
                    for (ri, row) in rows.iter().enumerate() {
                        for (ci, ch) in row.chars().enumerate() {
                            if ch == '.' || ch == ' ' {
                                continue;
                            }
                            let coord = match axis {
                                'z' => (at.0 + ci as i32, at.1 + (num_rows - 1 - ri as i32), *plane),
                                'y' => (at.0 + ci as i32, *plane, at.1 + ri as i32),
                                'x' => (*plane, at.1 + (num_rows - 1 - ri as i32), at.0 + ci as i32),
                                _ => unreachable!(),
                            };
                            if ch == '_' {
                                grid.remove(&coord);
                            } else {
                                let k = ch.to_string();
                                let &col = palette.get(&k).ok_or_else(|| {
                                    format!("Line {sl}: unknown voxel palette key '{k}' in slice")
                                })?;
                                grid.insert(coord, col);
                            }
                        }
                    }
                }
            }
        }

        let cells: Vec<(i32, i32, i32, [f32; 3])> =
            grid.into_iter().map(|((x, y, z), c)| (x, y, z, c)).collect();
        let mesh = primitives::make_voxels(&cells, size, jitter);
        Ok(MeshVal {
            mesh,
            visible: true,
            is_plane: false,
        })
    }

    fn eval_primitive(&self, name: &str, args: &CallArgs, line: usize) -> Result<MeshVal, String> {
        let mut is_plane = false;
        let mesh = match name.to_ascii_lowercase().as_str() {
            "box" | "cube" => {
                if let Some(sz) = args.get_kw(&["size"]) {
                    let s = expr_f32(sz, line, "box size")?;
                    primitives::make_box(s, s, s)
                } else if args.pos.len() == 1 && args.kw.is_empty() {
                    let s = expr_f32(&args.pos[0], line, "box size")?;
                    primitives::make_box(s, s, s)
                } else {
                    let w = match args.get(0, &["w", "width"]) {
                        Some(e) => expr_f32(e, line, "box w")?,
                        None => 1.0,
                    };
                    let h = match args.get(1, &["h", "height"]) {
                        Some(e) => expr_f32(e, line, "box h")?,
                        None => 1.0,
                    };
                    let d = match args.get(2, &["d", "depth"]) {
                        Some(e) => expr_f32(e, line, "box d")?,
                        None => 1.0,
                    };
                    primitives::make_box(w, h, d)
                }
            }
            "sphere" => {
                let r = match args.get(0, &["r", "radius"]) {
                    Some(e) => expr_f32(e, line, "sphere r")?,
                    None => 0.5,
                };
                let segs = match args.get(1, &["segs", "segments"]) {
                    Some(e) => expr_u32(e, line, "sphere segs")?,
                    None => 24,
                };
                primitives::make_sphere(r, segs)
            }
            "cyl" | "cylinder" => {
                let r_base = match args.get(0, &["r", "radius", "r1", "r_bottom"]) {
                    Some(e) => expr_f32(e, line, "cyl r")?,
                    None => 0.5,
                };
                let r_top = match args.get_kw(&["r2", "r_top"]) {
                    Some(e) => expr_f32(e, line, "cyl r_top")?,
                    None => r_base,
                };
                let h = match args.get(1, &["h", "height"]) {
                    Some(e) => expr_f32(e, line, "cyl h")?,
                    None => 1.0,
                };
                let segs = match args.get(2, &["segs", "segments"]) {
                    Some(e) => expr_u32(e, line, "cyl segs")?,
                    None => 24,
                };
                primitives::make_cylinder(r_base, r_top, h, segs)
            }
            "cone" => {
                if args.pos.len() == 2 && args.get_kw(&["r2", "r_top"]).is_none() {
                    let r1 = expr_f32(&args.pos[0], line, "cone r1")?;
                    let h = expr_f32(&args.pos[1], line, "cone h")?;
                    let segs = match args.get_kw(&["segs", "segments"]) {
                        Some(e) => expr_u32(e, line, "cone segs")?,
                        None => 24,
                    };
                    primitives::make_cylinder(r1, 0.0, h, segs)
                } else {
                    let r1 = match args.get(0, &["r1", "r_bottom", "r", "radius"]) {
                        Some(e) => expr_f32(e, line, "cone r1")?,
                        None => 0.5,
                    };
                    let r2 = match args.get(1, &["r2", "r_top"]) {
                        Some(e) => expr_f32(e, line, "cone r2")?,
                        None => 0.0,
                    };
                    let h = match args.get(2, &["h", "height"]) {
                        Some(e) => expr_f32(e, line, "cone h")?,
                        None => 1.0,
                    };
                    let segs = match args.get(3, &["segs", "segments"]) {
                        Some(e) => expr_u32(e, line, "cone segs")?,
                        None => 24,
                    };
                    primitives::make_cylinder(r1, r2, h, segs)
                }
            }
            "torus" => {
                let major = match args.get(0, &["major", "major_r"]) {
                    Some(e) => expr_f32(e, line, "torus major")?,
                    None => 1.0,
                };
                let minor = match args.get(1, &["minor", "minor_r"]) {
                    Some(e) => expr_f32(e, line, "torus minor")?,
                    None => 0.3,
                };
                let segs = match args.get(2, &["segs", "major_segs"]) {
                    Some(e) => expr_u32(e, line, "torus segs")?,
                    None => 32,
                };
                let tube_segs = match args.get(3, &["tube_segs", "minor_segs"]) {
                    Some(e) => expr_u32(e, line, "torus tube_segs")?,
                    None => 16,
                };
                primitives::make_torus(major, minor, segs, tube_segs)
            }
            "capsule" => {
                let r = match args.get(0, &["r", "radius"]) {
                    Some(e) => expr_f32(e, line, "capsule r")?,
                    None => 0.3,
                };
                let h = match args.get(1, &["h", "height"]) {
                    Some(e) => expr_f32(e, line, "capsule h")?,
                    None => 1.0,
                };
                let segs = match args.get(2, &["segs", "segments"]) {
                    Some(e) => expr_u32(e, line, "capsule segs")?,
                    None => 24,
                };
                primitives::make_capsule(r, h, segs)
            }
            "plane" => {
                is_plane = true;
                let w = match args.get(0, &["w", "width"]) {
                    Some(e) => expr_f32(e, line, "plane w")?,
                    None => 4.0,
                };
                let d = match args.get(1, &["d", "depth", "h"]) {
                    Some(e) => expr_f32(e, line, "plane d")?,
                    None => 4.0,
                };
                let segs = match args.get(2, &["segs", "segments"]) {
                    Some(e) => expr_u32(e, line, "plane segs")?,
                    None => 1,
                };
                primitives::make_plane(w, d, segs)
            }
            "prism" => {
                let sides = match args.get(0, &["sides", "n"]) {
                    Some(e) => expr_u32(e, line, "prism sides")?,
                    None => 6,
                }
                .max(3);
                let r = match args.get(1, &["r", "radius"]) {
                    Some(e) => expr_f32(e, line, "prism r")?,
                    None => 0.5,
                };
                let h = match args.get(2, &["h", "height"]) {
                    Some(e) => expr_f32(e, line, "prism h")?,
                    None => 1.0,
                };
                primitives::make_cylinder(r, r, h, sides)
            }
            "pyramid" => {
                let w = match args.get(0, &["w", "width"]) {
                    Some(e) => expr_f32(e, line, "pyramid w")?,
                    None => 1.0,
                };
                let d = match args.get(1, &["d", "depth"]) {
                    Some(e) => expr_f32(e, line, "pyramid d")?,
                    None => w,
                };
                let h = match args.get(2, &["h", "height"]) {
                    Some(e) => expr_f32(e, line, "pyramid h")?,
                    None => 1.0,
                };
                make_pyramid_mesh(w, d, h)
            }
            "lathe" => {
                let pts = expr_point_list_2(
                    args.get(0, &["profile", "points"])
                        .ok_or_else(|| format!("Line {line}: lathe() requires [(r,y),...] profile"))?,
                    line,
                    "lathe profile",
                )?;
                let profile: Vec<(f32, f32)> = pts.into_iter().map(|p| (p.x, p.y)).collect();
                let segs = match args.get(1, &["segs", "segments"]) {
                    Some(e) => expr_u32(e, line, "lathe segs")?,
                    None => 24,
                };
                primitives::make_lathe(&profile, segs)
            }
            "extrude" => {
                let pts = expr_point_list_2(
                    args.get(0, &["points", "poly"])
                        .ok_or_else(|| format!("Line {line}: extrude() requires [(x,y),...] points"))?,
                    line,
                    "extrude points",
                )?;
                let depth = match args.get(1, &["depth", "d", "h"]) {
                    Some(e) => expr_f32(e, line, "extrude depth")?,
                    None => 0.5,
                };
                primitives::make_extrude(&pts, depth)
            }
            "loft" => {
                let sections = expr_tuple3_list(
                    args.get(0, &["sections", "points"])
                        .ok_or_else(|| format!("Line {line}: loft() requires [(y,rx,rz),...] sections"))?,
                    line,
                    "loft sections",
                )?;
                let segs = match args.get(1, &["segs", "segments"]) {
                    Some(e) => expr_u32(e, line, "loft segs")?,
                    None => 24,
                };
                primitives::make_loft(&sections, segs)
            }
            "sweep" => {
                let path = expr_point_list_3(
                    args.get(0, &["path", "points"])
                        .ok_or_else(|| format!("Line {line}: sweep() requires [(x,y,z),...] path"))?,
                    line,
                    "sweep path",
                )?;
                let r = match args.get(1, &["r", "radius"]) {
                    Some(e) => expr_f32(e, line, "sweep r")?,
                    None => 0.1,
                };
                let steps = match args.get(2, &["steps", "path_steps"]) {
                    Some(e) => expr_u32(e, line, "sweep steps")?,
                    None => 24,
                };
                let segs = match args.get(3, &["segs", "radial_segs"]) {
                    Some(e) => expr_u32(e, line, "sweep segs")?,
                    None => 12,
                };
                let closed = match args.get(4, &["closed"]) {
                    Some(e) => expr_bool(e, line, "sweep closed")?,
                    None => false,
                };
                primitives::make_sweep_tube(&path, r, steps, segs, closed)
            }
            "text3d" => {
                let text = expr_str(
                    args.get(0, &["text"])
                        .ok_or_else(|| format!("Line {line}: text3d() requires text string"))?,
                    line,
                    "text3d text",
                )?;
                let size = match args.get(1, &["size", "height"]) {
                    Some(e) => expr_f32(e, line, "text3d size")?,
                    None => 1.0,
                };
                let depth = match args.get(2, &["depth", "thickness"]) {
                    Some(e) => expr_f32(e, line, "text3d depth")?,
                    None => 0.15,
                };
                primitives::make_text3d(&text, size, depth)
            }
            other => return Err(format!("Line {line}: unknown primitive '{other}'")),
        };
        Ok(MeshVal {
            mesh,
            visible: true,
            is_plane,
        })
    }

    fn apply_pipe_mod(&self, mut val: MeshVal, stage: &Expr, line: usize) -> Result<MeshVal, String> {
        let (name, args) = match stage {
            Expr::Call { name, args } => (name.as_str(), args),
            _ => return Err(format!("Line {line}: pipe modifier must be a function call")),
        };

        match name.to_ascii_lowercase().as_str() {
            "move" | "translate" => {
                let off = expr_vec3_args(args, line, "move")?;
                val.mesh = modifiers::translate(&val.mesh, off);
            }
            "rot" | "rotate" => {
                let deg = expr_vec3_args(args, line, "rot")?;
                val.mesh = modifiers::rotate_deg(&val.mesh, deg);
            }
            "scale" => {
                let s = expr_scale_vec(args, line, "scale")?;
                val.mesh = modifiers::scale_vec(&val.mesh, s);
            }
            "center" => {
                val.mesh = modifiers::center(&val.mesh);
            }
            "ground" => {
                val.mesh = modifiers::ground(&val.mesh);
            }
            "on" | "under" | "left_of" | "right_of" | "front_of" | "behind" => {
                let side = match name.to_ascii_lowercase().as_str() {
                    "on" => Side::Top,
                    "under" => Side::Bottom,
                    "left_of" => Side::Left,
                    "right_of" => Side::Right,
                    "front_of" => Side::Front,
                    "behind" => Side::Back,
                    _ => unreachable!(),
                };
                let target_name = expr_str(
                    args.get(0, &["target"])
                        .ok_or_else(|| format!("Line {line}: {name}() requires target node"))?,
                    line,
                    name,
                )?;
                let gap = match args.get(1, &["gap"]) {
                    Some(e) => expr_f32(e, line, &format!("{name} gap"))?,
                    None => 0.0,
                };
                let bb = self.target_world_bbox(&target_name, line)?;
                val.mesh = modifiers::place_relative(&val.mesh, &bb, side, gap);
            }
            "align" => {
                let axis = expr_axis(
                    args.get(0, &["axis"])
                        .ok_or_else(|| format!("Line {line}: align() requires axis"))?,
                    line,
                    "align axis",
                )?;
                let mode_str = expr_str(
                    args.get(1, &["mode"])
                        .ok_or_else(|| format!("Line {line}: align() requires mode"))?,
                    line,
                    "align mode",
                )?;
                let mode = match mode_str.to_ascii_lowercase().as_str() {
                    "min" => AlignMode::Min,
                    "center" | "mid" => AlignMode::Center,
                    "max" => AlignMode::Max,
                    other => {
                        return Err(format!(
                            "Line {line}: invalid align mode '{other}' (expected min|center|max)"
                        ));
                    }
                };
                let target_val = match args.get(2, &["val", "value"]) {
                    Some(e) => expr_f32(e, line, "align val")?,
                    None => 0.0,
                };
                val.mesh = modifiers::align_axis(&val.mesh, axis, mode, target_val);
            }
            "bevel" => {
                let amount = match args.get(0, &["amount", "amt"]) {
                    Some(e) => expr_f32(e, line, "bevel amount")?,
                    None => 0.05,
                };
                let selector = match args.get(1, &["selector", "edges", "sel"]) {
                    Some(e) => expr_str(e, line, "bevel selector")?,
                    None => "all".to_string(),
                };
                val.mesh = modifiers::bevel(&val.mesh, amount, &selector);
            }
            "shell" => {
                let thickness = match args.get(0, &["thickness", "t"]) {
                    Some(e) => expr_f32(e, line, "shell thickness")?,
                    None => 0.05,
                };
                val.mesh = modifiers::shell(&val.mesh, thickness);
                val.is_plane = false;
            }
            "subdiv" | "subdivide" => {
                let levels = match args.get(0, &["levels", "level", "n"]) {
                    Some(e) => expr_u32(e, line, "subdiv levels")?,
                    None => 1,
                };
                val.mesh = modifiers::subdivide_smooth(&val.mesh, levels);
            }
            "smooth" => {
                let iters = match args.get(0, &["iters", "iterations"]) {
                    Some(e) => expr_u32(e, line, "smooth iters")?,
                    None => 2,
                };
                let factor = match args.get(1, &["factor", "fac"]) {
                    Some(e) => expr_f32(e, line, "smooth factor")?,
                    None => 0.5,
                };
                val.mesh = modifiers::smooth_laplacian(&val.mesh, iters, factor);
            }
            "flat" | "faceted" => {
                val.mesh.recompute_flat_normals();
            }
            "mirror" => {
                let axis = match args.get(0, &["axis"]) {
                    Some(e) => expr_axis(e, line, "mirror axis")?,
                    None => 0,
                };
                let merge = match args.get(1, &["merge", "merge_original"]) {
                    Some(e) => expr_bool(e, line, "mirror merge")?,
                    None => true,
                };
                val.mesh = modifiers::mirror(&val.mesh, axis, merge);
            }
            "pattern_linear" => {
                let count = expr_u32(
                    args.get(0, &["count", "n"])
                        .ok_or_else(|| format!("Line {line}: pattern_linear() requires count"))?,
                    line,
                    "pattern_linear count",
                )?;
                let step = if args.pos.len() == 2 && matches!(args.pos[1], Expr::Tuple(_) | Expr::List(_))
                {
                    expr_vec3(&args.pos[1], line, "pattern_linear step")?
                } else if let Some(se) = args.get_kw(&["step"]) {
                    expr_vec3(se, line, "pattern_linear step")?
                } else {
                    Vec3::new(
                        match args.get(1, &["dx", "x"]) {
                            Some(e) => expr_f32(e, line, "pattern_linear dx")?,
                            None => 0.0,
                        },
                        match args.get(2, &["dy", "y"]) {
                            Some(e) => expr_f32(e, line, "pattern_linear dy")?,
                            None => 0.0,
                        },
                        match args.get(3, &["dz", "z"]) {
                            Some(e) => expr_f32(e, line, "pattern_linear dz")?,
                            None => 0.0,
                        },
                    )
                };
                val.mesh = modifiers::pattern_linear(&val.mesh, count, step);
            }
            "pattern_radial" => {
                let count = expr_u32(
                    args.get(0, &["count", "n"])
                        .ok_or_else(|| format!("Line {line}: pattern_radial() requires count"))?,
                    line,
                    "pattern_radial count",
                )?;
                let radius = match args.get(1, &["radius", "r"]) {
                    Some(e) => expr_f32(e, line, "pattern_radial radius")?,
                    None => 1.0,
                };
                let axis = match args.get(2, &["axis"]) {
                    Some(e) => expr_axis(e, line, "pattern_radial axis")?,
                    None => 1,
                };
                val.mesh = modifiers::pattern_radial(&val.mesh, count, radius, axis);
            }
            "twist" => {
                let deg = expr_f32(
                    args.get(0, &["deg", "angle"])
                        .ok_or_else(|| format!("Line {line}: twist() requires angle in degrees"))?,
                    line,
                    "twist deg",
                )?;
                let axis = match args.get(1, &["axis"]) {
                    Some(e) => expr_axis(e, line, "twist axis")?,
                    None => 1,
                };
                val.mesh = modifiers::twist(&val.mesh, deg, axis);
            }
            "bend" => {
                let deg = expr_f32(
                    args.get(0, &["deg", "angle"])
                        .ok_or_else(|| format!("Line {line}: bend() requires angle in degrees"))?,
                    line,
                    "bend deg",
                )?;
                let axis = match args.get(1, &["axis"]) {
                    Some(e) => expr_axis(e, line, "bend axis")?,
                    None => 1,
                };
                val.mesh = modifiers::bend(&val.mesh, deg, axis);
            }
            "taper" => {
                let factor = expr_f32(
                    args.get(0, &["factor", "fac"])
                        .ok_or_else(|| format!("Line {line}: taper() requires factor"))?,
                    line,
                    "taper factor",
                )?;
                let axis = match args.get(1, &["axis"]) {
                    Some(e) => expr_axis(e, line, "taper axis")?,
                    None => 1,
                };
                val.mesh = modifiers::taper(&val.mesh, factor, axis);
            }
            "wave" => {
                let amp = expr_f32(
                    args.get(0, &["amp", "amplitude"])
                        .ok_or_else(|| format!("Line {line}: wave() requires amp"))?,
                    line,
                    "wave amp",
                )?;
                let freq = match args.get(1, &["freq", "frequency"]) {
                    Some(e) => expr_f32(e, line, "wave freq")?,
                    None => 1.0,
                };
                let phase = match args.get(2, &["phase"]) {
                    Some(e) => expr_f32(e, line, "wave phase")?,
                    None => 0.0,
                };
                let axis = match args.get(3, &["axis"]) {
                    Some(e) => expr_axis(e, line, "wave axis")?,
                    None => 1,
                };
                val.mesh = modifiers::wave(&val.mesh, amp, freq, phase, axis);
            }
            "noise" => {
                let amp = expr_f32(
                    args.get(0, &["amp", "amplitude"])
                        .ok_or_else(|| format!("Line {line}: noise() requires amp"))?,
                    line,
                    "noise amp",
                )?;
                let freq = match args.get(1, &["freq", "frequency"]) {
                    Some(e) => expr_f32(e, line, "noise freq")?,
                    None => 2.0,
                };
                let seed = match args.get(2, &["seed"]) {
                    Some(e) => expr_u32(e, line, "noise seed")?,
                    None => 42,
                };
                val.mesh = modifiers::displace_noise(&val.mesh, amp, freq, seed);
            }
            "inflate" => {
                let amount = expr_f32(
                    args.get(0, &["amount", "amt"])
                        .ok_or_else(|| format!("Line {line}: inflate() requires amount"))?,
                    line,
                    "inflate amount",
                )?;
                val.mesh = modifiers::inflate(&val.mesh, amount);
            }
            "union" | "cut" | "subtract" | "intersect" => {
                let rhs_expr = args
                    .get(0, &["mesh", "tool", "other"])
                    .ok_or_else(|| format!("Line {line}: {name}() requires a mesh argument"))?;
                let tool = self.eval_mesh_expr(rhs_expr, line, Some(&val))?;
                let op = name.to_ascii_lowercase();
                if let Some(at_expr) = args.get_kw(&["at", "positions"]) {
                    let pts = expr_point_list_3(at_expr, line, &format!("{name} at"))?;
                    for pt in pts {
                        let placed = modifiers::translate(&tool.mesh, pt);
                        val.mesh = match op.as_str() {
                            "union" => modifiers::csg_union(&val.mesh, &placed),
                            "intersect" => modifiers::csg_intersect(&val.mesh, &placed),
                            _ => modifiers::csg_subtract(&val.mesh, &placed),
                        };
                    }
                } else {
                    val.mesh = match op.as_str() {
                        "union" => modifiers::csg_union(&val.mesh, &tool.mesh),
                        "intersect" => modifiers::csg_intersect(&val.mesh, &tool.mesh),
                        _ => modifiers::csg_subtract(&val.mesh, &tool.mesh),
                    };
                }
            }
            "mat" | "material" => {
                let mut mat: Material = val.mesh.material.clone();
                if let Some(name_expr) = args.get(0, &["name"]) {
                    mat.name = expr_str(name_expr, line, "mat name")?;
                }
                if let Some(e) = args.get_kw(&["color", "albedo", "rgb"]) {
                    mat.color = expr_rgb(e, line, "mat color")?;
                } else if !val.mesh.colors.is_empty() {
                    // Preserve vertex colors instead of overriding with a default solid tint.
                    mat.color = [1.0, 1.0, 1.0];
                }
                if let Some(e) = args.get_kw(&["metallic", "metal"]) {
                    mat.metallic = expr_f32(e, line, "mat metallic")?.clamp(0.0, 1.0);
                }
                if let Some(e) = args.get_kw(&["roughness", "rough"]) {
                    mat.roughness = expr_f32(e, line, "mat roughness")?.clamp(0.0, 1.0);
                }
                if let Some(e) = args.get_kw(&["emissive", "glow"]) {
                    mat.emissive = expr_rgb(e, line, "mat emissive")?;
                }
                if let Some(e) = args.get_kw(&["opacity", "alpha"]) {
                    mat.opacity = expr_f32(e, line, "mat opacity")?.clamp(0.0, 1.0);
                }
                if let Some(e) = args.get_kw(&["voxel_seam", "seam"]) {
                    mat.voxel_seam = expr_bool(e, line, "mat voxel_seam")?;
                }
                if let Some(pat_expr) = args.get_kw(&["pattern", "tex"]) {
                    let pat_name = expr_str(pat_expr, line, "mat pattern")?;
                    let color2 = match args.get_kw(&["color2", "secondary"]) {
                        Some(e) => expr_rgb(e, line, "mat color2")?,
                        None => [0.2, 0.2, 0.2],
                    };
                    let scale = match args.get_kw(&["scale"]) {
                        Some(e) => expr_f32(e, line, "mat scale")?,
                        None => 4.0,
                    };
                    mat.pattern = match pat_name.to_ascii_lowercase().as_str() {
                        "solid" => ProceduralPattern::Solid,
                        "checker" | "checkers" => ProceduralPattern::Checker { scale, color2 },
                        "stripes" | "stripe" => ProceduralPattern::Stripes { scale, color2 },
                        "grid" => ProceduralPattern::Grid { scale, color2 },
                        "noise" => ProceduralPattern::Noise { scale, color2 },
                        "brick" | "bricks" => ProceduralPattern::Brick { scale, color2 },
                        "cobblestone" | "cobble" | "cobbles" => {
                            ProceduralPattern::Cobblestone { scale, color2 }
                        }
                        other => {
                            return Err(format!("Line {line}: unknown material pattern '{other}'"));
                        }
                    };
                }
                val.mesh.material = mat;
            }
            "morph" => {
                let target_name = expr_str(
                    args.get(0, &["name"])
                        .ok_or_else(|| format!("Line {line}: morph() requires target name"))?,
                    line,
                    "morph name",
                )?;
                let target_expr = args
                    .get(1, &["mesh", "target"])
                    .ok_or_else(|| format!("Line {line}: morph() requires target mesh expression"))?;
                let other = self.eval_mesh_expr(target_expr, line, Some(&val))?;
                if other.mesh.positions.len() != val.mesh.positions.len() {
                    return Err(format!(
                        "Line {line}: morph('{target_name}') vertex count mismatch (base={}, target={})",
                        val.mesh.positions.len(),
                        other.mesh.positions.len()
                    ));
                }
                let deltas: Vec<Vec3> = val
                    .mesh
                    .positions
                    .iter()
                    .zip(other.mesh.positions.iter())
                    .map(|(&base, &tgt)| tgt - base)
                    .collect();
                if let Some(existing) = val
                    .mesh
                    .morph_targets
                    .iter_mut()
                    .find(|m| m.name == target_name)
                {
                    existing.deltas = deltas;
                } else {
                    val.mesh.morph_targets.push(MorphTarget {
                        name: target_name,
                        deltas,
                    });
                }
            }
            "hidden" => {
                val.visible = false;
            }
            "visible" => {
                val.visible = match args.get(0, &["value", "visible"]) {
                    Some(e) => expr_bool(e, line, "visible")?,
                    None => true,
                };
            }
            other => {
                return Err(format!("Line {line}: unknown pipe modifier '{other}'"));
            }
        }
        Ok(val)
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn load_example(name: &str) -> String {
        let path = format!("{}/examples/{name}", env!("CARGO_MANIFEST_DIR"));
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("failed to read {path}: {e}"))
    }

    #[test]
    fn eval_all_four_examples() {
        let opts = EvalOptions { strict: false };

        let robot = eval_script(&load_example("robot_wave.sonh"), &opts)
            .expect("robot_wave.sonh should evaluate cleanly");
        assert_eq!(robot.scene.nodes.len(), 11);
        assert!((robot.scene.duration - 4.0).abs() < 1e-5);
        assert_eq!(robot.scene.fps, 24);
        assert_eq!(robot.scene.lights.len(), 2);
        assert!(robot.scene.get_node("elbow_l").unwrap().anim.loop_mode == LoopMode::Loop);
        assert!(robot.delta_summary.contains("nodes=11"));
        assert!(robot.delta_summary.contains("4.0s@24fps"));
        let _ = robot.scene.evaluate(1.0);

        let solar = eval_script(&load_example("solar_system.sonh"), &opts)
            .expect("solar_system.sonh should evaluate cleanly");
        assert_eq!(solar.scene.nodes.len(), 5);
        assert!(!solar.scene.show_floor);
        assert_eq!(solar.scene.emitters.len(), 1);
        assert_eq!(solar.scene.emitters[0].count, 120);
        assert_eq!(solar.scene.lights.len(), 2);
        let eval_s = solar.scene.evaluate(2.0);
        assert!(eval_s.instances.iter().any(|i| i.name == "__particles_stardust"));

        let mech = eval_script(&load_example("bouncing_mech.sonh"), &opts)
            .expect("bouncing_mech.sonh should evaluate cleanly");
        assert_eq!(mech.scene.nodes.len(), 3);
        let eval_m = mech.scene.evaluate(0.5);
        assert!(eval_m.instances.len() == 3);
        assert!(mech.scene.get_node("title_text").is_some());

        let arm = eval_script(&load_example("rigged_arm.sonh"), &opts)
            .expect("rigged_arm.sonh should evaluate cleanly");
        assert_eq!(arm.scene.nodes.len(), 3);
        assert_eq!(arm.scene.armatures.len(), 1);
        assert_eq!(arm.scene.armatures[0].bones.len(), 2);
        assert_eq!(arm.scene.armatures[0].ik_constraints.len(), 1);
        let arm_node = arm.scene.get_node("arm_mesh").unwrap();
        assert_eq!(arm_node.armature.as_deref(), Some("arm_rig"));
        assert_eq!(
            arm_node.mesh.as_ref().unwrap().joints.len(),
            arm_node.mesh.as_ref().unwrap().positions.len()
        );
        let _ = arm.scene.evaluate(1.5);
    }

    #[test]
    fn strict_mode_rollback_and_plane_exemption() {
        let mut scene = Scene::new();
        let ok = eval_into_scene(
            &mut scene,
            r#"
            floor_p = plane(8, 8, 2) | mat("floor", color=(0.2, 0.2, 0.25), pattern="checker", color2=(0.3, 0.3, 0.35), scale=8)
            cube = box(1, 1, 1) | ground()
            "#,
            &EvalOptions { strict: true },
        )
        .expect("plane should be exempt from strict watertight check");
        assert_eq!(ok.scene.nodes.len(), 2);
        assert!(ok.delta_summary.contains("WT"));

        let prev_count = scene.nodes.len();
        // Lathe with a single-point degenerate geometry? Even better, build a non-watertight open prism via extrude with 2 points or zero-thickness?
        // Actually `eval_into_scene` with `cube2 = box(1,1,1)` + invalid topology injected via `scene`:
        // Create an open non-watertight mesh directly on `scene`? Wait: `extrude([(0,0),(1,0)], 1.0)` creates empty mesh (0 tris -> !watertight)!
        let err = eval_into_scene(
            &mut scene,
            r#"
            good = sphere(0.5, 16)
            bad = extrude([(0, 0), (1, 0)], 0.5)
            "#,
            &EvalOptions { strict: true },
        )
        .expect_err("strict mode must reject non-watertight mesh and roll back");
        assert!(err.contains("bad"));
        assert!(err.contains("rolled back"));
        assert_eq!(scene.nodes.len(), prev_count);
        assert!(scene.get_node("good").is_none());
        assert!(scene.get_node("bad").is_none());
    }

    #[test]
    fn advanced_dsl_features_and_incremental_edits() {
        let script = r#"
        // C-style comment and arithmetic
        scene {
            duration = 2.0 + 1.0
            fps = 30
            bg = (0.02, 0.03, 0.05)
            floor = true
        }
        base = prism(6, 1.0, 0.4)
            | ground()
            | mat("base", color=(0.4, 0.4, 0.5), pattern="grid", color2=(0.2, 0.2, 0.2), scale=6)
        tower = pyramid(0.8, 0.8, 1.5) | on(base, 0.0)
        arch = box(2.0, 1.2, 0.6)
            | cut(box(0.5, 0.6, 1.0), at=[(-0.5, -0.2, 0.0), (0.5, -0.2, 0.0)])
            | right_of(base, 0.5)
        blob = sphere(0.5, 16)
            | morph("tall", self | scale(0.8, 1.6, 0.8))
            | move(0, 2.0, 0)
        rail = sweep([(0, 0, 0), (1, 0.5, 0), (2, 0, 0)], 0.08, 16, 8, false) | move(-1, 3, 0)
        vessel = lathe([(0.0, 0.0), (0.4, 0.1), (0.25, 0.6), (0.35, 1.0)], 16) | left_of(base, 0.5)
        wing = loft([(0.0, 0.4, 0.2), (1.0, 0.2, 0.1)], 12) | behind(base, 0.5)
        marker = box(0.2, 0.2, 0.2) | align("x", "min", 3.0) | hidden();
        anim blob loop=pingpong {
            0.0s -> tall=0.0 opacity=1.0 ease=cubic(0.25, 0.1, 0.25, 1.0)
            1.5s -> tall=1.0 color=(1.0, 0.4, 0.2) emissive=(0.5, 0.1, 0.0) opacity=0.7 ease=bounce
        }
        follow_path(tower, points=[(0, 1, 0), (1, 1.5, 0), (0, 2, 1)], duration=3.0, closed=false, orient=true)
        look_at(tower, blob)
        camera {
            pos=(5, 4, 6)
            target=(0, 1, 0)
            fov=45
            track=blob
            0.0s -> pos=(5, 4, 6) fov=45 ease=linear
            3.0s -> pos=(3, 3, 5) fov=35
        }
        "#;

        let mut scene = Scene::new();
        let res = eval_into_scene(&mut scene, script, &EvalOptions { strict: false })
            .expect("advanced script should parse and evaluate");
        assert_eq!(res.scene.nodes.len(), 8);
        assert!((res.scene.duration - 3.0).abs() < 1e-5);
        assert_eq!(res.scene.fps, 30);
        assert!(!res.scene.get_node("marker").unwrap().visible);
        assert_eq!(
            res.scene.get_node("blob").unwrap().mesh.as_ref().unwrap().morph_targets.len(),
            1
        );
        assert_eq!(res.scene.camera.pos_keys.len(), 2);
        assert_eq!(res.scene.camera.fov_keys.len(), 2);
        assert_eq!(res.scene.camera.track_node.as_deref(), Some("blob"));
        assert!(!dsl_cheat_sheet().is_empty());

        // Incremental mutation + delete
        let res2 = eval_into_scene(
            &mut scene,
            "marker = capsule(0.2, 0.6, 12) | visible(true)\ndelete(wing)",
            &EvalOptions { strict: true },
        )
        .expect("incremental update should succeed");
        assert_eq!(res2.scene.nodes.len(), 7);
        assert!(res2.scene.get_node("marker").unwrap().visible);
        assert!(res2.scene.get_node("wing").is_none());
        assert!(res2.delta_summary.contains("(-1,~1)"));
    }

    #[test]
    fn errors_include_line_numbers() {
        let err = eval_script("a = box(1, 1, 1)\nb = unknown_prim(1)\n", &EvalOptions::default())
            .expect_err("unknown primitive should fail");
        assert!(err.contains("Line 2"), "got error: {err}");
    }

    #[test]
    fn voxels_dsl_palette_fill_clear_slice_and_mat_preservation() {
        let script = r#"
        head = voxels(size=0.5, jitter=0.0) {
            palette {
                b = (0.2, 0.3, 0.8)
                e = (1.0, 0.9, 0.2)
                r = (0.9, 0.2, 0.2)
            }
            color g = (0.2, 0.8, 0.3)
            fill (2, 2, 2)..(0, 0, 0) b hollow=true
            clear (1, 1, 2)..(1, 1, 2)
            set (1, 1, 0) _
            slice z=2 at=(0, 0) [
                "r.r",
                ".e.",
                "..."
            ]
            slice y=3 at=(0, 0) [
                "g.."
            ]
            slice x=3 at=(0, 0) [
                "g",
                "r"
            ]
        } | move(1.0, 0.0, 0.0) | mat("hero_vox", roughness=0.7)
        no_seam = voxels {
            color w = (1, 1, 1)
            set (0, 0, 0) w
        } | mat(voxel_seam=false)
        wall = box(2, 2, 0.2) | mat("wall", color=(0.6, 0.2, 0.15), pattern="brick", color2=(0.8, 0.8, 0.75), scale=4)
        road = box(4, 0.2, 4) | mat("road", color=(0.25, 0.26, 0.3), pattern="cobblestone", color2=(0.05, 0.05, 0.06), scale=6)
        "#;
        let res = eval_script(script, &EvalOptions::default()).expect("voxels DSL should parse");
        let head = res.scene.get_node("head").unwrap().mesh.as_ref().unwrap();
        assert!(!head.colors.is_empty());
        assert_eq!(head.colors.len(), head.positions.len());
        assert!(head.material.voxel_seam);
        assert_eq!(head.material.color, [1.0, 1.0, 1.0]);
        assert!((head.material.roughness - 0.7).abs() < 1e-5);
        // Moved by +1.0 along X: x=0..4 voxels at size=0.5 span [1.0, 3.0]
        let bb = head.bbox();
        assert!((bb.min.x - 1.0).abs() < 1e-5);
        assert!((bb.max.x - 3.0).abs() < 1e-5);
        // Verify slice z=2 row0 ('r' at y=2) and row1 ('e' at y=1) landed on top and middle respectively.
        assert!(head.positions.iter().enumerate().any(|(i, p)| {
            p.z == 1.5 && p.y >= 1.0 && head.colors[i][0] > 0.8 && head.colors[i][1] < 0.3
        }));
        assert!(head.positions.iter().enumerate().any(|(i, p)| {
            p.z == 1.5 && p.y >= 0.5 && p.y <= 1.0 && head.colors[i][0] > 0.8 && head.colors[i][1] > 0.7
        }));
        // Verify explicit voxel_seam=false override.
        let no_seam = res.scene.get_node("no_seam").unwrap().mesh.as_ref().unwrap();
        assert!(!no_seam.material.voxel_seam);
        assert!(matches!(
            res.scene.get_node("wall").unwrap().mesh.as_ref().unwrap().material.pattern,
            ProceduralPattern::Brick { .. }
        ));
        assert!(matches!(
            res.scene.get_node("road").unwrap().mesh.as_ref().unwrap().material.pattern,
            ProceduralPattern::Cobblestone { .. }
        ));
    }

    #[test]
    fn scene_atmosphere_camera_roll_hard_cut_and_anim_visible() {
        let script = r#"
        scene {
            duration = 4.0
            fps = 24
            fog_color = (0.04, 0.05, 0.1)
            fog_start = 6.0
            fog_end = 28.0
            bloom = 0.45
            bloom_threshold = 0.85
            exposure = 1.25
            ambient = (0.2, 0.25, 0.4)
            ambient_intensity = 0.5
        }
        prop = box(1, 1, 1)
        anim prop {
            0.0s -> visible=true ease=step
            1.5s -> visible=0 ease=step
            3.0s -> visible=true
        }
        camera {
            pos = (0, 2, 8)
            target = (0, 1, 0)
            fov = 45
            roll = 3.0
            0.0s -> pos=(0, 2, 8) target=(0, 1, 0) fov=45 roll=-4 ease=step
            2.0s -> pos=(5, 3, 2) target=(0, 1, 0) fov=32 roll=5 ease=linear
        }
        "#;
        let res = eval_script(script, &EvalOptions::default()).expect("atmosphere/camera script");
        let e0 = res.scene.evaluate(0.5);
        assert_eq!(e0.fog_color, Vec3::new(0.04, 0.05, 0.1));
        assert!((e0.fog_start - 6.0).abs() < 1e-5);
        assert!((e0.fog_end - 28.0).abs() < 1e-5);
        assert!((e0.bloom_strength - 0.45).abs() < 1e-5);
        assert!((e0.bloom_threshold - 0.85).abs() < 1e-5);
        assert!((e0.exposure - 1.25).abs() < 1e-5);
        assert_eq!(e0.ambient_color, Vec3::new(0.2, 0.25, 0.4));
        assert!((e0.ambient_intensity - 0.5).abs() < 1e-5);
        assert_eq!(e0.camera.position, Vec3::new(0.0, 2.0, 8.0));
        assert!((e0.camera.fov_deg - 45.0).abs() < 1e-5);
        assert!((e0.camera.roll_deg - (-4.0)).abs() < 1e-5);
        assert_eq!(e0.instances.len(), 1);

        // Just before hard cut at 2.0s: still at shot 1, and prop hidden at t=1.9s
        let e_pre = res.scene.evaluate(1.9);
        assert_eq!(e_pre.camera.position, Vec3::new(0.0, 2.0, 8.0));
        assert!((e_pre.camera.roll_deg - (-4.0)).abs() < 1e-5);
        assert!(e_pre.instances.is_empty());

        // At exact hard cut 2.0s: snapped to shot 2
        let e_cut = res.scene.evaluate(2.0);
        assert_eq!(e_cut.camera.position, Vec3::new(5.0, 3.0, 2.0));
        assert!((e_cut.camera.fov_deg - 32.0).abs() < 1e-5);
        assert!((e_cut.camera.roll_deg - 5.0).abs() < 1e-5);

        // Prop visible again at 3.0s
        let e_end = res.scene.evaluate(3.0);
        assert_eq!(e_end.instances.len(), 1);
    }

    #[test]
    fn audio_dsl_synth_file_aliases_upsert_and_validation() {
        let script = r#"
        audio bgm synth="dark_drone" at=0.0s duration=21.5s volume=0.4 pitch=1.0 pan=-0.25 fade_in=1.0s fade_out=1.5s loop=true
        audio theme file="music.mp3" start=1.5s dur=10.0s vol=0.5 pan=0.35 fade_in=0.5s fade_out=1.0s loop_audio=true
        audio sfx preset="horror_sting" at=4.2s
        "#;
        let mut scene = Scene::new();
        let res = eval_into_scene(&mut scene, script, &EvalOptions::default())
            .expect("audio DSL should parse");
        assert_eq!(res.scene.audio_tracks.len(), 3);

        let bgm = &res.scene.audio_tracks[0];
        assert_eq!(bgm.name, "bgm");
        assert_eq!(bgm.source, AudioSource::Synth("dark_drone".to_string()));
        assert!((bgm.start - 0.0).abs() < 1e-5);
        assert_eq!(bgm.duration, Some(21.5));
        assert!((bgm.volume - 0.4).abs() < 1e-5);
        assert!((bgm.pitch - 1.0).abs() < 1e-5);
        assert!((bgm.pan - (-0.25)).abs() < 1e-5);
        assert!((bgm.fade_in - 1.0).abs() < 1e-5);
        assert!((bgm.fade_out - 1.5).abs() < 1e-5);
        assert!(bgm.loop_audio);

        let theme = &res.scene.audio_tracks[1];
        assert_eq!(theme.name, "theme");
        assert_eq!(theme.source, AudioSource::File("music.mp3".to_string()));
        assert!((theme.start - 1.5).abs() < 1e-5);
        assert_eq!(theme.duration, Some(10.0));
        assert!((theme.volume - 0.5).abs() < 1e-5);
        assert!((theme.pan - 0.35).abs() < 1e-5);
        assert!((theme.fade_in - 0.5).abs() < 1e-5);
        assert!((theme.fade_out - 1.0).abs() < 1e-5);
        assert!(theme.loop_audio);

        let sfx = &res.scene.audio_tracks[2];
        assert_eq!(sfx.source, AudioSource::Synth("horror_sting".to_string()));
        assert!((sfx.start - 4.2).abs() < 1e-5);

        // Upsert by name updates cleanly without duplicates
        let res2 = eval_into_scene(
            &mut scene,
            "audio bgm src=\"drone_v2.wav\" vol=0.75 loop=false",
            &EvalOptions::default(),
        )
        .expect("audio upsert should succeed");
        assert_eq!(res2.scene.audio_tracks.len(), 3);
        let bgm2 = res2
            .scene
            .audio_tracks
            .iter()
            .find(|t| t.name == "bgm")
            .unwrap();
        assert_eq!(bgm2.source, AudioSource::File("drone_v2.wav".to_string()));
        assert!((bgm2.volume - 0.75).abs() < 1e-5);
        assert!(!bgm2.loop_audio);

        // Missing synth= and file= must error with line number
        let err = eval_script("a = box(1,1,1)\naudio broken volume=0.5\n", &EvalOptions::default())
            .expect_err("audio without synth or file should fail");
        assert!(err.contains("Line 2"), "got error: {err}");

        // Both synth= and file= must error with line number
        let err_both = eval_script(
            "audio conflict synth=\"rain\" file=\"rain.wav\"\n",
            &EvalOptions::default(),
        )
        .expect_err("audio with both synth and file should fail");
        assert!(err_both.contains("Line 1"), "got error: {err_both}");
    }
}
