//! Shorter-paths visualizer: terrain painting with undo, start/goal placement, animated
//! Dijkstra / A* / bidirectional Dijkstra / ALT, one or two panes (compare mode).
mod roads;
mod scaling;
mod traffic;
mod scenario;
use scenario::Scenario;

use eframe::egui::{self, Color32, ColorImage, Key, Modifiers, Pos2, Rect, TextureHandle, TextureOptions, Vec2};
use spcore::adaptive::{AdaptiveAStar, AdaptiveState};
use spcore::alt::{Alt, LandmarkStrategy};
use spcore::ara::AraStar;
use spcore::astar::AStar;
use spcore::bidir::BiDijkstra;
use spcore::cch::{Cch, CchSearch};
use spcore::ch::{Ch, ChParams, ChSearch};
use std::sync::atomic::{AtomicUsize, Ordering};
use spcore::gen::{generate, random_map, MapKind};
use spcore::graph::{Cost, INF};
use spcore::es::{EsSearch, EsTree, EsWork, LevelChange, UNREACHED};
use spcore::hpa::{Hpa, HpaSearch, UpdateStats};
use spcore::hublabel::{order_by_ch, order_by_degree, HubLabels, HubQuery};
use spcore::jps::{self, Jps};
use spcore::phast::Phast;
use spcore::lpa::GridLpa;
use spcore::rr_grid::GridRr;
use spcore::phast_grid::{pick_targets, PhastSearch};
use spcore::grid::*;
use spcore::search::{Mark, MarkKind, Search};
use std::sync::Arc;

/// Adds the algorithm explanation from `spcore::about` as a tooltip, if `label` names an algorithm.
pub(crate) fn explain(r: egui::Response, label: &str) -> egui::Response {
    match spcore::about::idea(label) {
        Some(t) => r.on_hover_ui(|ui| {
            ui.set_max_width(420.0);
            ui.label(t);
        }),
        None => r,
    }
}

type Heur = Box<dyn Fn(u32) -> Cost>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Algo {
    Dijkstra,
    AStar,
    Bidir,
    Alt,
    Ch,
    Ara,
    Adaptive,
    Phast,
    Hub,
    Hpa,
    Jps,
    Es,
    Cch,
    Rr,
    Lpa,
}

impl Algo {
    const ALL: [(Algo, &'static str); 15] = [(Algo::Dijkstra, "Dijkstra"), (Algo::Bidir, "Bidirectional"), (Algo::AStar, "A*"), (Algo::Alt, "ALT"), (Algo::Ch, "CH"), (Algo::Ara, "ARA*"), (Algo::Adaptive, "Adaptive A*"), (Algo::Phast, "PHAST / RPHAST"), (Algo::Hub, "Hub labels"), (Algo::Hpa, "HPA*"), (Algo::Jps, "JPS (uniform)"), (Algo::Es, "Even-Shiloach (uniform)"), (Algo::Cch, "Customizable CH"), (Algo::Rr, "Ramalingam-Reps (all cells)"), (Algo::Lpa, "LPA*")];
    fn name(self) -> &'static str {
        Self::ALL.iter().find(|a| a.0 == self).unwrap().1
    }
}

/// Per-pane algorithm parameters.
#[derive(Clone)]
struct Params {
    /// heuristic multiplier in percent (A*, ALT). 100 = exact; above 100 is faster but inexact.
    weight_pct: u32,
    /// among equal f, expand the larger g first
    prefer_larger_g: bool,
    alt_k: usize,
    alt_strategy: LandmarkStrategy,
    /// combine the landmark bound with the octile heuristic (max)
    alt_with_octile: bool,
    /// contraction hierarchy build parameters (a change needs a rebuild)
    ch: ChParams,
    /// stall-on-demand in the CH query
    ch_stall: bool,
    /// ARA*: index into `ARA_LADDER` of the first eps; the schedule is every ladder entry from there down
    ara_start: usize,
    ara_alt: bool,
    /// PHAST pane: restrict to a target set (RPHAST) instead of the one-to-all field
    rphast: bool,
    rphast_k: usize,
    /// targets are the cells nearest the goal (else random cells over the map)
    rphast_cluster: bool,
    rphast_seed: u64,
    /// hub labels: importance order from a contraction hierarchy (else by degree)
    hl_ch_order: bool,
    /// HPA*: cluster size
    hpa_b: usize,
}

/// eps values (percent) ARA* can start from; the schedule is this list from the chosen entry on.
const ARA_LADDER: [u32; 8] = [500, 400, 300, 200, 150, 125, 110, 100];

/// Scale a heuristic by `pct` percent (used in uniform terrain mode).
/// Every passable cell becomes grass and corner cutting is switched off.
fn flatten(g: &mut Grid) {
    for c in g.cells.iter_mut() {
        if *c != WALL {
            *c = GRASS;
        }
    }
    g.corner_cutting = false;
}

fn weigh_u(h: Heur, pct: u64) -> Heur {
    if pct == 100 {
        h
    } else {
        Box::new(move |u| h(u) * pct / 100)
    }
}

fn ara_schedule(start: usize) -> Vec<u32> {
    ARA_LADDER[start.min(ARA_LADDER.len() - 1)..].to_vec()
}

impl Default for Params {
    fn default() -> Self {
        Params { weight_pct: 100, prefer_larger_g: true, alt_k: 16, alt_strategy: LandmarkStrategy::Farthest, alt_with_octile: true, ch: ChParams::default(), ch_stall: true, ara_start: 2, ara_alt: false, rphast: true, rphast_k: 30, rphast_cluster: true, rphast_seed: 1, hl_ch_order: true, hpa_b: 10 }
    }
}

struct AltState {
    alt: Arc<Alt>,
    /// terrain at preprocessing time, to detect cost decreases
    snapshot: Grid,
    k: usize,
    strategy: LandmarkStrategy,
}

/// Order in which new panes get their algorithm: simplest and slowest first, so adding panes
/// during a lecture tells the story from the baseline upwards.
const ALGO_ORDER: [Algo; 5] = [Algo::Dijkstra, Algo::Bidir, Algo::AStar, Algo::Alt, Algo::Ch];

fn default_algo(slot: usize) -> Algo {
    ALGO_ORDER[slot % ALGO_ORDER.len()]
}

/// Distinct colour for any pane number (golden-angle hues, starting at blue).
fn pane_color(slot: usize) -> [u8; 3] {
    let h = (0.6 + slot as f32 * 0.618_034).fract() * 6.0;
    let (s, v) = (0.7, 0.95);
    let f = h - h.floor();
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f)));
    let (r, g, b) = match h as u32 {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    [(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8]
}

fn pane_label(slot: usize) -> String {
    let letter = (b'A' + (slot % 26) as u8) as char;
    if slot < 26 { letter.to_string() } else { format!("{letter}{}", slot / 26) }
}

struct ChState {
    ch: Arc<Ch>,
    /// terrain the hierarchy was built on
    snapshot: Grid,
    params: ChParams,
}

struct ChJob {
    handle: std::thread::JoinHandle<Ch>,
    progress: Arc<AtomicUsize>,
    total: usize,
    snapshot: Grid,
    params: ChParams,
}

/// Hub labels are only built for small maps (labels of ~100 entries per cell).
const HL_MAX_CELLS: usize = 96 * 64;

struct HlState {
    hl: Arc<HubLabels>,
    snapshot: Grid,
    ch_order: bool,
}

struct HlJob {
    handle: std::thread::JoinHandle<HubLabels>,
    progress: Arc<AtomicUsize>,
    total: usize,
    snapshot: Grid,
    ch_order: bool,
}

/// Even-Shiloach tree kept across edits, plus the last update for replaying.
struct EsPane {
    tree: EsTree,
    base: Vec<u32>,
    changes: Vec<LevelChange>,
    work: EsWork,
    kind: &'static str,
}

/// Customizable CH on the grid: the structure depends only on the map size, a terrain edit only
/// re-runs the customization.
struct CchPane {
    cch: Cch,
    snapshot: Grid,
    /// ms of the last customization and how many cells it followed
    custom_ms: f64,
    edits: u32,
    /// ms of a full CH build on the same terrain, if the user timed one (cleared by edits)
    ch_rebuild_ms: Option<f64>,
}

/// Cells above which the CCH and RR panes refuse (they build or repair on the UI thread).
const CCH_MAX_CELLS: usize = 200 * 200;

struct HpaState {
    hpa: Hpa,
    last_update: Option<UpdateStats>,
}

struct Pane {
    cch: Option<CchPane>,
    rr: Option<GridRr>,
    lpa: Option<GridLpa>,
    es: Option<EsPane>,
    /// uniform terrain mode is on (the A* family then gets a heuristic scaled to the uniform cost)
    uniform: bool,
    hpa: Option<HpaState>,
    hl: Option<HlState>,
    hl_job: Option<HlJob>,
    /// why this pane cannot run right now (for example a map that is too large)
    blocked: Option<String>,
    ch: Option<ChState>,
    ch_job: Option<ChJob>,
    color: [u8; 3],
    /// slot is in use (removed panes keep their settings so adding one back restores them)
    active: bool,
    /// not simulated (saves CPU); keeps its last result on screen
    stopped: bool,
    /// not drawn and its settings box is collapsed; still simulated
    hidden: bool,
    algo: Algo,
    params: Params,
    search: Option<Box<dyn Search>>,
    marks: Vec<Mark>,
    overlay_tex: Option<TextureHandle>,
    overlay_dirty: bool,
    alt: Option<AltState>,
    /// Adaptive A*: learned h, kept across searches (and edits) for one goal
    adaptive: Option<Arc<std::sync::Mutex<AdaptiveState>>>,
    /// PHAST sweep structure for `ch` (rebuilt whenever the hierarchy is)
    phast: Option<Arc<Phast>>,
    /// RPHAST targets of the current search (for drawing)
    phast_targets: Vec<u32>,
}

/// "98.20", or "98.20 (+3.1%)" when longer than the best route found by any pane.
fn route_text(cost: Cost, best: Option<Cost>) -> String {
    let len = cost as f64 / 100_000.0;
    match best {
        Some(b) if cost > b => format!("{len:.2} (+{:.1}%)", (cost - b) as f64 * 100.0 / b as f64),
        Some(_) => format!("{len:.2} (best)"),
        None => format!("{len:.2}"),
    }
}

impl Pane {
    /// Length of the route found, once the search has finished.
    fn route(&self) -> Option<Cost> {
        self.search.as_ref().map(|s| s.stats().path_cost).filter(|&c| c < INF)
    }
    fn new(algo: Algo, idx: usize) -> Self {
        Pane { cch: None, rr: None, lpa: None, es: None, uniform: false, hpa: None, hl: None, hl_job: None, blocked: None, ch: None, ch_job: None, color: pane_color(idx), active: idx == 0, stopped: false, hidden: false, algo, params: Params::default(), search: None, marks: Vec::new(), overlay_tex: None, overlay_dirty: true, alt: None, adaptive: None, phast: None, phast_targets: Vec::new() }
    }
    fn reset(&mut self) {
        self.search = None;
        self.overlay_dirty = true;
    }
    /// Create the search if missing. Returns false while a precomputation is still running.
    fn ensure_search(&mut self, grid: &Grid, start: u32, goal: u32) -> bool {
        if self.search.is_some() {
            return true;
        }
        self.blocked = None;
        if self.algo == Algo::Hpa {
            let fresh = self.hpa.as_ref().is_none_or(|h| h.hpa.b != self.params.hpa_b || h.hpa.grid.w != grid.w || h.hpa.grid.h != grid.h);
            if fresh {
                self.hpa = Some(HpaState { hpa: Hpa::build(grid, self.params.hpa_b), last_update: None });
            } else if let Some(st) = &mut self.hpa {
                if st.hpa.grid != *grid {
                    st.last_update = Some(st.hpa.update(grid));
                }
            }
        }
        if self.algo == Algo::Hub {
            if grid.w * grid.h > HL_MAX_CELLS {
                self.blocked = Some(format!("hub labels are limited to {HL_MAX_CELLS} cells (about 96 x 64); this map has {}", grid.w * grid.h));
                return false;
            }
            if !self.hl.as_ref().is_some_and(|h| h.snapshot.w == grid.w && h.snapshot.h == grid.h) {
                self.start_hl_job(grid);
                return false;
            }
        }
        if matches!(self.algo, Algo::Ch | Algo::Phast) && !self.ch_ready(grid) {
            self.start_ch_job(grid);
            return false;
        }
        if self.algo == Algo::Cch {
            if grid.w * grid.h > CCH_MAX_CELLS {
                self.blocked = Some(format!("the Customizable CH pane is limited to {CCH_MAX_CELLS} cells; this map has {}", grid.w * grid.h));
                return false;
            }
            let fresh = self.cch.as_ref().is_none_or(|c| c.snapshot.w != grid.w || c.snapshot.h != grid.h);
            if fresh {
                let mut cch = Cch::for_grid_size(grid.w, grid.h);
                cch.customize(grid);
                let custom_ms = cch.stats.customize_ms;
                self.cch = Some(CchPane { cch, snapshot: grid.clone(), custom_ms, edits: 0, ch_rebuild_ms: None });
            } else if let Some(c) = &mut self.cch {
                if c.snapshot != *grid {
                    c.cch.customize(grid);
                    c.custom_ms = c.cch.stats.customize_ms;
                    c.snapshot = grid.clone();
                    c.edits += 1;
                    c.ch_rebuild_ms = None;
                }
            }
        }
        if self.algo == Algo::Rr {
            if grid.w * grid.h > CCH_MAX_CELLS {
                self.blocked = Some(format!("the Ramalingam-Reps pane is limited to {CCH_MAX_CELLS} cells; this map has {}", grid.w * grid.h));
                return false;
            }
            let fresh = self.rr.as_ref().is_none_or(|r| r.rr.source != start || r.grid().w != grid.w || r.grid().h != grid.h);
            if fresh {
                self.rr = Some(GridRr::new(grid, start));
            } else if let Some(r) = &mut self.rr {
                r.sync(grid);
            }
        }
        if self.algo == Algo::Lpa {
            let fresh = self.lpa.as_ref().is_none_or(|l| l.lpa.start != start || l.lpa.goal != goal || l.grid().w != grid.w || l.grid().h != grid.h);
            if fresh {
                self.lpa = Some(GridLpa::new(grid, start, goal));
            } else if let Some(l) = &mut self.lpa {
                l.sync(grid);
            }
        }
        if self.algo == Algo::Jps {
            if let Err(m) = jps::applicable(grid) {
                self.blocked = Some(m);
                return false;
            }
        }
        if self.algo == Algo::Es {
            if jps::uniform_cost(grid).is_none() {
                self.blocked = Some("Even-Shiloach needs an unweighted graph: switch on uniform terrain (Map & edit)".into());
                return false;
            }
            let reuse = self.es.as_ref().is_some_and(|e| e.tree.source == start && e.tree.grid.w == grid.w && e.tree.grid.h == grid.h);
            if reuse && self.es.as_ref().unwrap().tree.grid == *grid {
                // nothing changed: replay the last update
            } else if reuse && self.es.as_ref().unwrap().tree.only_deletions(grid) {
                let e = self.es.as_mut().unwrap();
                let base = e.tree.level.clone();
                if let Some((changes, work)) = e.tree.update(grid) {
                    e.base = base;
                    e.changes = changes;
                    e.work = work;
                    e.kind = "update after deletions (Even-Shiloach)";
                }
            } else {
                let kind = if self.es.is_none() { "build (BFS from the start)" } else { "rebuild from scratch (a wall was removed, or the start moved: the algorithm only handles deletions)" };
                let (tree, changes, work) = EsTree::build(grid, start);
                self.es = Some(EsPane { base: vec![UNREACHED; grid.cells.len()], tree, changes, work, kind });
            }
        }
        let g = Arc::new(grid.clone());
        let w = self.params.weight_pct as u64;
        // uniform terrain mode: scale the octile heuristic to the uniform cost so A* is not handicapped
        let uscale = if self.uniform { jps::uniform_cost(grid).map_or(100, |t| t as u64 * 100 / T_MIN) } else { 100 };
        let weigh = move |h: Heur| -> Heur {
            let w = w * uscale / 100;
            if w == 100 {
                h
            } else {
                Box::new(move |u| h(u) * w / 100)
            }
        };
        let s: Box<dyn Search> = match self.algo {
            Algo::Dijkstra => {
                let mut a = AStar::new(g, start, goal, Box::new(|_| 0u64) as Heur);
                a.prefer_larger_g = self.params.prefer_larger_g;
                Box::new(a)
            }
            Algo::AStar => {
                let mut a = AStar::new(g, start, goal, weigh(Box::new(grid.heuristic_owned(goal))));
                a.prefer_larger_g = self.params.prefer_larger_g;
                Box::new(a)
            }
            Algo::Bidir => Box::new(BiDijkstra::new(g, start, goal)),
            Algo::Adaptive => {
                let st = self.adaptive.get_or_insert_with(|| Arc::new(std::sync::Mutex::new(AdaptiveState::new(grid, goal)))).clone();
                Box::new(AdaptiveAStar::new(g, start, goal, st))
            }
            Algo::Jps => Box::new(Jps::new(g, start, goal)),
            Algo::Cch => Box::new(CchSearch::new(&self.cch.as_ref().unwrap().cch, start, goal, self.params.ch_stall)),
            Algo::Rr => Box::new(self.rr.as_ref().unwrap().replay()),
            Algo::Lpa => Box::new(self.lpa.as_ref().unwrap().replay()),
            Algo::Es => {
                let e = self.es.as_ref().unwrap();
                Box::new(EsSearch::new(e.base.clone(), &e.tree, e.changes.clone(), e.work.clone(), e.kind, goal))
            }
            Algo::Hpa => Box::new(HpaSearch::new(&self.hpa.as_ref().unwrap().hpa, start, goal)),
            Algo::Hub => Box::new(HubQuery::new(self.hl.as_ref().unwrap().hl.clone(), start, goal)),
            Algo::Phast => {
                let ch = self.ch.as_ref().unwrap().ch.clone();
                let ph = self.phast.get_or_insert_with(|| Arc::new(Phast::new(&ch))).clone();
                self.phast_targets.clear();
                if self.params.rphast {
                    self.phast_targets = pick_targets(grid, goal, self.params.rphast_k, self.params.rphast_cluster, self.params.rphast_seed);
                }
                let t = self.params.rphast.then_some(&self.phast_targets[..]);
                Box::new(PhastSearch::new(ch, &ph, start, goal, t))
            }
            Algo::Ara => {
                let octile = weigh_u(Box::new(grid.heuristic_owned(goal)), uscale);
                let h: Heur = if self.params.ara_alt {
                    self.ensure_alt(grid);
                    let alt = self.alt.as_ref().unwrap().alt.clone();
                    Box::new(alt.heuristic(goal, octile))
                } else {
                    octile
                };
                Box::new(AraStar::new(g, start, goal, h, ara_schedule(self.params.ara_start)))
            }
            Algo::Ch => Box::new(ChSearch::new(self.ch.as_ref().unwrap().ch.clone(), start, goal, self.params.ch_stall)),
            Algo::Alt => {
                self.ensure_alt(grid);
                let alt = self.alt.as_ref().unwrap().alt.clone();
                let base: Heur = if self.params.alt_with_octile { Box::new(grid.heuristic_owned(goal)) } else { Box::new(|_| 0) };
                let h: Heur = Box::new(alt.heuristic(goal, base));
                let mut a = AStar::new(g, start, goal, weigh(h));
                a.prefer_larger_g = self.params.prefer_larger_g;
                Box::new(a)
            }
        };
        self.search = Some(s);
        self.overlay_dirty = true;
        true
    }

    fn ch_ready(&self, grid: &Grid) -> bool {
        self.ch.as_ref().is_some_and(|c| c.snapshot.w == grid.w && c.snapshot.h == grid.h)
    }

    /// The hierarchy was built on different terrain: queries answer for the old map.
    fn ch_stale(&self, grid: &Grid) -> bool {
        self.ch.as_ref().is_some_and(|c| c.snapshot != *grid)
    }

    fn start_ch_job(&mut self, grid: &Grid) {
        if self.ch_job.is_some() {
            return;
        }
        let snapshot = grid.clone();
        let params = self.params.ch.clone();
        let progress = Arc::new(AtomicUsize::new(0));
        let (g, pr, prm) = (snapshot.clone(), progress.clone(), params.clone());
        let handle = std::thread::spawn(move || Ch::build_with_progress(&g, prm, |d, _| pr.store(d, Ordering::Relaxed)));
        self.ch_job = Some(ChJob { handle, progress, total: grid.w * grid.h, snapshot, params });
    }

    fn start_hl_job(&mut self, grid: &Grid) {
        if self.hl_job.is_some() {
            return;
        }
        let snapshot = grid.clone();
        let ch_order = self.params.hl_ch_order;
        let progress = Arc::new(AtomicUsize::new(0));
        let (g, pr) = (snapshot.clone(), progress.clone());
        let handle = std::thread::spawn(move || {
            let order = if ch_order { order_by_ch(&Ch::build(&g, ChParams::default())) } else { order_by_degree(&g, 1) };
            HubLabels::build_with_progress(&g, &order, |k| pr.store(k, Ordering::Relaxed))
        });
        self.hl_job = Some(HlJob { handle, progress, total: grid.w * grid.h, snapshot, ch_order });
    }

    fn poll_hl_job(&mut self) -> bool {
        if self.hl_job.as_ref().is_some_and(|j| j.handle.is_finished()) {
            let job = self.hl_job.take().unwrap();
            if let Ok(hl) = job.handle.join() {
                self.hl = Some(HlState { hl: Arc::new(hl), snapshot: job.snapshot, ch_order: job.ch_order });
                self.reset();
            }
            return true;
        }
        false
    }

    fn hl_stale(&self, grid: &Grid) -> bool {
        self.hl.as_ref().is_some_and(|h| h.snapshot != *grid)
    }

    /// Collect a finished background build. Returns true if one finished.
    fn poll_ch_job(&mut self) -> bool {
        if self.ch_job.as_ref().is_some_and(|j| j.handle.is_finished()) {
            let job = self.ch_job.take().unwrap();
            if let Ok(ch) = job.handle.join() {
                self.ch = Some(ChState { ch: Arc::new(ch), snapshot: job.snapshot, params: job.params });
                self.phast = None;
                self.reset();
            }
            return true;
        }
        false
    }

    /// (Re)build landmark tables if missing or if k / strategy changed.
    fn ensure_alt(&mut self, grid: &Grid) {
        let ok = self.alt.as_ref().is_some_and(|a| a.k == self.params.alt_k && a.strategy == self.params.alt_strategy && a.snapshot.w == grid.w && a.snapshot.h == grid.h);
        if !ok {
            self.rebuild_alt(grid);
        }
    }
    fn rebuild_alt(&mut self, grid: &Grid) {
        let alt = Alt::build(grid, self.params.alt_k, self.params.alt_strategy, true);
        self.alt = Some(AltState { alt: Arc::new(alt), snapshot: grid.clone(), k: self.params.alt_k, strategy: self.params.alt_strategy });
        self.reset();
    }
    fn alt_stale(&self, grid: &Grid) -> bool {
        self.alt.as_ref().is_some_and(|a| a.snapshot.w != grid.w || a.snapshot.h != grid.h || costs_decreased(&a.snapshot, grid))
    }
}

enum Edit {
    /// (cell, old, new)
    Cells(Vec<(u32, u16, u16)>),
    Endpoints { from: (u32, u32), to: (u32, u32) },
    /// a whole-map change; undo and redo swap this with the current state
    Map(Box<(Grid, u32, u32)>),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Grid,
    Roads,
    Traffic,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Algo,
    Edit,
    View,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tool {
    Paint,
    SetStart,
    SetGoal,
    /// show the hub label of the clicked cell
    Inspect,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Drag {
    None,
    Start,
    Goal,
    Paint,
    Pan,
    Inspect,
}

struct App {
    grid: Grid,
    start: u32,
    goal: u32,
    panes: Vec<Pane>,
    /// draw all visible panes on one map instead of side by side
    overlaid: bool,
    tool: Tool,
    mode: Mode,
    roads: Option<roads::RoadView>,
    traffic: Option<traffic::TrafficView>,
    /// debugging aid: VIZ_MODE / VIZ_DEMO / VIZ_SCREENSHOT environment variables
    dbg: DebugHook,
    tab: Tab,
    scn: Option<Scenario>,
    /// scenario: the robot senses only within `fog_radius` cells (unknown cells assumed grass)
    fog: bool,
    fog_radius: u32,
    run_after_precompute: bool,
    running: bool,
    speed: f32,
    brush: u16,
    brush_size: usize,
    drag: Drag,
    drag_pane: usize,
    last_cell: Option<(i32, i32)>,
    /// cell whose hub label is drawn
    inspect: Option<u32>,
    // undo
    undo: Vec<Edit>,
    redo: Vec<Edit>,
    stroke: Vec<(u32, u16, u16)>,
    endpoints_before: (u32, u32),
    // view
    zoom: f32,
    pan: Vec2,
    show_closed: bool,
    show_frontier: bool,
    show_path: bool,
    show_landmarks: bool,
    show_rank: bool,
    show_field: bool,
    /// uniform terrain mode: every passable cell costs the same (JPS, Even-Shiloach)
    uniform: bool,
    show_hpa: bool,
    show_hpa_intra: bool,
    show_shortcuts: bool,
    shortcut_cap: usize,
    gen_w: usize,
    gen_h: usize,
    gen_walls: usize,
    gen_seed: u64,
    gen_kind: MapKind,
    file_path: String,
    file_msg: String,
    terrain_tex: Option<TextureHandle>,
    terrain_dirty: bool,
}

impl App {
    fn new() -> Self {
        let mut a = App {
            start: 0,
            goal: 0,
            grid: random_map(96, 64, 1, 15),
            panes: vec![Pane::new(default_algo(0), 0)],
            mode: Mode::Grid,
            roads: None,
            traffic: None,
            dbg: DebugHook::from_env(),
            tab: Tab::Algo,
            overlaid: false,
            tool: Tool::Paint,
            scn: None,
            fog: false,
            fog_radius: 6,
            run_after_precompute: false,
            running: false,
            speed: 1.5,
            brush: WALL,
            brush_size: 2,
            drag: Drag::None,
            drag_pane: 0,
            last_cell: None,
            inspect: None,
            undo: Vec::new(),
            redo: Vec::new(),
            stroke: Vec::new(),
            endpoints_before: (0, 0),
            zoom: 1.0,
            pan: Vec2::ZERO,
            show_closed: true,
            show_frontier: true,
            show_path: true,
            show_landmarks: true,
            show_rank: true,
            show_field: true,
            uniform: false,
            show_hpa: true,
            show_hpa_intra: false,
            show_shortcuts: false,
            shortcut_cap: 2000,
            gen_w: 96,
            gen_h: 64,
            gen_walls: 15,
            gen_seed: 1,
            gen_kind: MapKind::RandomWalls,
            file_path: "map.txt".into(),
            file_msg: String::new(),
            terrain_tex: None,
            terrain_dirty: true,
        };
        a.place_default_endpoints();
        a
    }

    fn place_default_endpoints(&mut self) {
        let (w, h) = (self.grid.w, self.grid.h);
        self.start = self.grid.id(w / 8, h / 2);
        self.goal = self.grid.id(w - 1 - w / 8, h / 2);
        for id in [self.start, self.goal] {
            let (x, y) = self.grid.xy(id);
            if self.grid.terrain(id) == WALL {
                self.grid.set(x, y, GRASS);
            }
        }
    }

    fn reset_all(&mut self) {
        self.running = false;
        for p in &mut self.panes {
            p.reset();
        }
    }

    fn new_scenario(&self) -> Scenario {
        Scenario::new(&self.grid, self.start, self.goal, self.fog.then_some(self.fog_radius))
    }

    fn restart_scenario(&mut self) {
        if let Some(old) = &self.scn {
            let rate = old.rate; // a restart keeps the robot speed
            let mut s = self.new_scenario();
            s.rate = rate;
            self.scn = Some(s);
            self.panes[0].overlay_dirty = true;
        }
    }

    fn tick_scenario(&mut self) {
        if let Some(mut s) = self.scn.take() {
            if s.compatible(&self.grid) {
                s.tick(&self.grid);
            } else {
                let rate = s.rate;
                s = self.new_scenario();
                s.rate = rate;
            }
            self.scn = Some(s);
            self.panes[0].overlay_dirty = true;
        }
    }

    fn toggle_play(&mut self) {
        if let Some(s) = &mut self.scn {
            s.running = !s.running;
        } else {
            self.running = !self.running;
        }
    }

    fn do_step(&mut self) {
        if self.scn.is_some() {
            self.tick_scenario();
        } else {
            self.running = false;
            self.advance(1);
        }
    }

    /// Forget all precomputed data (ALT tables, CH hierarchies), so the next run includes the
    /// preprocessing time: a race where precomputation counts.
    fn clean_reset(&mut self) {
        for p in &mut self.panes {
            p.ch = None;
            p.phast = None;
            p.hl = None;
            p.hl_job = None;
            p.hpa = None;
            p.ch_job = None; // a running build keeps going in the background but its result is dropped
            p.alt = None;
            p.reset();
        }
        self.running = false;
    }

    /// Build everything the active panes need now, so a following run shows queries only.
    fn precompute(&mut self) {
        let grid = self.grid.clone();
        for p in self.panes.iter_mut().filter(|p| p.active) {
            let alt_outdated = p.alt.as_ref().is_none_or(|a| a.snapshot != grid || a.k != p.params.alt_k || a.strategy != p.params.alt_strategy);
            let ch_outdated = p.ch.is_none() || p.ch_stale(&grid);
            match p.algo {
                Algo::Alt if alt_outdated => p.rebuild_alt(&grid),
                Algo::Ch | Algo::Phast if ch_outdated => p.start_ch_job(&grid),
                Algo::Hub if (p.hl.is_none() || p.hl_stale(&grid)) && grid.w * grid.h <= HL_MAX_CELLS => p.start_hl_job(&grid),
                _ => {}
            }
            p.reset();
        }
        self.running = false;
    }

    /// Progress text of running precomputations, if any.
    fn precompute_status(&self) -> Option<String> {
        let jobs: Vec<String> = self
            .panes
            .iter()
            .filter(|p| p.active)
            .filter_map(|p| p.ch_job.as_ref().map(|j| format!("CH {}%", j.progress.load(Ordering::Relaxed) * 100 / j.total.max(1))))
            .collect();
        let mut jobs = jobs;
        jobs.extend(self.panes.iter().filter(|p| p.active).filter_map(|p| p.hl_job.as_ref().map(|j| format!("hub labels {}%", j.progress.load(Ordering::Relaxed) * 100 / j.total.max(1)))));
        (!jobs.is_empty()).then(|| format!("precomputing: {}", jobs.join(", ")))
    }

    fn do_reset(&mut self) {
        if self.scn.is_some() {
            self.restart_scenario();
        } else {
            self.reset_all();
        }
    }

    /// Panes that are in use and not hidden.
    fn shown(&self) -> Vec<usize> {
        (0..self.panes.len()).filter(|&i| self.panes[i].active && !self.panes[i].hidden).collect()
    }

    /// Shortest route found so far by any active pane.
    fn best_route(&self) -> Option<Cost> {
        self.panes.iter().filter(|p| p.active).filter_map(|p| p.route()).min()
    }

    fn advance(&mut self, steps: usize) {
        let (grid, start, goal) = (&self.grid, self.start, self.goal);
        let uniform = self.uniform;
        let mut any = false;
        for p in self.panes.iter_mut().filter(|p| p.active && !p.stopped) {
            p.uniform = uniform;
            if !p.ensure_search(grid, start, goal) {
                any |= p.blocked.is_none(); // still precomputing
                continue;
            }
            let s = p.search.as_mut().unwrap();
            for _ in 0..steps {
                if !s.step() {
                    break;
                }
            }
            p.overlay_dirty = true;
            any |= !s.finished();
        }
        self.running = self.running && any;
    }

    fn run_to_end(&mut self) {
        let uniform = self.uniform;
        for p in self.panes.iter_mut().filter(|p| p.active && !p.stopped) {
            p.uniform = uniform;
            if p.ensure_search(&self.grid, self.start, self.goal) {
                p.search.as_mut().unwrap().run();
                p.overlay_dirty = true;
            }
        }
        self.running = false;
    }

    // ---- undo / redo ----
    fn push_edit(&mut self, e: Edit) {
        self.undo.push(e);
        if self.undo.len() > 300 {
            self.undo.remove(0);
        }
        self.redo.clear();
    }

    fn apply(&mut self, e: Edit, undoing: bool) -> Edit {
        self.terrain_dirty = true;
        self.reset_all();
        match e {
            Edit::Cells(cells) => {
                for &(id, old, new) in &self.order(&cells, undoing) {
                    let (x, y) = self.grid.xy(id);
                    self.grid.set(x, y, if undoing { old } else { new });
                }
                Edit::Cells(cells)
            }
            Edit::Endpoints { from, to } => {
                let (s, g) = if undoing { from } else { to };
                self.start = s;
                self.goal = g;
                Edit::Endpoints { from, to }
            }
            Edit::Map(b) => {
                let (g, s, t) = *b;
                let old = (std::mem::replace(&mut self.grid, g), self.start, self.goal);
                self.start = s;
                self.goal = t;
                Edit::Map(Box::new(old))
            }
        }
    }

    fn order(&self, cells: &[(u32, u16, u16)], undoing: bool) -> Vec<(u32, u16, u16)> {
        if undoing {
            cells.iter().rev().copied().collect()
        } else {
            cells.to_vec()
        }
    }

    fn do_undo(&mut self) {
        if let Some(e) = self.undo.pop() {
            let e = self.apply(e, true);
            self.redo.push(e);
        }
    }
    fn do_redo(&mut self) {
        if let Some(e) = self.redo.pop() {
            let e = self.apply(e, false);
            self.undo.push(e);
        }
    }

    /// Replace the whole map (new map / corner-cutting toggle), undoably.
    fn replace_map(&mut self, mut new_grid: Grid, keep_endpoints: bool) {
        let old = Box::new((self.grid.clone(), self.start, self.goal));
        if self.uniform {
            let cc = new_grid.corner_cutting;
            flatten(&mut new_grid);
            new_grid.corner_cutting = cc;
        }
        self.grid = new_grid;
        if !keep_endpoints {
            self.place_default_endpoints();
        }
        self.terrain_dirty = true;
        self.reset_all();
        self.push_edit(Edit::Map(old));
    }

    fn end_stroke(&mut self) {
        if !self.stroke.is_empty() {
            let s = std::mem::take(&mut self.stroke);
            self.push_edit(Edit::Cells(s));
        }
        let now = (self.start, self.goal);
        if now != self.endpoints_before && self.drag != Drag::Paint {
            self.push_edit(Edit::Endpoints { from: self.endpoints_before, to: now });
        }
    }

    // ---- geometry ----
    fn cell_size(&self, rect: Rect) -> f32 {
        (rect.width() / self.grid.w as f32).min(rect.height() / self.grid.h as f32) * self.zoom
    }
    fn origin(&self, rect: Rect) -> Pos2 {
        let cs = self.cell_size(rect);
        let size = Vec2::new(cs * self.grid.w as f32, cs * self.grid.h as f32);
        rect.center() - size / 2.0 + self.pan
    }
    fn cell_at(&self, rect: Rect, p: Pos2) -> (i32, i32) {
        let cs = self.cell_size(rect);
        let o = self.origin(rect);
        (((p.x - o.x) / cs).floor() as i32, ((p.y - o.y) / cs).floor() as i32)
    }
    fn in_grid(&self, c: (i32, i32)) -> bool {
        c.0 >= 0 && c.1 >= 0 && (c.0 as usize) < self.grid.w && (c.1 as usize) < self.grid.h
    }

    fn paint_at(&mut self, c: (i32, i32), mut terrain: u16) {
        if self.uniform && terrain != WALL {
            terrain = GRASS;
        }
        let r = self.brush_size as i32 - 1;
        for dy in -r..=r {
            for dx in -r..=r {
                let (x, y) = (c.0 + dx, c.1 + dy);
                if !self.in_grid((x, y)) {
                    continue;
                }
                let id = self.grid.id(x as usize, y as usize);
                if terrain == WALL && (id == self.start || id == self.goal || self.scn.as_ref().is_some_and(|s| s.robot == id)) {
                    continue;
                }
                let old = self.grid.terrain(id);
                if old != terrain {
                    self.stroke.push((id, old, terrain));
                    self.grid.set(x as usize, y as usize, terrain);
                    self.terrain_dirty = true;
                    self.reset_all();
                }
            }
        }
    }

    fn rebuild_terrain(&mut self, ctx: &egui::Context) {
        let pix: Vec<Color32> = self
            .grid
            .cells
            .iter()
            .map(|&t| {
                let c = PALETTE.iter().find(|p| p.1 == t).map(|p| p.2).unwrap_or([255, 0, 255]);
                Color32::from_rgb(c[0], c[1], c[2])
            })
            .collect();
        let img = ColorImage { size: [self.grid.w, self.grid.h], pixels: pix };
        self.terrain_tex = Some(ctx.load_texture("terrain", img, TextureOptions::NEAREST));
        self.terrain_dirty = false;
    }

    fn rebuild_overlay(&mut self, ctx: &egui::Context, i: usize) {
        let (w, h) = (self.grid.w, self.grid.h);
        let (sc, sf) = (self.show_closed, self.show_frontier);
        if i == 0 {
            if let Some(scn) = &self.scn {
                let d = &scn.dstar;
                let mut pix = vec![Color32::TRANSPARENT; w * h];
                for (v, px) in pix.iter_mut().enumerate() {
                    let fresh = d.expanded_in[v] == d.batch && d.stats.expanded > 0;
                    let fogged = scn.fog.as_ref().is_some_and(|f| !f.seen[v]);
                    *px = match d.state(v as u32) {
                        spcore::dstar::VState::Unseen | spcore::dstar::VState::Consistent if fogged => Color32::from_rgba_unmultiplied(0, 0, 0, 150),
                        spcore::dstar::VState::Unseen => Color32::TRANSPARENT,
                        _ if fresh => Color32::from_rgba_unmultiplied(255, 255, 255, 200),
                        spcore::dstar::VState::Consistent => Color32::from_rgba_unmultiplied(0, 170, 170, 90),
                        spcore::dstar::VState::Over => Color32::from_rgba_unmultiplied(255, 220, 0, 190),
                        spcore::dstar::VState::Under => Color32::from_rgba_unmultiplied(255, 40, 40, 200),
                    };
                }
                let img = ColorImage { size: [w, h], pixels: pix };
                self.panes[0].overlay_tex = Some(ctx.load_texture("overlay0", img, TextureOptions::NEAREST));
                self.panes[0].overlay_dirty = false;
                return;
            }
        }
        let alpha = if self.overlaid { 80 } else { 160 };
        let open_alpha = if self.overlaid { 140 } else { 230 };
        let show_rank = self.show_rank;
        let show_field = self.show_field;
        let grid = &self.grid;
        let pane = &mut self.panes[i];
        let col = pane.color;
        let mut pix = vec![Color32::TRANSPARENT; w * h];
        if let (true, Algo::Cch, Some(c)) = (show_rank, pane.algo, &pane.cch) {
            if c.cch.n == w * h {
                let n = c.cch.n.max(1) as f32;
                for (v, px) in pix.iter_mut().enumerate() {
                    if grid.cells[v] != WALL {
                        let t = c.cch.rank[v] as f32 / n;
                        *px = Color32::from_rgba_unmultiplied((40.0 + 215.0 * t) as u8, (10.0 + 220.0 * t * t) as u8, (90.0 * (1.0 - t)) as u8 + 20, 140);
                    }
                }
            }
        }
        if let (true, Algo::Ch, Some(c)) = (show_rank, pane.algo, &pane.ch) {
            if c.ch.n == w * h {
                let n = c.ch.n.max(1) as f32;
                for (v, px) in pix.iter_mut().enumerate() {
                    if grid.cells[v] != WALL {
                        let t = c.ch.rank[v] as f32 / n;
                        // dark purple -> bright yellow
                        *px = Color32::from_rgba_unmultiplied((40.0 + 215.0 * t) as u8, (10.0 + 220.0 * t * t) as u8, (90.0 * (1.0 - t)) as u8 + 20, 140);
                    }
                }
            }
        }
        let algo = pane.algo;
        let mut has_field = false;
        if let Some(s) = pane.search.as_ref().filter(|_| show_field) {
            if let Some(f) = s.field() {
                let max = f.iter().copied().filter(|v| v.is_finite()).fold(0.0f32, f32::max).max(1e-6);
                for (px, &v) in pix.iter_mut().zip(&f) {
                    if v.is_finite() {
                        let t = (v / max).clamp(0.0, 1.0);
                        // distance fields get iso-bands so the shape of the field is readable
                        let band = if matches!(pane.algo, Algo::Phast | Algo::Es) { 0.7 + 0.3 * (t * 20.0).fract() } else { 1.0 };
                        *px = Color32::from_rgba_unmultiplied(((60.0 + 195.0 * t) * band) as u8, ((20.0 + 60.0 * t) * band) as u8, ((160.0 * (1.0 - t * 0.5)) * band) as u8, 170);
                        has_field = true;
                    }
                }
            }
        }
        let alpha = if has_field { alpha.min(60) } else { alpha };
        if let Some(s) = &pane.search {
            s.marks(&mut pane.marks);
            for (px, m) in pix.iter_mut().zip(&pane.marks) {
                let [r, g, b] = col;
                let shade = |t: f32| 0.45 + 0.55 * t; // later settled = brighter
                let mix = |c: u8| ((c as u16 + 255) / 2) as u8;
                *px = match m.kind {
                    MarkKind::Closed if sc && algo == Algo::Es => Color32::from_rgba_unmultiplied(255, 255, 255, 235),
                    MarkKind::Closed if sc => {
                        let k = shade(m.t);
                        Color32::from_rgba_unmultiplied((r as f32 * k) as u8, (g as f32 * k) as u8, (b as f32 * k) as u8, alpha)
                    }
                    // the PHAST sweep touches every cell in rank order (scattered): with the heat map on it would hide it
                    MarkKind::ClosedBack if sc && !(has_field && algo == Algo::Phast) => {
                        let k = shade(m.t);
                        Color32::from_rgba_unmultiplied((b as f32 * k) as u8, (r as f32 * k) as u8, (g as f32 * k) as u8, alpha)
                    }
                    MarkKind::Open if sf => Color32::from_rgba_unmultiplied(mix(r), mix(g), mix(b), open_alpha),
                    MarkKind::OpenBack if sf => Color32::from_rgba_unmultiplied(mix(b), mix(r), mix(g), open_alpha),
                    _ => *px,
                };
            }
        }
        let img = ColorImage { size: [w, h], pixels: pix };
        pane.overlay_tex = Some(ctx.load_texture(format!("overlay{i}"), img, TextureOptions::NEAREST));
        pane.overlay_dirty = false;
    }

    // ---- UI ----
    fn header(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.heading("Shorter paths");
            ui.selectable_value(&mut self.mode, Mode::Grid, "Terrain grid");
            ui.selectable_value(&mut self.mode, Mode::Roads, "Road networks");
            ui.selectable_value(&mut self.mode, Mode::Traffic, "City traffic");
        });
        ui.separator();
    }

    fn side_panel(&mut self, ui: &mut egui::Ui) {
        if self.mode == Mode::Traffic {
            let r = self.traffic.get_or_insert_with(traffic::TrafficView::new);
            r.side(ui);
            return;
        }
        if self.mode == Mode::Roads {
            let r = self.roads.get_or_insert_with(roads::RoadView::new);
            r.side(ui);
            return;
        }
        ui.horizontal(|ui| {
            let playing = self.scn.as_ref().map_or(self.running, |s| s.running);
            let label = if playing { "Pause" } else { "Play" };
            if ui.button(label).clicked() {
                self.toggle_play();
            }
            if ui.button("Step").clicked() {
                self.do_step();
            }
            if ui.button("Run to end").clicked() {
                if self.scn.is_some() {
                    for _ in 0..100_000 {
                        if self.scn.as_ref().is_some_and(|s| s.arrived()) {
                            break;
                        }
                        self.tick_scenario();
                    }
                } else {
                    self.run_to_end();
                }
            }
            if ui.button("Reset").clicked() {
                self.do_reset();
            }
        });
        if self.scn.is_none() {
            ui.horizontal(|ui| {
                if ui.button("Clean reset").on_hover_text("also forget precomputed data (ALT landmarks, CH): the next run includes the precomputation time").clicked() {
                    self.clean_reset();
                }
                if ui.button("Precompute").on_hover_text("build ALT landmarks / CH for all panes now, so the next run shows queries only").clicked() {
                    self.precompute();
                }
                if let Some(t) = self.precompute_status() {
                    ui.label(t);
                }
            });
        }
        ui.add(egui::Slider::new(&mut self.speed, 0.0..=4.0).text("speed (10^x /frame)"));
        ui.label("Space play/pause, S step, R reset, Ctrl+Z undo, Ctrl+Shift+Z redo");
        ui.horizontal(|ui| {
            if ui.add_enabled(!self.undo.is_empty(), egui::Button::new("Undo")).clicked() {
                self.do_undo();
            }
            if ui.add_enabled(!self.redo.is_empty(), egui::Button::new("Redo")).clicked() {
                self.do_redo();
            }
            ui.label(format!("{} / {}", self.undo.len(), self.redo.len()));
        });

        if self.scn.is_none() {
            self.work_compared(ui);
        }
        ui.separator();
        ui.horizontal(|ui| {
            for (t, n) in [(Tab::Algo, "Algorithms"), (Tab::Edit, "Map & edit"), (Tab::View, "View")] {
                ui.selectable_value(&mut self.tab, t, n);
            }
        });
        ui.separator();
        match self.tab {
            Tab::Algo => {
                let mut on = self.scn.is_some();
                if explain(ui.checkbox(&mut on, "D* Lite scenario (robot walks while you edit)"), "D* Lite").changed() {
                    self.scn = on.then(|| self.new_scenario());
                    self.overlaid = false;
                    self.running = false;
                    self.panes[0].overlay_dirty = true;
                }
                if self.scn.is_some() {
                    self.scenario_panel(ui);
                } else {
                    self.panes_panel(ui);
                }
            }
            Tab::Edit => self.edit_panel(ui),
            Tab::View => self.view_panel(ui),
        }
    }

    /// Compact comparison of the active panes; shown above the tabs so it never needs scrolling.
    fn work_compared(&mut self, ui: &mut egui::Ui) {
        let best = self.best_route();
        let active: Vec<usize> = (0..self.panes.len()).filter(|&i| self.panes[i].active).collect();
        if active.len() < 2 {
            return;
        }
        ui.separator();
        ui.strong("Work compared");
        let ex: Vec<u64> = active.iter().map(|&i| self.panes[i].search.as_ref().map_or(0, |s| s.stats().expanded)).collect();
        let max = ex.iter().copied().max().unwrap_or(0).max(1);
        for (k, &i) in active.iter().enumerate() {
            let p = &self.panes[i];
            let c = p.color;
            let frac = ex[k] as f32 / max as f32;
            let ratio = if ex[k] > 0 { format!("{} ({:.1}x fewer)", ex[k], max as f64 / ex[k] as f64) } else { "-".into() };
            let route = p.route().map_or(String::new(), |r| format!(", route {}", route_text(r, best)));
            explain(ui.add(egui::ProgressBar::new(frac).fill(Color32::from_rgb(c[0], c[1], c[2])).text(format!("{}: {}{}", p.algo.name(), ratio, route))), p.algo.name());
        }
    }

    fn scenario_panel(&mut self, ui: &mut egui::Ui) {
        let mut restart = ui.checkbox(&mut self.fog, "fog of war (the robot senses only nearby cells)").changed();
        if self.fog {
            restart |= ui.add(egui::Slider::new(&mut self.fog_radius, 1..=30).text("sensor radius")).changed();
            ui.weak("Unknown cells are assumed to be grass. The map you paint is the truth: the robot learns an edit only when it comes within range (dark cells = not seen yet).");
        }
        if restart {
            self.restart_scenario();
        }
        let pending = self.scn.as_ref().map_or(0, |s| s.pending(&self.grid));
        let Some(s) = &mut self.scn else { return };
        ui.add(egui::Slider::new(&mut s.rate, 1.0..=60.0).text("robot steps / s"));
        ui.label(format!("pending edited cells: {pending} (applied at the next robot step)"));
        let status = if s.arrived() {
            "arrived"
        } else if s.no_path() {
            "no known path (robot waits)"
        } else {
            "walking"
        };
        ui.label(format!("status: {status}; walked cost {:.2}; remaining {:.2}", s.walked as f64 / 100_000.0, s.dstar.start_distance().min(INF) as f64 / 100_000.0));
        ui.separator();
        ui.strong("Expanded cells: D* Lite vs A* from scratch");
        let last = s.log.last();
        egui::Grid::new("scn_stats").striped(true).show(ui, |ui| {
            ui.label("");
            ui.strong("initial");
            ui.strong("last edit");
            ui.strong("total (edits)");
            ui.end_row();
            ui.label("D* Lite");
            ui.monospace(s.init_dstar.to_string());
            ui.monospace(last.map_or("-".into(), |b| b.dstar.to_string()));
            ui.monospace(s.d_total.to_string());
            ui.end_row();
            ui.label("A* rerun");
            ui.monospace(s.init_astar.to_string());
            ui.monospace(last.map_or("-".into(), |b| b.astar.to_string()));
            ui.monospace(s.a_total.to_string());
            ui.end_row();
        });
        if s.d_total > 0 {
            ui.label(format!("D* Lite did {:.1}x less work over {} edit batches", s.a_total as f64 / s.d_total as f64, s.log.len()));
        }
        ui.label("Recent batches (cells edited: D* / A*):");
        for b in s.log.iter().rev().take(8) {
            ui.monospace(format!("{:>4} cells: {:>6} / {:>6}", b.cells, b.dstar, b.astar));
        }
        ui.separator();
        ui.label("Colours: teal = consistent, yellow = overconsistent, red = underconsistent, white = expanded since the last edit. Red line = current plan, grey line = walked.");
    }

    fn panes_panel(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if ui.button("+ add pane").on_hover_text("re-adds a removed pane with its last settings, otherwise a new one (next algorithm in the order Dijkstra, bidirectional, A*, ALT, CH)").clicked() {
                if let Some(p) = self.panes.iter_mut().find(|p| !p.active) {
                    p.active = true;
                    p.hidden = false;
                    p.stopped = false;
                    p.reset();
                } else {
                    let slot = self.panes.len();
                    let mut p = Pane::new(default_algo(slot), slot);
                    p.active = true;
                    self.panes.push(p);
                }
            }
            let n_shown = self.shown().len();
            ui.add_enabled(n_shown >= 2, egui::Checkbox::new(&mut self.overlaid, "overlay on one map"));
        });
        if self.panes.iter().all(|p| !p.active) {
            ui.label("No panes. Add one.");
        }

        let grid = self.grid.clone();
        let best = self.best_route();
        let mut reset = false;
        for (i, pane) in self.panes.iter_mut().enumerate() {
            if !pane.active {
                continue;
            }
            ui.group(|ui| {
                let c = pane.color;
                ui.horizontal(|ui| {
                    explain(ui.colored_label(Color32::from_rgb(c[0], c[1], c[2]), egui::RichText::new(format!("{} {}", pane_label(i), pane.algo.name())).strong()), pane.algo.name());
                    if pane.stopped {
                        ui.weak("(stopped)");
                    }
                    if pane.hidden {
                        ui.weak("(hidden)");
                    }
                });
                ui.horizontal(|ui| {
                    if ui.button(if pane.stopped { "Resume" } else { "Stop" }).on_hover_text("stop simulating this pane (keeps its result, saves CPU)").clicked() {
                        pane.stopped = !pane.stopped;
                    }
                    if ui.button(if pane.hidden { "Show" } else { "Hide" }).on_hover_text("hide the map and this settings box (it keeps simulating)").clicked() {
                        pane.hidden = !pane.hidden;
                    }
                    if ui.button("Reset").on_hover_text("default algorithm and parameters").clicked() {
                        pane.algo = default_algo(i);
                        pane.params = Params::default();
                        pane.alt = None;
                        pane.reset();
                        reset = true;
                    }
                    if ui.button("Remove").on_hover_text("settings are remembered if you add it back").clicked() {
                        pane.active = false;
                        reset = true;
                    }
                });
                if pane.hidden || !pane.active {
                    return;
                }
                ui.horizontal_wrapped(|ui| {
                    for (a, name) in Algo::ALL {
                        if explain(ui.selectable_value(&mut pane.algo, a, name), name).changed() {
                            reset = true;
                            pane.reset();
                        }
                    }
                });
                let mut changed = false;
                if matches!(pane.algo, Algo::AStar | Algo::Alt) {
                    changed |= ui.add(egui::Slider::new(&mut pane.params.weight_pct, 100..=500).text("heuristic weight %")).changed();
                    if pane.params.weight_pct > 100 {
                        ui.colored_label(Color32::from_rgb(230, 160, 40), "weight > 100%: faster but the route may be longer than optimal");
                    }
                }
                if matches!(pane.algo, Algo::AStar | Algo::Alt | Algo::Dijkstra) {
                    changed |= ui.checkbox(&mut pane.params.prefer_larger_g, "tie-break: larger g first").changed();
                }
                if pane.algo == Algo::Ara {
                    let mut i = pane.params.ara_start;
                    let lbl = |i: usize| format!("{:.2}", ARA_LADDER[i] as f64 / 100.0);
                    if ui.add(egui::Slider::new(&mut i, 0..=ARA_LADDER.len() - 2).custom_formatter(|v, _| lbl(v as usize)).text("first eps")).changed() {
                        pane.params.ara_start = i;
                        changed = true;
                    }
                    let sched: Vec<String> = ara_schedule(pane.params.ara_start).iter().map(|&e| format!("{:.2}", e as f64 / 100.0)).collect();
                    ui.label(format!("schedule: {}", sched.join(" > ")));
                    changed |= ui.checkbox(&mut pane.params.ara_alt, "heuristic: ALT landmarks (max with octile)").changed();
                    if pane.params.ara_alt {
                        if pane.alt_stale(&grid) {
                            ui.colored_label(Color32::from_rgb(230, 60, 60), "landmarks stale: a cost dropped, the bound may no longer hold");
                        }
                        if ui.button("Recompute landmarks").clicked() {
                            pane.rebuild_alt(&grid);
                            reset = true;
                        }
                    }
                    ui.label("Each iteration expands a state at most once; INCONS (red-purple) holds states whose g dropped after they were expanded. The published bound eps' = min(eps, g(goal) / min over OPEN and INCONS of g+h) can reach 1 before eps does, and then the search stops.");
                }
                if pane.algo == Algo::Jps {
                    if let Some(m) = &pane.blocked {
                        ui.colored_label(Color32::from_rgb(230, 160, 40), m);
                    }
                    ui.label("Jump Point Search prunes neighbours that an equal-cost path reaches anyway and jumps along rows, columns and diagonals to the next cell with a forced neighbour. That symmetry exists only when every passable cell costs the same, which is why it needs the uniform terrain mode (Map & edit). Colours: dark = jump points expanded, light = cells the jumps scanned. A* in this mode uses a heuristic scaled to the uniform cost.");
                }
                if pane.algo == Algo::Es {
                    if let Some(m) = &pane.blocked {
                        ui.colored_label(Color32::from_rgb(230, 160, 40), m);
                    }
                    ui.label("Even-Shiloach tree: BFS levels (steps from the start, heat bands) maintained under deletions only. Paint walls and run again: the cells whose level went up are drawn white (the cascade), with the work next to what a BFS from scratch would visit. Removing a wall or moving the start rebuilds, because the algorithm cannot handle insertions.");
                }
                if pane.algo == Algo::Hpa {
                    changed |= ui.add(egui::Slider::new(&mut pane.params.hpa_b, 4..=32).text("cluster size b")).changed();
                    if ui.button("Rebuild abstract graph").on_hover_text("forget the abstract graph and build it from scratch (edits normally only recompute the affected clusters)").clicked() {
                        pane.hpa = None;
                        pane.reset();
                        reset = true;
                    }
                    if let Some(h) = &pane.hpa {
                        match &h.last_update {
                            Some(u) if u.full => ui.label(format!("last edit: full rebuild ({} clusters, {:.1} ms)", u.clusters_total, u.update_us as f64 / 1000.0)),
                            Some(u) => ui.label(format!("last edit: recomputed {} of {} clusters ({} borders) in {:.2} ms; a full build takes {:.1} ms", u.clusters_recomputed, u.clusters_total, u.borders_recomputed, u.update_us as f64 / 1000.0, h.hpa.stats.build_us as f64 / 1000.0)),
                            None => ui.label("abstract graph built; edit the terrain and run again to see the incremental update"),
                        };
                    }
                    ui.label("Near-optimal, not optimal: the route is forced through one or two transition cells per entrance, so it can be longer than the exact answer (see route length and the quality ratio below). Colours: blue = abstract nodes expanded, red = cells expanded to connect start and goal to the abstract graph, light = cells expanded while refining. Cluster borders and nodes: View tab.");
                }
                if pane.algo == Algo::Hub {
                    changed |= ui.checkbox(&mut pane.params.hl_ch_order, "importance order from a CH (else by degree, random ties)").changed();
                    if let Some(m) = &pane.blocked {
                        ui.colored_label(Color32::from_rgb(230, 160, 40), m);
                    }
                    if let Some(job) = &pane.hl_job {
                        let done = job.progress.load(Ordering::Relaxed);
                        ui.add(egui::ProgressBar::new(done as f32 / job.total.max(1) as f32).text(format!("labelling: {done} / {} hubs processed{}", job.total, if job.ch_order && done == 0 { " (ordering with a CH first)" } else { "" })));
                    } else if ui.button(if pane.hl.is_some() { "Rebuild labels" } else { "Build labels" }).clicked() {
                        pane.start_hl_job(&grid);
                        reset = true;
                    }
                    if let Some(h) = &pane.hl {
                        ui.label(format!(
                            "{} order: avg label {:.1} entries (max {}), {:.2} MB, built in {:.0} ms; {} vertices visited, {} pruned ({:.0}%)",
                            if h.ch_order { "CH" } else { "degree" },
                            h.hl.avg_label_size(),
                            h.hl.max_label_size(),
                            h.hl.memory_bytes() as f64 / 1e6,
                            h.hl.stats.build_us as f64 / 1000.0,
                            h.hl.stats.visited,
                            h.hl.stats.pruned,
                            h.hl.stats.pruned as f64 * 100.0 / h.hl.stats.visited.max(1) as f64
                        ));
                    }
                    if pane.hl_stale(&grid) {
                        ui.colored_label(Color32::from_rgb(230, 60, 60), "labels stale: terrain changed since they were built. Rebuild.");
                    }
                    ui.label("Query = merge of the sorted out-label of the start and the in-label of the goal (blue / red = hubs scanned so far, yellow = best hub). Pick the \"Inspect label\" tool (Map & edit) and click or drag over cells to see their labels: the hubs are drawn with their distances. Small maps only.");
                }
                if pane.algo == Algo::Adaptive {
                    let stale = pane.adaptive.as_ref().is_some_and(|a| a.lock().unwrap().is_stale(&grid));
                    if stale {
                        ui.colored_label(Color32::from_rgb(230, 60, 60), "heuristic stale: a cost decreased since h was learned; the next search resets h to octile");
                    }
                    if ui.button("Forget learned h").clicked() {
                        pane.adaptive = None;
                        pane.reset();
                        reset = true;
                    }
                    ui.label("Repeat the search after edits that only add cost (walls, slower terrain) or from a moved start: h(s) = g* - g(s) learned on the closed cells makes the next search cheaper. Generalized Adaptive A* would also cope with cost decreases (not implemented: we reset instead). Heat map (View tab) = learned h minus octile.");
                }
                if pane.algo == Algo::Alt {
                    ui.add(egui::Slider::new(&mut pane.params.alt_k, 1..=32).text("landmarks"));
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut pane.params.alt_strategy, LandmarkStrategy::Farthest, "farthest");
                        ui.selectable_value(&mut pane.params.alt_strategy, LandmarkStrategy::Planar, "planar");
                    });
                    changed |= ui.checkbox(&mut pane.params.alt_with_octile, "max with octile heuristic").changed();
                    let k_changed = pane.alt.as_ref().is_some_and(|a| a.k != pane.params.alt_k || a.strategy != pane.params.alt_strategy);
                    if k_changed {
                        ui.label("(landmarks rebuilt on next run)");
                        pane.reset();
                        reset = true;
                    }
                    if let Some(a) = &pane.alt {
                        ui.label(format!("{} landmarks, {:.1} ms, {:.1} MB", a.alt.landmarks.len(), a.alt.preprocessing_us as f64 / 1000.0, a.alt.memory_bytes() as f64 / 1e6));
                    }
                    if pane.alt_stale(&grid) {
                        ui.colored_label(Color32::from_rgb(230, 60, 60), "landmarks stale: a cost dropped, results may be wrong");
                    }
                    if ui.button("Recompute landmarks").clicked() {
                        pane.rebuild_alt(&grid);
                        reset = true;
                    }
                }
                if pane.algo == Algo::Phast {
                    changed |= ui.checkbox(&mut pane.params.rphast, "RPHAST: only a target set (else the whole map)").changed();
                    if pane.params.rphast {
                        changed |= ui.add(egui::Slider::new(&mut pane.params.rphast_k, 1..=500).logarithmic(true).text("targets")).changed();
                        changed |= ui.checkbox(&mut pane.params.rphast_cluster, "targets clustered around the goal (else random)").changed();
                        if !pane.params.rphast_cluster {
                            changed |= ui.add(egui::DragValue::new(&mut pane.params.rphast_seed).prefix("seed ")).changed();
                        }
                    }
                    ui.label("Source = start. PHAST: upward CH search from the source, then one sweep over all cells in descending rank order (heat map = distance field, banded; switch it off in the View tab to see the upward search in blue and the sweep order in red). RPHAST first selects the cells that can matter for the targets (yellow before the sweep; the speckle in the field afterwards), then sweeps only those. Needs the hierarchy below.");
                }
                if matches!(pane.algo, Algo::Ch | Algo::Phast) {
                    if pane.algo == Algo::Ch {
                        changed |= ui.checkbox(&mut pane.params.ch_stall, "stall-on-demand (query)").changed();
                    }
                    ui.label("Build parameters (need a rebuild):");
                    ui.add(egui::Slider::new(&mut pane.params.ch.settle_limit, 1..=2000).logarithmic(true).text("witness settle limit"));
                    ui.add(egui::Slider::new(&mut pane.params.ch.hop_limit, 1..=30).text("witness hop limit"));
                    ui.add(egui::Slider::new(&mut pane.params.ch.edge_diff_weight, 0.0..=400.0).text("edge difference weight"));
                    ui.add(egui::Slider::new(&mut pane.params.ch.contracted_neighbors_weight, 0.0..=400.0).text("contracted neighbours weight"));
                    if let Some(job) = &pane.ch_job {
                        let done = job.progress.load(Ordering::Relaxed);
                        ui.add(egui::ProgressBar::new(done as f32 / job.total.max(1) as f32).text(format!("building hierarchy: {done} / {} contracted", job.total)));
                    } else if ui.button(if pane.ch.is_some() { "Rebuild CH" } else { "Build CH" }).clicked() {
                        pane.start_ch_job(&grid);
                        reset = true;
                    }
                    if let Some(c) = &pane.ch {
                        let b = &c.ch.build;
                        ui.label(format!(
                            "{} shortcuts; edges {} -> {} upward; built in {:.0} ms; max up-degree {}; {:.1} MB",
                            b.shortcuts,
                            b.original_edges,
                            b.upward_edges,
                            b.contraction_ms,
                            b.max_up_degree,
                            c.ch.memory_bytes() as f64 / 1e6
                        ));
                        let p = &pane.params.ch;
                        let q = &c.params;
                        if (p.settle_limit, p.hop_limit) != (q.settle_limit, q.hop_limit) || p.edge_diff_weight != q.edge_diff_weight || p.contracted_neighbors_weight != q.contracted_neighbors_weight {
                            ui.label("(parameters changed since the last build)");
                        }
                    }
                    if pane.ch_stale(&grid) {
                        ui.colored_label(Color32::from_rgb(230, 60, 60), "CH stale: terrain changed since the build; routes are for the old map. Rebuild.");
                    }
                }
                if pane.algo == Algo::Cch {
                    if let Some(m) = &pane.blocked {
                        ui.colored_label(Color32::from_rgb(230, 160, 40), m);
                    }
                    changed |= ui.checkbox(&mut pane.params.ch_stall, "stall-on-demand").changed();
                    if let Some(c) = &mut pane.cch {
                        let st = &c.cch.stats;
                        ui.label(format!(
                            "structure (order {:.0} ms + elimination {:.0} ms) built once for a {} x {} map: {} edges, {} lower triangles, {:.1} MB",
                            st.order_ms, st.structure_ms, grid.w, grid.h, st.edges, st.triangles, c.cch.memory_bytes() as f64 / 1e6
                        ));
                        ui.label(format!("customization after the last edit: {:.2} ms ({} edits followed, {} shortcuts on this terrain)", c.custom_ms, c.edits, st.shortcuts));
                        ui.horizontal(|ui| {
                            if ui.button("Time a CH rebuild").on_hover_text("builds a Contraction Hierarchy on this terrain now (blocks the window for a moment) to compare with the customization time").clicked() {
                                let t = std::time::Instant::now();
                                let _ = Ch::build(&grid, ChParams::default());
                                c.ch_rebuild_ms = Some(t.elapsed().as_secs_f64() * 1000.0);
                            }
                            if let Some(ms) = c.ch_rebuild_ms {
                                ui.label(format!("CH rebuild: {ms:.0} ms = {:.0}x the customization", ms / c.custom_ms.max(0.001)));
                            }
                        });
                    }
                    ui.label("Customizable CH: the contraction order comes from nested dissection (separators ranked last) and does not depend on terrain, so painting only re-runs the lower-triangle pass m(x,y) = min(m(x,y), m(x,z) + m(z,y)). Queries are the same up-only bidirectional search as CH (blue forward, red backward). It needs no witness searches, so it makes more shortcuts and the search spaces are larger than a tuned CH; what it buys is the cheap update.");
                }
                if pane.algo == Algo::Lpa {
                    ui.label("LPA* (Figure 2 of the D* Lite paper): A* that keeps g and rhs between runs. Paint terrain and run again: only the cells whose distance from the start is affected are expanded again, and the pane shows the A* rerun for comparison. The start is fixed (moving it, or the goal, starts over); D* Lite is the variant for a moving robot. Heat map (View tab) = g, the distance from the start.");
                }
                if pane.algo == Algo::Rr {
                    if let Some(m) = &pane.blocked {
                        ui.colored_label(Color32::from_rgb(230, 160, 40), m);
                    }
                    ui.label("Ramalingam-Reps: distances from the start to every cell, repaired after each terrain edit instead of recomputed. Turn on the heat map (View tab) for the distance field. Cells expanded by the repair are marked in the closed colour when their distance ended up unchanged and in the backward colour when it changed (everything is the second colour on the first build). Paint a wall near the start and press play: only the affected region is expanded, and the pane says how many cells a full Dijkstra from the start would settle.");
                }
                if changed {
                    pane.reset();
                    reset = true;
                }
                match &pane.search {
                    Some(s) => {
                        let st = s.stats();
                        egui::Grid::new(format!("stats{i}")).show(ui, |ui| {
                            let route = if st.path_cost < INF {
                                route_text(st.path_cost, best)
                            } else if s.finished() && matches!(pane.algo, Algo::Es | Algo::Rr) {
                                if pane.algo == Algo::Es { "n/a (levels, see below)".into() } else { "n/a (distances to every cell)".into() }
                            } else if s.finished() {
                                "unreachable".into()
                            } else {
                                "-".into()
                            };
                            for (k, v) in [
                                ("expanded", st.expanded.to_string()),
                                ("route length", route),
                                ("relaxed", st.relaxed.to_string()),
                                ("pushed", st.pushed.to_string()),
                                ("max queue", st.max_queue.to_string()),
                                ("time (us)", st.wall_time_us.to_string()),
                            ] {
                                ui.label(k);
                                ui.monospace(v);
                                ui.end_row();
                            }
                        });
                        for line in s.info() {
                            ui.monospace(line);
                        }
                    }
                    None => {
                        ui.label("(no search yet)");
                    }
                }
            });
        }
        if reset {
            self.running = false;
        }
    }

    fn edit_panel(&mut self, ui: &mut egui::Ui) {
        ui.separator();
        ui.label("Tool (left-click/drag; right-drag always erases to grass)");
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.tool, Tool::Paint, "Paint");
            ui.selectable_value(&mut self.tool, Tool::SetStart, "Set start");
            ui.selectable_value(&mut self.tool, Tool::SetGoal, "Set goal");
            ui.selectable_value(&mut self.tool, Tool::Inspect, "Inspect label");
        });
        ui.label("The start/goal markers can also be dragged directly, whatever the tool.");
        ui.horizontal_wrapped(|ui| {
            for (name, cost, rgb) in PALETTE {
                let col = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
                let txt = egui::RichText::new(name).background_color(col).color(Color32::WHITE);
                if ui.selectable_label(self.brush == cost, txt).clicked() {
                    self.brush = cost;
                }
            }
        });
        ui.add(egui::Slider::new(&mut self.brush_size, 1..=10).text("brush size"));
        let mut cc = self.grid.corner_cutting;
        if ui.checkbox(&mut cc, "allow corner cutting").changed() {
            let mut g = self.grid.clone();
            g.corner_cutting = cc;
            self.replace_map(g, true);
        }
        let mut u = self.uniform;
        if ui.checkbox(&mut u, "uniform terrain (every passable cell costs 1)").on_hover_text("forces all passable cells to grass and corner cutting off; needed for Jump Point Search and the Even-Shiloach tree, which only work on equal-cost grids").changed() {
            self.uniform = u;
            if u {
                let mut g = self.grid.clone();
                flatten(&mut g);
                self.replace_map(g, true);
            }
            self.reset_all();
        }
        ui.separator();
        ui.label("Generate a map");
        egui::ComboBox::from_id_salt("gen_kind")
            .selected_text(MapKind::ALL.iter().find(|k| k.0 == self.gen_kind).map_or("", |k| k.1))
            .show_ui(ui, |ui| {
                for (k, name) in MapKind::ALL {
                    ui.selectable_value(&mut self.gen_kind, k, name);
                }
            });
        ui.add(egui::Slider::new(&mut self.gen_w, 16..=512).text("width"));
        ui.add(egui::Slider::new(&mut self.gen_h, 16..=512).text("height"));
        if self.gen_kind == MapKind::RandomWalls {
            ui.add(egui::Slider::new(&mut self.gen_walls, 0..=50).text("walls %"));
        }
        ui.horizontal(|ui| {
            ui.add(egui::DragValue::new(&mut self.gen_seed).prefix("seed "));
            if ui.button("Next seed").clicked() {
                self.gen_seed += 1;
            }
        });
        if ui.button("Generate").clicked() {
            let mut g = generate(self.gen_kind, self.gen_w, self.gen_h, self.gen_seed, self.gen_walls);
            g.corner_cutting = self.grid.corner_cutting;
            self.replace_map(g, false);
        }

        ui.separator();
        ui.label("Save / load (plain text, see README)");
        ui.text_edit_singleline(&mut self.file_path);
        ui.horizontal(|ui| {
            if ui.button("Save").clicked() {
                let text = spcore::mapfile::save(&self.grid, self.start, self.goal);
                self.file_msg = match std::fs::write(&self.file_path, text) {
                    Ok(()) => format!("saved {}", self.file_path),
                    Err(e) => format!("save failed: {e}"),
                };
            }
            if ui.button("Load").clicked() {
                self.file_msg = match std::fs::read_to_string(&self.file_path).map_err(|e| e.to_string()).and_then(|t| spcore::mapfile::load(&t)) {
                    Ok(m) => {
                        self.replace_map(m.grid, true);
                        self.start = m.start;
                        self.goal = m.goal;
                        self.restart_scenario();
                        format!("loaded {}", self.file_path)
                    }
                    Err(e) => format!("load failed: {e}"),
                };
            }
        });
        if !self.file_msg.is_empty() {
            ui.label(&self.file_msg);
        }
    }

    fn view_panel(&mut self, ui: &mut egui::Ui) {
        ui.label("Overlays");
        let mut ch = false;
        ch |= ui.checkbox(&mut self.show_closed, "closed (settled order)").changed();
        ch |= ui.checkbox(&mut self.show_frontier, "frontier").changed();
        ui.checkbox(&mut self.show_path, "path");
        ui.checkbox(&mut self.show_landmarks, "landmarks (ALT)");
        ch |= ui.checkbox(&mut self.show_rank, "CH / CCH rank heat map (dark = contracted first)").changed();
        ch |= ui.checkbox(&mut self.show_field, "heat map (learned h, distance field)").changed();
        ui.checkbox(&mut self.show_hpa, "HPA*: clusters, transition nodes, inter-edges");
        ui.checkbox(&mut self.show_hpa_intra, "HPA*: intra-edges (capped)");
        ui.checkbox(&mut self.show_shortcuts, "CH shortcuts as lines");
        ui.add(egui::Slider::new(&mut self.shortcut_cap, 100..=20000).logarithmic(true).text("max shortcuts drawn"));
        if ch {
            for p in &mut self.panes {
                p.overlay_dirty = true;
            }
        }
        ui.horizontal(|ui| {
            if ui.button("Fit view").clicked() {
                self.zoom = 1.0;
                self.pan = Vec2::ZERO;
            }
            ui.label("scroll = zoom, Ctrl+drag or middle-drag = pan");
        });
        ui.label("Blue = forward closed, red = backward closed (bidirectional), orange/purple = frontier");
    }

    fn canvas(&mut self, ui: &mut egui::Ui, idx: usize) {
        let ctx = ui.ctx().clone();
        let (resp, painter) = ui.allocate_painter(ui.available_size(), egui::Sense::click_and_drag());
        let rect = resp.rect;
        let active = resp.hovered() || (self.drag != Drag::None && self.drag_pane == idx);

        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll != 0.0 {
                if let Some(p) = resp.hover_pos() {
                    let before = (p - self.origin(rect)) / self.cell_size(rect);
                    self.zoom = (self.zoom * (1.0 + scroll * 0.002)).clamp(0.2, 60.0);
                    let after = (p - self.origin(rect)) / self.cell_size(rect);
                    self.pan += (after - before) * self.cell_size(rect);
                }
            }
        }

        let (down_l, down_r, down_m, pressed, ctrl, latest, delta) = ui.input(|i| {
            (
                i.pointer.primary_down(),
                i.pointer.secondary_down(),
                i.pointer.middle_down(),
                i.pointer.any_pressed(),
                i.modifiers.command,
                i.pointer.latest_pos(),
                i.pointer.delta(),
            )
        });
        let any_down = down_l || down_r || down_m;
        if active {
            if let Some(p) = latest {
                let c = self.cell_at(rect, p);
                if pressed && resp.hovered() {
                    let cs = self.cell_size(rect);
                    let o = self.origin(rect);
                    let reach = (cs * 0.8).clamp(5.0, 14.0).max(cs * 0.6) + 6.0;
                    let on = |id: u32, s: &Self| {
                        let (x, y) = s.grid.xy(id);
                        let ctr = Pos2::new(o.x + (x as f32 + 0.5) * cs, o.y + (y as f32 + 0.5) * cs);
                        ctr.distance(p) <= reach
                    };
                    self.drag = if down_m || ((down_l || down_r) && ctrl) {
                        Drag::Pan
                    } else if down_l && (on(self.start, self) || self.tool == Tool::SetStart) {
                        Drag::Start
                    } else if down_l && (on(self.goal, self) || self.tool == Tool::SetGoal) {
                        Drag::Goal
                    } else if down_l && self.tool == Tool::Inspect {
                        Drag::Inspect
                    } else if down_l || down_r {
                        Drag::Paint
                    } else {
                        Drag::None
                    };
                    self.drag_pane = idx;
                    self.last_cell = None;
                    self.endpoints_before = (self.start, self.goal);
                    self.stroke.clear();
                }
                match self.drag {
                    Drag::Pan => self.pan += delta,
                    Drag::Start | Drag::Goal if self.in_grid(c) => {
                        let id = self.grid.id(c.0 as usize, c.1 as usize);
                        if self.grid.terrain(id) != WALL && id != self.start && id != self.goal {
                            if self.drag == Drag::Start {
                                self.start = id;
                            } else {
                                self.goal = id;
                            }
                            self.reset_all();
                            self.restart_scenario();
                        }
                    }
                    Drag::Inspect if self.in_grid(c) => {
                        self.inspect = Some(self.grid.id(c.0 as usize, c.1 as usize));
                    }
                    Drag::Paint => {
                        let t = if down_r { GRASS } else { self.brush };
                        let from = self.last_cell.unwrap_or(c);
                        let steps = (c.0 - from.0).abs().max((c.1 - from.1).abs()).max(1);
                        for i in 0..=steps {
                            self.paint_at((from.0 + (c.0 - from.0) * i / steps, from.1 + (c.1 - from.1) * i / steps), t);
                        }
                        self.last_cell = Some(c);
                    }
                    _ => {}
                }
            }
        }
        if !any_down && self.drag != Drag::None && self.drag_pane == idx {
            self.end_stroke();
            self.drag = Drag::None;
        }

        if self.terrain_dirty || self.terrain_tex.is_none() {
            self.rebuild_terrain(&ctx);
        }
        // panes drawn on this canvas: just this one, or all visible ones when overlaid
        let mut drawn: Vec<usize> = if self.scn.is_some() {
            vec![0]
        } else if self.overlaid {
            self.shown()
        } else if self.panes[idx].active && !self.panes[idx].hidden {
            vec![idx]
        } else {
            vec![]
        };
        let best = self.best_route();
        for &i in &drawn {
            if self.panes[i].overlay_dirty || self.panes[i].overlay_tex.is_none() {
                self.rebuild_overlay(&ctx, i);
            }
        }
        // biggest search space first, so the cheapest algorithm is drawn on top
        let expanded = |i: usize| self.panes[i].search.as_ref().map_or(0, |s| s.stats().expanded);
        drawn.sort_by_key(|&i| std::cmp::Reverse(expanded(i)));

        let cs = self.cell_size(rect);
        let o = self.origin(rect);
        let grid_rect = Rect::from_min_size(o, Vec2::new(cs * self.grid.w as f32, cs * self.grid.h as f32));
        let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
        painter.rect_filled(rect, 0.0, Color32::from_gray(20));
        let painter = painter.with_clip_rect(rect);
        painter.image(self.terrain_tex.as_ref().unwrap().id(), grid_rect, uv, Color32::WHITE);
        for &i in &drawn {
            painter.image(self.panes[i].overlay_tex.as_ref().unwrap().id(), grid_rect, uv, Color32::WHITE);
        }

        let center = |id: u32| {
            let (x, y) = self.grid.xy(id);
            Pos2::new(o.x + (x as f32 + 0.5) * cs, o.y + (y as f32 + 0.5) * cs)
        };
        // title: algorithm names in their pane colours
        let mut ty = 6.0;
        for &i in drawn.iter().filter(|_| self.scn.is_none()) {
            let pane = &self.panes[i];
            let c = pane.color;
            let line = match &pane.search {
                None if pane.hl_job.is_some() => {
                    let j = pane.hl_job.as_ref().unwrap();
                    format!("{}: building labels {}%", pane.algo.name(), j.progress.load(Ordering::Relaxed) * 100 / j.total.max(1))
                }
                None if pane.blocked.is_some() => format!("{}: {}", pane.algo.name(), pane.blocked.as_deref().unwrap()),
                None if pane.ch_job.is_some() => {
                    let j = pane.ch_job.as_ref().unwrap();
                    format!("{}: building hierarchy {}%", pane.algo.name(), j.progress.load(Ordering::Relaxed) * 100 / j.total.max(1))
                }
                Some(s) => {
                    let route = match pane.route() {
                        Some(r) => route_text(r, best),
                        None => "-".into(),
                    };
                    format!("{}: {} expanded, route {}{}", pane.algo.name(), s.stats().expanded, route, if pane.stopped { " [stopped]" } else { "" })
                }
                None => pane.algo.name().to_string(),
            };
            let galley = painter.text(rect.left_top() + Vec2::new(8.0, ty), egui::Align2::LEFT_TOP, line, egui::FontId::proportional(16.0), Color32::from_rgb(c[0].max(120), c[1].max(120), c[2].max(120)));
            ty += galley.height() + 2.0;
        }
        for (rank, &i) in drawn.iter().enumerate().filter(|_| self.scn.is_none()) {
            let pane = &self.panes[i];
            let c = pane.color;
            if self.show_path {
                if let Some(s) = &pane.search {
                    let path = s.path();
                    if path.len() > 1 {
                        let pts: Vec<Pos2> = path.iter().map(|&v| center(v)).collect();
                        let w = (cs * 0.5).clamp(2.0, 6.0);
                        if drawn.len() > 1 {
                            // identical paths stay visible: dark outline, then a narrower coloured line per pane
                            let shrink = 1.0 - 0.18 * rank as f32;
                            painter.add(egui::Shape::line(pts.clone(), egui::Stroke::new(w * shrink + 2.0, Color32::BLACK)));
                            painter.add(egui::Shape::line(pts, egui::Stroke::new(w * shrink, Color32::from_rgb(c[0], c[1], c[2]))));
                        } else {
                            painter.add(egui::Shape::line(pts, egui::Stroke::new(w, Color32::from_rgb(230, 30, 60))));
                        }
                    }
                }
            }
            if self.show_shortcuts && pane.algo == Algo::Ch {
                if let Some(c) = &pane.ch {
                    let list: Vec<&(u32, u32, u32)> = c.ch.shortcuts.iter().filter(|e| e.0 < e.1).collect();
                    let stride = (list.len() / self.shortcut_cap.max(1)).max(1);
                    let stroke = egui::Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 70));
                    for &&(u, w, _) in list.iter().step_by(stride) {
                        painter.line_segment([center(u), center(w)], stroke);
                    }
                }
            }
            if let (Algo::Hub, Some(h), Some(v)) = (pane.algo, &pane.hl, self.inspect) {
                if (v as usize) < h.hl.n && h.hl.n == self.grid.w * self.grid.h {
                    let (out, inn) = (&h.hl.out[v as usize], &h.hl.inn[v as usize]);
                    let maxd = out.iter().chain(inn.iter()).map(|e| e.dist).max().unwrap_or(1).max(1) as f32;
                    let r = (cs * 0.45).clamp(3.0, 8.0);
                    for e in out.iter() {
                        let hc = center(h.hl.order[e.hub as usize]);
                        let t = e.dist as f32 / maxd;
                        let col = Color32::from_rgb((255.0 * (1.0 - t)) as u8, (230.0 * (1.0 - t * 0.5)) as u8, (60.0 + 195.0 * t) as u8);
                        painter.line_segment([center(v), hc], egui::Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 50)));
                        painter.circle_filled(hc, r, col);
                        painter.circle_stroke(hc, r, egui::Stroke::new(1.0, Color32::BLACK));
                        if cs >= 18.0 {
                            painter.text(hc + Vec2::new(r, -r), egui::Align2::LEFT_BOTTOM, format!("{:.1}", e.dist as f64 / 100_000.0), egui::FontId::proportional(11.0), Color32::WHITE);
                        }
                    }
                    let (x, y) = self.grid.xy(v);
                    painter.circle_stroke(center(v), r + 3.0, egui::Stroke::new(2.0, Color32::WHITE));
                    painter.text(rect.left_bottom() + Vec2::new(8.0, -8.0), egui::Align2::LEFT_BOTTOM, format!("label of ({x},{y}): {} out-hubs, {} in-hubs (yellow = near, blue = far)", out.len(), inn.len()), egui::FontId::proportional(14.0), Color32::WHITE);
                }
            }
            if let (Algo::Hpa, Some(h), true) = (pane.algo, &pane.hpa, self.show_hpa) {
                let hp = &h.hpa;
                if hp.grid.w == self.grid.w && hp.grid.h == self.grid.h {
                    let line = egui::Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 90));
                    for k in 1..hp.cw {
                        let x = o.x + (k * hp.b) as f32 * cs;
                        painter.line_segment([Pos2::new(x, o.y), Pos2::new(x, o.y + self.grid.h as f32 * cs)], line);
                    }
                    for k in 1..hp.ch {
                        let y = o.y + (k * hp.b) as f32 * cs;
                        painter.line_segment([Pos2::new(o.x, y), Pos2::new(o.x + self.grid.w as f32 * cs, y)], line);
                    }
                    let r = (cs * 0.3).clamp(1.5, 4.0);
                    let mut drawn_intra = 0;
                    for c in 0..hp.cw * hp.ch {
                        for &n in &hp.nodes[c] {
                            for e in &hp.adj[n as usize] {
                                if e.inter && n < e.to {
                                    painter.line_segment([center(n), center(e.to)], egui::Stroke::new(2.0, Color32::from_rgb(255, 200, 40)));
                                } else if !e.inter && self.show_hpa_intra && n < e.to && drawn_intra < 4000 {
                                    drawn_intra += 1;
                                    painter.line_segment([center(n), center(e.to)], egui::Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 40)));
                                }
                            }
                            painter.circle_filled(center(n), r, Color32::from_rgb(255, 120, 200));
                        }
                    }
                }
            }
            if pane.algo == Algo::Phast && pane.params.rphast {
                let r = (cs * 0.35).clamp(2.0, 5.0);
                for &t in &pane.phast_targets {
                    painter.circle_filled(center(t), r, Color32::WHITE);
                    painter.circle_stroke(center(t), r, egui::Stroke::new(1.0, Color32::BLACK));
                }
            }
            if self.show_landmarks && pane.algo == Algo::Alt {
                if let Some(a) = &pane.alt {
                    for &l in &a.alt.landmarks {
                        painter.circle_filled(center(l), (cs * 0.7).clamp(4.0, 10.0), Color32::YELLOW);
                        painter.circle_stroke(center(l), (cs * 0.7).clamp(4.0, 10.0), egui::Stroke::new(1.5, Color32::BLACK));
                    }
                }
            }
        }
        if let Some(scn) = &self.scn {
            painter.text(rect.left_top() + Vec2::new(8.0, 6.0), egui::Align2::LEFT_TOP, "D* Lite scenario", egui::FontId::proportional(16.0), Color32::WHITE);
            if scn.trail.len() > 1 {
                let pts: Vec<Pos2> = scn.trail.iter().map(|&v| center(v)).collect();
                painter.add(egui::Shape::line(pts, egui::Stroke::new((cs * 0.35).clamp(1.5, 4.0), Color32::from_gray(200))));
            }
            if self.show_path {
                let plan = scn.dstar.plan(self.grid.w * self.grid.h);
                if plan.len() > 1 {
                    let pts: Vec<Pos2> = plan.iter().map(|&v| center(v)).collect();
                    painter.add(egui::Shape::line(pts, egui::Stroke::new((cs * 0.5).clamp(2.0, 6.0), Color32::from_rgb(230, 30, 60))));
                }
            }
            let rr = (cs * 0.7).clamp(5.0, 12.0);
            painter.circle_filled(center(scn.robot), rr, Color32::WHITE);
            painter.circle_stroke(center(scn.robot), rr, egui::Stroke::new(2.5, Color32::BLACK));
            if let Some(f) = &scn.fog {
                painter.circle_stroke(center(scn.robot), (f.radius as f32 + 0.5) * cs, egui::Stroke::new(1.5, Color32::from_rgba_unmultiplied(255, 255, 255, 160)));
            }
        }
        let r = (cs * 0.8).clamp(5.0, 14.0);
        painter.circle_filled(center(self.start), r, Color32::from_rgb(30, 200, 60));
        painter.circle_stroke(center(self.start), r, egui::Stroke::new(2.0, Color32::BLACK));
        painter.circle_filled(center(self.goal), r, Color32::from_rgb(230, 40, 40));
        painter.circle_stroke(center(self.goal), r, egui::Stroke::new(2.0, Color32::BLACK));
    }
}

/// Scripted start for screenshots and smoke tests (not part of the normal UI):
/// `VIZ_MODE=roads|grid`, `VIZ_DEMO=1` (set up a comparison), `VIZ_SCREENSHOT=file.png` (save and exit),
/// `VIZ_SHOT_AFTER=seconds` (default 6).
struct DebugHook {
    shot: Option<String>,
    after: f64,
    demo: Option<String>,
    mode_roads: bool,
    mode_traffic: bool,
    started: std::time::Instant,
    demo_done: bool,
    requested: bool,
}

impl DebugHook {
    fn from_env() -> Self {
        DebugHook {
            shot: std::env::var("VIZ_SCREENSHOT").ok(),
            after: std::env::var("VIZ_SHOT_AFTER").ok().and_then(|s| s.parse().ok()).unwrap_or(6.0),
            demo: std::env::var("VIZ_DEMO").ok(),
            mode_roads: std::env::var("VIZ_MODE").is_ok_and(|m| m == "roads"),
            mode_traffic: std::env::var("VIZ_MODE").is_ok_and(|m| m == "traffic"),
            started: std::time::Instant::now(),
            demo_done: false,
            requested: false,
        }
    }
}

/// `VIZ_DEMO=<name>` for the stretch algorithms: the panes to create (noise terrain, run to the end).
fn demo_algos(name: &str) -> Option<Vec<Algo>> {
    Some(match name {
        "ara" => vec![Algo::AStar, Algo::Ara],
        "adaptive" => vec![Algo::AStar, Algo::Adaptive],
        "phast" => vec![Algo::Phast, Algo::Phast],
        "hub" => vec![Algo::Hub],
        "hpa" => vec![Algo::AStar, Algo::Hpa],
        "jps" => vec![Algo::AStar, Algo::Jps],
        "es" => vec![Algo::Es],
        "cch" => vec![Algo::Ch, Algo::Cch],
        "lpa" => vec![Algo::AStar, Algo::Lpa],
        "rr" => vec![Algo::Rr],
        _ => return None,
    })
}

impl App {
    /// Debug hook helper: commit the current stroke as an undoable edit.
    fn end_stroke_for_demo(&mut self) {
        if !self.stroke.is_empty() {
            let st = std::mem::take(&mut self.stroke);
            self.push_edit(Edit::Cells(st));
        }
    }

    fn debug_hook(&mut self, ctx: &egui::Context) {
        if self.dbg.mode_roads && self.mode != Mode::Roads {
            self.mode = Mode::Roads;
        }
        if self.dbg.mode_traffic && self.mode != Mode::Traffic {
            self.mode = Mode::Traffic;
        }
        if self.dbg.demo.is_some() && !self.dbg.demo_done && self.dbg.started.elapsed().as_secs_f64() > 1.0 {
            self.dbg.demo_done = true;
            if self.mode == Mode::Traffic {
                if let Some(r) = &mut self.traffic {
                    r.demo(self.dbg.demo.as_deref().unwrap_or("table"));
                }
            } else if self.mode == Mode::Roads {
                if let Some(r) = &mut self.roads {
                    r.demo(self.dbg.demo.as_deref().unwrap_or("routes"));
                }
            } else if self.dbg.demo.as_deref() == Some("fog") {
                let mut g = generate(MapKind::Rooms, 96, 64, 3, 0);
                g.corner_cutting = false;
                self.grid = g;
                self.place_default_endpoints();
                self.terrain_dirty = true;
                self.fog = true;
                self.fog_radius = 7;
                self.scn = Some(self.new_scenario());
                for _ in 0..60 {
                    self.tick_scenario();
                }
                self.panes[0].overlay_dirty = true;
            } else if let Some(list) = self.dbg.demo.as_deref().and_then(demo_algos) {
                self.panes.clear();
                for (slot, a) in list.iter().enumerate() {
                    let mut p = Pane::new(*a, slot);
                    p.active = true;
                    self.panes.push(p);
                }
                if self.dbg.demo.as_deref() == Some("phast") {
                    self.panes[0].params.rphast = false;
                }
                let (gw, gh) = if self.dbg.demo.as_deref() == Some("hub") { (64, 64) } else { (96, 64) };
                let mut g = generate(MapKind::Noise, gw, gh, 5, 0);
                g.corner_cutting = false;
                self.grid = g;
                self.place_default_endpoints();
                self.terrain_dirty = true;
                if matches!(self.dbg.demo.as_deref(), Some("jps" | "es")) {
                    self.uniform = true;
                    flatten(&mut self.grid);
                    self.place_default_endpoints();
                    self.grid.set(self.start as usize % self.grid.w, self.start as usize / self.grid.w, GRASS);
                    for p in &mut self.panes {
                        p.uniform = true;
                    }
                }
                if self.dbg.demo.as_deref() == Some("es") {
                    // build, then wall off a band across the middle with a gap, and repair
                    self.run_to_end();
                    let (mx, my) = (self.grid.w / 2, self.grid.h / 2);
                    for y in 0..self.grid.h {
                        if y.abs_diff(my) > 3 {
                            self.grid.set(mx, y, WALL);
                        }
                    }
                    self.terrain_dirty = true;
                    self.reset_all();
                }
                if matches!(self.dbg.demo.as_deref(), Some("adaptive" | "hpa" | "cch" | "rr" | "lpa")) {
                    // first search, then walls across the middle of the route (cost increase), then search again
                    self.run_to_end();
                    let (mx, my) = (self.grid.w / 2, self.grid.h / 2);
                    for y in my - 6..my + 6 {
                        self.grid.set(mx, y, WALL);
                    }
                    self.terrain_dirty = true;
                    self.reset_all();
                }
                if self.dbg.demo.as_deref() == Some("hub") {
                    let mut c = self.grid.id(32, 32);
                    while self.grid.terrain(c) == WALL {
                        c += 1;
                    }
                    self.inspect = Some(c);
                }
                self.precompute();
                self.run_after_precompute = true;
            } else {
                let kind = self.dbg.demo.clone().unwrap_or_default();
                let add = |me: &mut Self, n: usize| {
                    while me.panes.len() < n {
                        let slot = me.panes.len();
                        let mut p = Pane::new(default_algo(slot), slot);
                        p.active = true;
                        me.panes.push(p);
                    }
                };
                match kind.as_str() {
                    "scenario" => {
                        // robot walks while walls appear in front of it
                        let mut sc = Scenario::new(&self.grid, self.start, self.goal, None);
                        for step in 0..60 {
                            if step == 10 || step == 25 {
                                let plan = sc.dstar.plan(500);
                                if let Some(&c) = plan.get(12) {
                                    let (x, y) = self.grid.xy(c);
                                    for dy in -3i32..=3 {
                                        let (xx, yy) = (x as i32, y as i32 + dy);
                                        if yy >= 0 && (yy as usize) < self.grid.h {
                                            self.grid.set(xx as usize, yy as usize, WALL);
                                        }
                                    }
                                }
                            }
                            sc.tick(&self.grid);
                        }
                        self.scn = Some(sc);
                        self.panes[0].overlay_dirty = true;
                    }
                    "ch" => {
                        self.panes[0].algo = Algo::Ch;
                        self.show_shortcuts = true;
                        self.precompute();
                        self.run_after_precompute = true;
                    }
                    "panes" => {
                        add(self, 3);
                        self.panes[1].stopped = true;
                        self.panes[2].hidden = true;
                        self.run_to_end();
                    }
                    "undo" => {
                        for i in 0..3 {
                            self.stroke.clear();
                            self.paint_at((20 + i * 6, 30), WALL);
                            self.end_stroke_for_demo();
                        }
                        self.do_undo();
                    }
                    _ => {
                        add(self, 5);
                        self.overlaid = true;
                        self.precompute();
                        self.run_after_precompute = true;
                    }
                }
            }
        }
        if self.run_after_precompute && self.panes.iter().all(|p| p.ch_job.is_none() && p.hl_job.is_none()) {
            self.run_after_precompute = false;
            self.run_to_end();
        }
        if let Some(path) = self.dbg.shot.clone() {
            if !self.dbg.requested && self.dbg.started.elapsed().as_secs_f64() > self.dbg.after {
                self.dbg.requested = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
            }
            let shots: Vec<_> = ctx.input(|i| i.events.iter().filter_map(|e| if let egui::Event::Screenshot { image, .. } = e { Some(image.clone()) } else { None }).collect());
            if let Some(img) = shots.first() {
                let rgba: Vec<u8> = img.pixels.iter().flat_map(|c| c.to_array()).collect();
                let _ = image::save_buffer(&path, &rgba, img.size[0] as u32, img.size[1] as u32, image::ColorType::Rgba8);
                std::process::exit(0);
            }
            ctx.request_repaint();
        }
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.debug_hook(ctx);
        let (redo, undo, space, step, reset) = ctx.input_mut(|i| {
            (
                i.consume_key(Modifiers::COMMAND | Modifiers::SHIFT, Key::Z) || i.consume_key(Modifiers::COMMAND, Key::Y),
                i.consume_key(Modifiers::COMMAND, Key::Z),
                i.key_pressed(Key::Space),
                i.key_pressed(Key::S) && !i.modifiers.command,
                i.key_pressed(Key::R) && !i.modifiers.command,
            )
        });
        if redo {
            self.do_redo();
        } else if undo {
            self.do_undo();
        }
        if space {
            self.toggle_play();
        }
        if step {
            self.do_step();
        }
        if reset {
            self.do_reset();
        }
        if let Some(sc) = &mut self.scn {
            if sc.running {
                sc.accum += ctx.input(|i| i.stable_dt) * sc.rate;
                let n = sc.accum as usize;
                sc.accum -= n as f32;
                for _ in 0..n {
                    self.tick_scenario();
                }
                ctx.request_repaint();
            }
        }
        if self.running {
            self.advance(10f32.powf(self.speed) as usize);
            ctx.request_repaint();
        }
        if self.mode == Mode::Traffic {
            self.traffic.get_or_insert_with(traffic::TrafficView::new).tick(ctx);
            egui::SidePanel::left("side").default_width(440.0).width_range(380.0..=560.0).show(ctx, |ui| {
                self.header(ui);
                egui::ScrollArea::vertical().show(ui, |ui| self.side_panel(ui));
            });
            egui::CentralPanel::default().frame(egui::Frame::NONE).show(ctx, |ui| {
                if let Some(r) = &mut self.traffic {
                    r.canvas(ui);
                }
            });
            return;
        }
        if self.mode == Mode::Roads {
            if let Some(r) = &mut self.roads {
                r.tick(ctx);
            }
            egui::SidePanel::left("side").min_width(340.0).show(ctx, |ui| {
                self.header(ui);
                egui::ScrollArea::vertical().show(ui, |ui| self.side_panel(ui));
            });
            egui::CentralPanel::default().frame(egui::Frame::NONE).show(ctx, |ui| {
                if let Some(r) = &mut self.roads {
                    r.canvas(ui);
                }
            });
            return;
        }
        let mut building = false;
        for p in &mut self.panes {
            if p.poll_ch_job() | p.poll_hl_job() {
                ctx.request_repaint();
            }
            building |= p.ch_job.is_some() | p.hl_job.is_some();
        }
        if building {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        egui::SidePanel::left("side").min_width(300.0).show(ctx, |ui| {
            self.header(ui);
            egui::ScrollArea::vertical().show(ui, |ui| self.side_panel(ui));
        });
        egui::CentralPanel::default().frame(egui::Frame::NONE).show(ctx, |ui| {
            let shown = self.shown();
            let slots: Vec<usize> = if self.scn.is_some() {
                vec![0]
            } else if self.overlaid {
                vec![shown.first().copied().unwrap_or(0)]
            } else if shown.is_empty() {
                vec![0]
            } else {
                shown
            };
            let n = slots.len();
            let full = ui.available_rect_before_wrap();
            // choose the column count that gives the largest cells for this window and map shape
            let (gw, gh) = (self.grid.w as f32, self.grid.h as f32);
            let cell_for = |cols: usize| {
                let rows = n.div_ceil(cols);
                (full.width() / cols as f32 / gw).min(full.height() / rows as f32 / gh)
            };
            let cols = (1..=n).max_by(|&a, &b| cell_for(a).partial_cmp(&cell_for(b)).unwrap()).unwrap_or(1);
            let rows = n.div_ceil(cols);
            let (tw, th) = (full.width() / cols as f32, full.height() / rows as f32);
            for (k, &i) in slots.iter().enumerate() {
                let (cx, cy) = (k % cols, k / cols);
                let r = Rect::from_min_size(full.min + Vec2::new(cx as f32 * tw, cy as f32 * th), Vec2::new(tw, th)).shrink(1.0);
                let mut child = ui.new_child(egui::UiBuilder::new().max_rect(r));
                self.canvas(&mut child, i);
            }
        });
    }
}

fn main() -> eframe::Result {
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1400.0, 850.0]).with_title("Shorter paths"),
        ..Default::default()
    };
    eframe::run_native("Shorter paths", opts, Box::new(|_| Ok(Box::new(App::new()))))
}
