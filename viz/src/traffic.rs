//! "City traffic" mode (demo 3): a city road network with *simulated* traffic. After every traffic
//! update the table shows what each method needs to stay correct (nothing, a landmark recompute, a CH
//! rebuild, a CCH customization) and what a query then costs; the driver scenario lets D* Lite repair
//! the plan of a vehicle en route, next to A* from scratch.
use crate::roads::{cache_tag, draw_line, fmt_time, fmt_us, Job};
use eframe::egui::{self, Color32, ColorImage, Pos2, Rect, TextureHandle, TextureOptions, Vec2};
use spcore::alt::{Alt, LandmarkStrategy};
use spcore::astar::{astar, dijkstra, AStar};
use spcore::cch::{Cch, CchStats};
use spcore::ch::{ch_query, Ch, ChParams};
use spcore::dstar::DStarLite;
use spcore::graph::{Cost, CsrGraph, Graph, INF};
use spcore::rng::Rng;
use spcore::persist::{load_alt, load_cch, load_ch, save_alt, save_cch, save_ch};
use spcore::roadnet::{available_graphs, load_graph, RoadGraph};
use spcore::rr::DynSssp;
use spcore::traffic::{costs_decreased, rush_hour, snapshot, Incident, TrafficModel};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::Instant;

/// CH and CCH are skipped above this many vertices ("skipped: too large").
const MAX_HIERARCHY_VERTICES: usize = 1_500_000;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pick {
    Start,
    Goal,
    Close,
}

#[derive(Clone)]
struct Pre<T> {
    data: T,
    ms: f64,
    mb: f64,
}

/// One row of the comparison table (all queries run on the *current* traffic).
struct Row {
    name: &'static str,
    colour: [u8; 3],
    /// what keeping this method correct costs after a traffic update
    maintenance: String,
    state: String,
    state_ok: bool,
    expanded: Option<u64>,
    us: Option<u64>,
    cost: Option<Cost>,
    answered: bool,
    path: Vec<u32>,
}

/// Average over random queries on the current traffic (one entry per method).
#[derive(Clone, Default)]
struct AvgRow {
    name: &'static str,
    expanded: f64,
    us: f64,
    /// answers that differ from Dijkstra on the current weights
    wrong: usize,
    queries: usize,
}

struct City {
    rg: Arc<RoadGraph>,
    tails: Arc<Vec<u32>>,
    /// edge ids, least important class first (so motorways are drawn last)
    order: Arc<Vec<usize>>,
    bucket: Vec<Vec<u32>>,
    bucket_dim: (usize, usize),
    bucket_size: f64,
    bounds: (f64, f64, f64, f64),
}

#[derive(Clone)]
struct EditRow {
    label: String,
    changed: usize,
    dstar: u64,
    astar: u64,
    rr: u64,
    rr_changed: usize,
}

/// D* Lite side of the driver: all the vehicle needs to keep moving. It lives on the UI thread while
/// idle and goes into the update job only for the (fast) repair, then comes back at once.
struct Driver {
    d: DStarLite<CsrGraph>,
    trail: Vec<u32>,
    arrived: bool,
    stuck: bool,
    /// vertices expanded by the last D* Lite repair
    dstar_marks: Arc<Vec<u32>>,
}

struct Repair {
    changed: usize,
    dstar: u64,
}

impl Driver {
    fn new(rg: &RoadGraph, cur: &CsrGraph, s: u32, t: u32, alt: Option<Arc<Alt>>) -> Driver {
        let geo = rg.geo_pair_owned();
        let h = move |a: u32, b: u32| match &alt {
            Some(al) => al.lower_bound(a, b).max(geo(a, b)),
            None => geo(a, b),
        };
        let mut d = DStarLite::new(cur.clone(), s, t, h);
        d.compute_shortest_path();
        let marks = (0..d.expanded_in.len() as u32).filter(|&v| d.expanded_in[v as usize] == d.batch).collect();
        Driver { d, trail: vec![s], arrived: s == t, stuck: false, dstar_marks: Arc::new(marks) }
    }

    /// Travel time (tenths of a second, at the current congestion) of the edge the vehicle takes next.
    fn next_cost(&self) -> Option<u32> {
        let v = self.d.next_step()?;
        self.d.graph().out_edges(self.d.start).filter(|e| e.to == v).map(|e| e.cost).min().map(|c| c as u32)
    }

    fn tick(&mut self) {
        if self.arrived || self.stuck {
            return;
        }
        match self.d.next_step() {
            Some(v) => {
                self.d.move_to(v);
                self.trail.push(v);
                self.arrived = v == self.d.goal;
            }
            None => self.stuck = true,
        }
    }

    /// Apply the model's current costs to the driver's graph and repair the plan.
    fn repair(&mut self, model: &TrafficModel, congestion: f64) -> Option<Repair> {
        let ch = model.apply(self.d.graph_mut(), congestion);
        if ch.is_empty() {
            return None;
        }
        self.d.update_edges(&ch);
        self.d.compute_shortest_path();
        self.dstar_marks = Arc::new((0..self.d.expanded_in.len() as u32).filter(|&v| self.d.expanded_in[v as usize] == self.d.batch).collect());
        self.stuck = self.d.next_step().is_none() && !self.arrived;
        Some(Repair { changed: ch.len(), dstar: self.d.batch_expanded })
    }

    fn info(&self) -> DrvInfo {
        DrvInfo { plan: self.d.plan(1_000_000), dist: self.d.start_distance(), batch_expanded: self.d.batch_expanded, total_expanded: self.d.stats.expanded, start: self.d.start, goal: self.d.goal }
    }
}

/// The driver's numbers at one moment (copied out so the job can go on without the driver).
#[derive(Clone)]
struct DrvInfo {
    plan: Vec<u32>,
    dist: Cost,
    batch_expanded: u64,
    total_expanded: u64,
    start: u32,
    goal: u32,
}

/// Measurement side: what D* Lite's repair is compared with. Runs after the vehicle has its new plan.
struct Meter {
    rr: DynSssp<CsrGraph>,
    alt: Option<Arc<Alt>>,
    use_alt: bool,
    edits: Vec<EditRow>,
    cum_dstar: u64,
    cum_astar: u64,
    /// D* Lite's distance equals the exact A* distance from the vehicle after the last repair
    verified: bool,
    astar_marks: Arc<Vec<u32>>,
}

impl Meter {
    fn new(rg: &RoadGraph, cur: &CsrGraph, info: &DrvInfo, alt: Option<Arc<Alt>>) -> Meter {
        let mut m = Meter {
            rr: DynSssp::new(cur.clone(), info.start),
            use_alt: alt.is_some(),
            alt,
            edits: Vec::new(),
            cum_dstar: 0,
            cum_astar: 0,
            verified: true,
            astar_marks: Arc::new(Vec::new()),
        };
        let (ast, cost, marks) = m.scratch(cur, rg, info.start, info.goal);
        m.verified = info.dist == cost;
        m.astar_marks = Arc::new(marks);
        m.edits.push(EditRow { label: "initial plan (current traffic)".into(), changed: 0, dstar: info.total_expanded, astar: ast, rr: m.rr.stats.expanded, rr_changed: 0 });
        m
    }

    /// A* from `s` with the same heuristic family as D* Lite: (expansions, cost, expanded vertices).
    fn scratch(&self, graph: &CsrGraph, rg: &RoadGraph, s: u32, t: u32) -> (u64, Cost, Vec<u32>) {
        let h: Box<dyn Fn(u32) -> Cost> = match (&self.alt, self.use_alt) {
            (Some(a), true) => Box::new(a.heuristic(t, rg.geo_heuristic_owned(t))),
            _ => Box::new(rg.geo_heuristic_owned(t)),
        };
        let mut a = AStar::new(graph, s, t, h);
        a.run();
        let marks = (0..a.closed.len() as u32).filter(|&v| a.closed[v as usize]).collect();
        (a.stats.expanded, a.stats.path_cost, marks)
    }

    #[allow(clippy::too_many_arguments)]
    fn measure(&mut self, rg: &RoadGraph, model: &TrafficModel, congestion: f64, label: String, rep: &Repair, info: &DrvInfo) {
        let ch2 = model.apply(self.rr.graph_mut(), congestion);
        let before = self.rr.stats.expanded;
        self.rr.update_edges(&ch2);
        let rr = self.rr.stats.expanded - before;
        let (ast, cost, marks) = self.scratch(self.rr.graph(), rg, info.start, info.goal);
        self.verified = info.dist == cost;
        self.astar_marks = Arc::new(marks);
        self.cum_dstar += rep.dstar;
        self.cum_astar += ast;
        self.edits.push(EditRow { label, changed: rep.changed, dstar: rep.dstar, astar: ast, rr, rr_changed: self.rr.last_changed });
    }
}

/// Everything the UI needs to draw and list about the driver.
#[derive(Clone)]
struct DriverSnap {
    plan: Vec<u32>,
    trail: Vec<u32>,
    pos: u32,
    edits: Vec<EditRow>,
    cum_dstar: u64,
    cum_astar: u64,
    verified: bool,
    use_alt: bool,
    arrived: bool,
    stuck: bool,
    dstar_marks: Arc<Vec<u32>>,
    astar_marks: Arc<Vec<u32>>,
    n_vertices: usize,
}

impl DriverSnap {
    fn new(d: &Driver) -> DriverSnap {
        let mut s = DriverSnap {
            plan: Vec::new(),
            trail: Vec::new(),
            pos: d.d.start,
            edits: Vec::new(),
            cum_dstar: 0,
            cum_astar: 0,
            verified: true,
            use_alt: false,
            arrived: false,
            stuck: false,
            dstar_marks: Arc::new(Vec::new()),
            astar_marks: Arc::new(Vec::new()),
            n_vertices: d.d.g.len(),
        };
        s.motion(d);
        s
    }

    /// Vehicle-side fields (cheap; refreshed after every step and every repair).
    fn motion(&mut self, d: &Driver) {
        self.plan = d.d.plan(1_000_000);
        self.trail = d.trail.clone();
        self.pos = d.d.start;
        self.arrived = d.arrived;
        self.stuck = d.stuck;
        self.dstar_marks = d.dstar_marks.clone();
    }

    /// Measurement-side fields (refreshed when the measuring part of an update is done).
    fn meter(&mut self, m: &Meter) {
        self.edits = m.edits.clone();
        self.cum_dstar = m.cum_dstar;
        self.cum_astar = m.cum_astar;
        self.verified = m.verified;
        self.use_alt = m.use_alt;
        self.astar_marks = m.astar_marks.clone();
        self.n_vertices = m.rr.g.len();
    }
}

/// Requests collected while an update job runs; the next job serves them all at once.
/// A base-map raster being drawn on a worker thread, with the view it is drawn for.
type BaseJob = (std::thread::JoinHandle<ColorImage>, (f64, f64), f64, Vec2);

#[derive(Default)]
struct Pending {
    any: bool,
    apply: Option<String>,
    start_driver: bool,
    customize: bool,
}

/// Input of one background update: traffic application, D* Lite repair, CCH customization,
/// the measurements and the comparison queries. Nothing here touches the UI.
struct UpdIn {
    gen: u32,
    rg: Arc<RoadGraph>,
    cur: Arc<CsrGraph>,
    model: Arc<TrafficModel>,
    congestion: f64,
    apply: Option<String>,
    start_driver: bool,
    driver_alt: bool,
    driver: Option<Driver>,
    meter: Option<Meter>,
    cch: Option<Cch>,
    cch_epoch: Option<u32>,
    cch_ms: Option<f64>,
    cch_auto: bool,
    customize_now: bool,
    alt: Option<Pre<Arc<Alt>>>,
    alt_snap: Arc<Vec<Cost>>,
    alt_stale: bool,
    ch: Option<Pre<Arc<Ch>>>,
    ch_epoch: u32,
    epoch: u32,
    skipped: bool,
    start: Option<u32>,
    goal: Option<u32>,
}

/// First result of an update, sent as soon as the vehicle has its new plan.
struct Stage1 {
    gen: u32,
    cur: Arc<CsrGraph>,
    /// (changed directed edges, time to apply) if the traffic actually changed
    changed: Option<(usize, f64)>,
    epoch: u32,
    alt_stale: bool,
    driver: Option<Driver>,
}

/// The rest: measurements, CCH and the comparison table.
struct UpdOut {
    gen: u32,
    cch: Option<Cch>,
    cch_epoch: Option<u32>,
    cch_ms: Option<f64>,
    meter: Option<Meter>,
    rows: Vec<Row>,
    ms: f64,
}

fn run_update(mut i: UpdIn, tx: std::sync::mpsc::Sender<Stage1>) -> UpdOut {
    let t0 = Instant::now();
    let (mut changed, mut epoch, mut alt_stale) = (None, i.epoch, i.alt_stale);
    let mut cur = i.cur;
    let mut rep = None;
    let label = i.apply.clone();
    if let Some(l) = &label {
        let _ = l;
        let t = Instant::now();
        let ch = i.model.apply(Arc::make_mut(&mut cur), i.congestion);
        if !ch.is_empty() {
            changed = Some((ch.len(), t.elapsed().as_secs_f64() * 1000.0));
            epoch += 1;
            if !i.alt_snap.is_empty() {
                alt_stale = costs_decreased(&i.alt_snap, &cur);
            }
            if let Some(d) = &mut i.driver {
                rep = d.repair(&i.model, i.congestion);
            }
        }
    }
    let mut new_driver = false;
    if i.start_driver {
        if let (Some(s), Some(t)) = (i.start, i.goal) {
            let alt = if i.driver_alt && !alt_stale { i.alt.as_ref().map(|a| a.data.clone()) } else { None };
            i.driver = Some(Driver::new(&i.rg, &cur, s, t, alt));
            i.meter = None;
            new_driver = true;
        }
    }
    let info = i.driver.as_ref().map(|d| d.info());
    // the vehicle can move again: hand the driver back before the slow measurements
    let _ = tx.send(Stage1 { gen: i.gen, cur: cur.clone(), changed, epoch, alt_stale, driver: i.driver.take() });
    drop(tx);
    let (mut cch_ms, mut cch_epoch) = (i.cch_ms, i.cch_epoch);
    if let Some(c) = &mut i.cch {
        if (changed.is_some() && i.cch_auto) || i.customize_now || cch_epoch.is_none() {
            let t = Instant::now();
            c.customize(&*cur);
            cch_ms = Some(t.elapsed().as_secs_f64() * 1000.0);
            cch_epoch = Some(epoch);
        }
    }
    if let Some(info) = &info {
        if new_driver {
            let alt = if i.driver_alt && !alt_stale { i.alt.as_ref().map(|a| a.data.clone()) } else { None };
            i.meter = Some(Meter::new(&i.rg, &cur, info, alt));
        } else if let (Some(rep), Some(m), Some(l)) = (&rep, &mut i.meter, label) {
            m.measure(&i.rg, &i.model, i.congestion, l, rep, info);
        }
    }
    let rows = match (i.start, i.goal) {
        (Some(s), Some(t)) => compare_rows(&Cmp {
            rg: &i.rg,
            g: &cur,
            s,
            t,
            alt: i.alt.as_ref(),
            alt_stale,
            ch: i.ch.as_ref(),
            ch_epoch: i.ch_epoch,
            epoch,
            skipped: i.skipped,
            cch: i.cch.as_ref(),
            cch_epoch,
            cch_ms,
            drv: info.as_ref().map(|d| (d, i.meter.as_ref().is_none_or(|m| m.verified))),
        }),
        _ => Vec::new(),
    };
    UpdOut { gen: i.gen, cch: i.cch, cch_epoch, cch_ms, meter: i.meter, rows, ms: t0.elapsed().as_secs_f64() * 1000.0 }
}

struct Cmp<'a> {
    rg: &'a RoadGraph,
    g: &'a CsrGraph,
    s: u32,
    t: u32,
    alt: Option<&'a Pre<Arc<Alt>>>,
    alt_stale: bool,
    ch: Option<&'a Pre<Arc<Ch>>>,
    ch_epoch: u32,
    epoch: u32,
    skipped: bool,
    cch: Option<&'a Cch>,
    cch_epoch: Option<u32>,
    cch_ms: Option<f64>,
    drv: Option<(&'a DrvInfo, bool)>,
}

/// Run every method on the current query and describe what keeping it correct costs.
fn compare_rows(c: &Cmp) -> Vec<Row> {
    let (g, s, t, rg) = (c.g, c.s, c.t, c.rg);
    let mut rows = Vec::new();
    let mk = |name: &'static str, i: usize, maintenance: String, state: String, ok: bool, r: Option<&spcore::astar::PathResult>| Row {
        name,
        colour: ROW_COLOURS[i],
        maintenance,
        state,
        state_ok: ok,
        expanded: r.map(|r| r.stats.expanded),
        us: r.map(|r| r.stats.wall_time_us),
        cost: r.and_then(|r| r.cost),
        answered: r.is_some(),
        path: r.map(|r| r.path.clone()).unwrap_or_default(),
    };
    let truth = dijkstra(g, s, t);
    rows.push(mk("Dijkstra", 0, "none".into(), "exact".into(), true, Some(&truth)));
    let a = astar(g, s, t, rg.geo_heuristic(t));
    rows.push(mk("A* (geographic)", 1, "none".into(), "exact".into(), true, Some(&a)));
    match c.alt {
        Some(p) => {
            let r = astar(g, s, t, p.data.heuristic(t, |_| 0));
            let (st, ok) = if c.alt_stale { ("STALE: a cost dropped".to_string(), false) } else { ("valid (costs only rose)".to_string(), true) };
            let ms = p.data.preprocessing_us as f64 / 1000.0;
            rows.push(mk("ALT16", 2, format!("recompute {ms:.0} ms, {:.0} MB{}", p.mb, cache_tag(ms, p.ms)), st, ok, Some(&r)));
        }
        None => rows.push(mk("ALT16", 2, "building...".into(), "not built".into(), false, None)),
    }
    match c.ch {
        Some(p) => {
            let r = ch_query(&p.data, s, t, true);
            let stale = c.ch_epoch != c.epoch;
            let st = if stale { format!("STALE: old weights (update {}, now {})", c.ch_epoch, c.epoch) } else { "current".to_string() };
            let ms = p.data.build.contraction_ms;
            rows.push(mk("CH", 3, format!("rebuild {ms:.0} ms, {:.0} MB{}", p.mb, cache_tag(ms, p.ms)), st, !stale, Some(&r)));
        }
        None => {
            let m = if c.skipped { "skipped: too large".to_string() } else { "building...".to_string() };
            rows.push(mk("CH", 3, m, "not built".into(), false, None));
        }
    }
    match (c.cch, c.cch_epoch) {
        (Some(cc), Some(e)) if e == c.epoch => {
            let r = cc.query(s, t);
            rows.push(mk("Customizable CH", 4, format!("customize {:.0} ms", c.cch_ms.unwrap_or(0.0)), "customized, current".into(), true, Some(&r)));
        }
        (Some(_), _) => rows.push(mk("Customizable CH", 4, format!("customize {:.0} ms", c.cch_ms.unwrap_or(0.0)), "needs customization".into(), false, None)),
        _ => {
            let m = if c.skipped { "skipped: too large".to_string() } else { "building...".to_string() };
            rows.push(mk("Customizable CH", 4, m, "not built".into(), false, None));
        }
    }
    if let Some((d, verified)) = c.drv {
        let mut row = mk(
            "D* Lite (vehicle)",
            5,
            "repair, see below".into(),
            if verified { "repaired, equals exact A* from the vehicle".into() } else { "MISMATCH".into() },
            verified,
            None,
        );
        row.expanded = Some(d.batch_expanded);
        row.cost = (d.dist < INF).then_some(d.dist);
        row.answered = true;
        row.path = d.plan.clone();
        rows.push(row);
    }
    rows
}

pub struct TrafficView {
    cities: Vec<String>,
    selected: usize,
    city: Option<City>,
    load_msg: String,
    centre: (f64, f64),
    mpp: f64,
    base: Option<(TextureHandle, (f64, f64), f64, Vec2)>,
    base_dirty: bool,
    overlay: Option<(TextureHandle, (f64, f64), f64, Vec2)>,
    overlay_dirty: bool,
    // traffic
    cur: Arc<CsrGraph>,
    model: Option<Arc<TrafficModel>>,
    congestion: f64,
    epoch: u32,
    updates: u32,
    last_update: Option<(usize, f64)>,
    /// duration of the last background update job (apply, repair, queries)
    upd_ms: f64,
    pumped: Instant,
    rush: Option<f64>,
    rush_clock: f64,
    n_incidents: usize,
    show_congestion: bool,
    // query
    start: Option<u32>,
    goal: Option<u32>,
    pick: Pick,
    rows: Vec<Row>,
    show_row: [bool; 6],
    // preprocessing
    alt: Option<Pre<Arc<Alt>>>,
    alt_snap: Arc<Vec<Cost>>,
    alt_stale: bool,
    alt_job: Option<Job<(Alt, f64, Vec<Cost>)>>,
    ch: Option<Pre<Arc<Ch>>>,
    ch_epoch: u32,
    ch_job: Option<Job<(Ch, f64, u32)>>,
    cch: Option<Cch>,
    cch_epoch: Option<u32>,
    cch_job: Option<Job<Cch>>,
    cch_info: Option<(CchStats, f64)>,
    cch_auto: bool,
    cch_last_ms: Option<f64>,
    avg_job: Option<Job<Vec<AvgRow>>>,
    avg_rows: Vec<AvgRow>,
    avg_n: usize,
    skipped: Option<String>,
    // driver and background update
    driver: Option<Driver>,
    snap: Option<DriverSnap>,
    meter: Option<Meter>,
    stage1: Option<std::sync::mpsc::Receiver<Stage1>>,
    upd: Option<Job<UpdOut>>,
    pend: Pending,
    /// bumped whenever the query or the driver is invalidated; stale job results are dropped
    gen: u32,
    base_job: Option<BaseJob>,
    demo_queue: VecDeque<&'static str>,
    driver_alt: bool,
    playing: bool,
    sim_speed: f32, // simulated seconds per real second
    tick_accum: f32,
    show_dstar: bool,
    show_astar: bool,
}

fn seg_dist(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let l2 = dx * dx + dy * dy;
    let t = if l2 == 0.0 { 0.0 } else { (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / l2).clamp(0.0, 1.0) };
    ((p.0 - a.0 - t * dx).powi(2) + (p.1 - a.1 - t * dy).powi(2)).sqrt()
}

const ROW_COLOURS: [[u8; 3]; 6] = [[60, 120, 255], [255, 140, 30], [220, 70, 200], [240, 60, 60], [40, 200, 200], [30, 200, 90]];

impl TrafficView {
    pub fn new() -> Self {
        let cities = available_graphs();
        let want = std::env::var("VIZ_CITY").unwrap_or_else(|_| "Bratislava".into());
        let selected = cities.iter().position(|c| *c == want).unwrap_or(0);
        let mut v = TrafficView {
            cities,
            selected,
            city: None,
            load_msg: String::new(),
            centre: (0.0, 0.0),
            mpp: 10.0,
            base: None,
            base_dirty: true,
            overlay: None,
            overlay_dirty: true,
            cur: Arc::new(CsrGraph::from_edges(0, &[], vec![])),
            model: None,
            congestion: 0.0,
            epoch: 0,
            updates: 0,
            last_update: None,
            upd_ms: 0.0,
            pumped: Instant::now(),
            rush: None,
            rush_clock: 0.0,
            n_incidents: 5,
            show_congestion: true,
            start: None,
            goal: None,
            pick: Pick::Start,
            rows: Vec::new(),
            show_row: [true; 6],
            alt: None,
            alt_snap: Arc::new(Vec::new()),
            alt_stale: false,
            alt_job: None,
            ch: None,
            ch_epoch: 0,
            ch_job: None,
            cch: None,
            cch_epoch: None,
            cch_job: None,
            cch_info: None,
            cch_auto: true,
            cch_last_ms: None,
            avg_job: None,
            avg_rows: Vec::new(),
            avg_n: 100,
            skipped: None,
            driver: None,
            snap: None,
            meter: None,
            stage1: None,
            upd: None,
            pend: Pending::default(),
            gen: 0,
            base_job: None,
            demo_queue: VecDeque::new(),
            driver_alt: false,
            playing: false,
            sim_speed: 60.0,
            tick_accum: 0.0,
            show_dstar: true,
            show_astar: true,
        };
        if !v.cities.is_empty() {
            v.load_selected();
        }
        v
    }

    /// Scripted setups for screenshots (`VIZ_DEMO=table|driver`); steps run as the background job allows.
    pub fn demo(&mut self, kind: &str) {
        self.random_pair();
        self.congestion = 0.8;
        self.n_incidents = 6;
        self.demo_queue.push_back("incidents");
        if kind == "avg" {
            self.demo_queue.extend(["wait", "wait", "wait", "avg"]);
        }
        if kind == "driver" {
            self.demo_queue.extend(["driver", "drive", "close", "close"]);
        }
    }

    fn demo_step(&mut self) {
        let Some(step) = self.demo_queue.pop_front() else { return };
        match step {
            "incidents" => self.add_incidents(),
            "driver" => self.start_driver(),
            "wait" => {}
            "avg" => self.start_avg(),
            "drive" => {
                if let Some(d) = &mut self.driver {
                    for _ in 0..8 {
                        d.tick();
                    }
                    if let Some(sn) = &mut self.snap {
                        sn.motion(d);
                    }
                }
            }
            _ => self.close_route_ahead(),
        }
    }

    fn load_selected(&mut self) {
        let Some(name) = self.cities.get(self.selected).cloned() else { return };
        self.alt = None;
        self.ch = None;
        self.cch = None;
        self.alt_job = None;
        self.ch_job = None;
        self.cch_job = None;
        self.cch_epoch = None;
        self.cch_last_ms = None;
        self.avg_job = None;
        self.avg_rows.clear();
        self.invalidate();
        self.upd = None;
        self.stage1 = None;
        self.pend = Pending::default();
        self.cch_info = None;
        self.demo_queue.clear();
        self.rows.clear();
        self.start = None;
        self.goal = None;
        self.rush = None;
        self.congestion = 0.0;
        self.epoch = 0;
        self.updates = 0;
        self.last_update = None;
        self.skipped = None;
        self.base = None;
        self.overlay = None;
        match load_graph(&name) {
            Ok(rg) => {
                let rg = Arc::new(rg);
                let n = rg.graph.num_vertices();
                let tails = Arc::new(rg.graph.tails());
                let mut order: Vec<usize> = (0..rg.graph.num_edges()).collect();
                order.sort_by_key(|&e| std::cmp::Reverse(rg.edge_class[e]));
                let order = Arc::new(order);
                let b = rg.bounds();
                let size = 400.0;
                let dim = (((b.2 - b.0) / size) as usize + 1, ((b.3 - b.1) / size) as usize + 1);
                let mut bucket = vec![Vec::new(); dim.0 * dim.1];
                for v in 0..n as u32 {
                    let (x, y) = rg.graph.coord(v).unwrap();
                    bucket[(((y - b.1) / size) as usize) * dim.0 + ((x - b.0) / size) as usize].push(v);
                }
                self.centre = ((b.0 + b.2) / 2.0, (b.1 + b.3) / 2.0);
                self.mpp = ((b.2 - b.0) / 900.0).max((b.3 - b.1) / 700.0).max(0.5);
                self.load_msg = format!("{name}: {n} vertices, {} edges", rg.graph.num_edges());
                self.cur = Arc::new(rg.graph.clone());
                self.model = Some(Arc::new(TrafficModel::new(&rg, 1)));
                self.city = Some(City { rg, tails, order, bucket, bucket_dim: dim, bucket_size: size, bounds: b });
                self.base_dirty = true;
                self.preprocess_free_flow();
            }
            Err(e) => {
                self.load_msg = format!("cannot load {name}: {e}");
                self.city = None;
            }
        }
    }

    fn nearest_vertex(&self, x: f64, y: f64) -> Option<u32> {
        let l = self.city.as_ref()?;
        let (bx, by) = (((x - l.bounds.0) / l.bucket_size).floor() as i64, ((y - l.bounds.1) / l.bucket_size).floor() as i64);
        let mut best: Option<(f64, u32)> = None;
        let max_ring = l.bucket_dim.0.max(l.bucket_dim.1) as i64;
        for ring in 0..=max_ring {
            for cy in (by - ring)..=(by + ring) {
                for cx in (bx - ring)..=(bx + ring) {
                    if (cx - bx).abs().max((cy - by).abs()) != ring || cx < 0 || cy < 0 || cx as usize >= l.bucket_dim.0 || cy as usize >= l.bucket_dim.1 {
                        continue;
                    }
                    for &v in &l.bucket[cy as usize * l.bucket_dim.0 + cx as usize] {
                        let (vx, vy) = l.rg.graph.coord(v).unwrap();
                        let d = (vx - x).powi(2) + (vy - y).powi(2);
                        if best.is_none_or(|b| d < b.0) {
                            best = Some((d, v));
                        }
                    }
                }
            }
            if let Some((d, _)) = best {
                if d.sqrt() <= ring as f64 * l.bucket_size {
                    break;
                }
            }
        }
        best.map(|b| b.1)
    }

    /// The road segment (edge id, either direction) closest to a world point.
    fn nearest_edge(&self, x: f64, y: f64) -> Option<usize> {
        let v = self.nearest_vertex(x, y)?;
        let l = self.city.as_ref()?;
        let g = &l.rg.graph;
        let mut cands: Vec<usize> = g.out_range(v).collect();
        for e in g.in_edges(v) {
            cands.extend(g.out_range(e.to).filter(|&id| g.edge_head(id) == v));
        }
        let dist = |e: usize| {
            let mut pts = vec![g.coord(l.tails[e]).unwrap()];
            pts.extend(l.rg.edge_points(e).iter().map(|p| (p.0 as f64, p.1 as f64)));
            pts.push(g.coord(g.edge_head(e)).unwrap());
            pts.windows(2).map(|w| seg_dist((x, y), w[0], w[1])).fold(f64::MAX, f64::min)
        };
        cands.into_iter().min_by(|&a, &b| dist(a).partial_cmp(&dist(b)).unwrap())
    }

    fn to_screen(&self, rect: Rect, p: (f64, f64)) -> Pos2 {
        Pos2::new(rect.center().x + ((p.0 - self.centre.0) / self.mpp) as f32, rect.center().y - ((p.1 - self.centre.1) / self.mpp) as f32)
    }
    fn to_world(&self, rect: Rect, p: Pos2) -> (f64, f64) {
        (self.centre.0 + (p.x - rect.center().x) as f64 * self.mpp, self.centre.1 - (p.y - rect.center().y) as f64 * self.mpp)
    }

    // ---- preprocessing ----
    fn preprocess_free_flow(&mut self) {
        self.start_alt(true);
        self.start_ch(true);
        self.start_cch();
    }

    fn too_large(&self) -> bool {
        self.city.as_ref().is_some_and(|c| c.rg.graph.num_vertices() > MAX_HIERARCHY_VERTICES)
    }

    /// `cached`: free-flow build that may use and refresh the disk cache (only valid before any traffic).
    fn start_alt(&mut self, cached: bool) {
        if self.alt_job.is_some() || self.city.is_none() {
            return;
        }
        let g = self.cur.clone();
        let name = self.city.as_ref().map(|c| c.rg.name.clone()).unwrap_or_default();
        let handle = std::thread::spawn(move || {
            let t = Instant::now();
            let a = cached.then(|| load_alt(&name, &g, 16)).flatten().unwrap_or_else(|| {
                let a = Alt::build(&*g, 16, LandmarkStrategy::Farthest, false);
                if cached {
                    let _ = save_alt(&name, &g, &a);
                }
                a
            });
            (a, t.elapsed().as_secs_f64() * 1000.0, snapshot(&g))
        });
        self.alt_job = Some(Job { handle, progress: Arc::new(AtomicUsize::new(0)), total: 1 });
    }

    fn start_ch(&mut self, cached: bool) {
        if self.ch_job.is_some() || self.city.is_none() {
            return;
        }
        if self.too_large() {
            self.skipped = Some(format!("CH and CCH skipped: too large ({} vertices)", self.cur.num_vertices()));
            return;
        }
        let g = self.cur.clone();
        let epoch = self.epoch;
        let progress = Arc::new(AtomicUsize::new(0));
        let pr = progress.clone();
        let total = g.num_vertices();
        let name = self.city.as_ref().map(|c| c.rg.name.clone()).unwrap_or_default();
        let handle = std::thread::spawn(move || {
            let t = Instant::now();
            let c = cached.then(|| load_ch(&name, &g, &ChParams::default())).flatten().unwrap_or_else(|| {
                let c = Ch::build_with_progress(&*g, ChParams::default(), |d, _| pr.store(d, Ordering::Relaxed));
                if cached {
                    let _ = save_ch(&name, &g, &c);
                }
                c
            });
            (c, t.elapsed().as_secs_f64() * 1000.0, epoch)
        });
        self.ch_job = Some(Job { handle, progress, total });
    }

    fn start_cch(&mut self) {
        if self.cch_job.is_some() || self.cch_info.is_some() || self.city.is_none() || self.too_large() {
            return;
        }
        let g = self.cur.clone();
        let name = self.city.as_ref().map(|c| c.rg.name.clone()).unwrap_or_default();
        let handle = std::thread::spawn(move || {
            if let Some((c, _ms)) = load_cch(&name, &g) {
                return c;
            }
            let c = Cch::build_structure(&*g);
            let _ = save_cch(&name, &g, &c);
            c
        });
        self.cch_job = Some(Job { handle, progress: Arc::new(AtomicUsize::new(0)), total: 1 });
    }

    /// Drop the driver and everything computed for the old query; results of a job that started
    /// before this are ignored when they arrive.
    fn invalidate(&mut self) {
        self.gen += 1;
        self.driver = None;
        self.snap = None;
        self.meter = None;
        self.playing = false;
        self.overlay_dirty = true;
    }

    /// Collect finished background work, advance the vehicle and the rush hour, serve requests.
    /// Average Dijkstra, A*, ALT, CH (and CCH) over random queries on the current weights.
    /// The four searches run on a worker thread; CCH is not shareable, so a capped sample runs here.
    fn start_avg(&mut self) {
        let Some(city) = &self.city else { return };
        if self.avg_job.is_some() {
            return;
        }
        let (rg, g) = (city.rg.clone(), self.cur.clone());
        let alt = self.alt.as_ref().map(|p| p.data.clone());
        let ch = self.ch.as_ref().map(|p| p.data.clone());
        let (q, n) = (self.avg_n, g.num_vertices());
        let mut rng = Rng::new(31);
        let pairs: Vec<(u32, u32)> = (0..q).map(|_| (rng.below(n) as u32, rng.below(n) as u32)).collect();
        // CCH sample (only when it is customized for the current weights)
        let mut cch_row = None;
        if let (Some(c), Some(e)) = (&self.cch, self.cch_epoch) {
            if e == self.epoch {
                let m = pairs.len().min(150);
                let mut row = AvgRow { name: "Customizable CH", queries: m, ..Default::default() };
                for &(s, t) in &pairs[..m] {
                    let r = c.query(s, t);
                    row.expanded += r.stats.expanded as f64 / m as f64;
                    row.us += r.stats.wall_time_us as f64 / m as f64;
                    row.wrong += (r.cost != dijkstra(&g, s, t).cost) as usize;
                }
                cch_row = Some(row);
            }
        }
        let progress = Arc::new(AtomicUsize::new(0));
        let pr = progress.clone();
        let handle = std::thread::spawn(move || {
            let mut rows: Vec<AvgRow> = ["Dijkstra", "A* (geographic)", "ALT16", "CH"].iter().map(|&name| AvgRow { name, queries: q, ..Default::default() }).collect();
            if alt.is_none() {
                rows[2].queries = 0;
            }
            if ch.is_none() {
                rows[3].queries = 0;
            }
            for (k, &(s, t)) in pairs.iter().enumerate() {
                let truth = dijkstra(&g, s, t);
                let mut add = |i: usize, r: &spcore::astar::PathResult| {
                    rows[i].expanded += r.stats.expanded as f64 / q as f64;
                    rows[i].us += r.stats.wall_time_us as f64 / q as f64;
                    rows[i].wrong += (r.cost != truth.cost) as usize;
                };
                add(0, &truth);
                add(1, &astar(&*g, s, t, rg.geo_heuristic(t)));
                if let Some(a) = &alt {
                    add(2, &astar(&*g, s, t, a.heuristic(t, |_| 0)));
                }
                if let Some(c) = &ch {
                    add(3, &ch_query(c, s, t, true));
                }
                pr.store(k + 1, Ordering::Relaxed);
            }
            rows.retain(|r| r.queries > 0);
            rows.extend(cch_row);
            rows
        });
        self.avg_job = Some(Job { handle, progress, total: q.max(1) });
    }

    pub fn tick(&mut self, ctx: &egui::Context) {
        let mut refresh = false;
        if self.avg_job.as_ref().is_some_and(|j| j.handle.is_finished()) {
            if let Ok(rows) = self.avg_job.take().unwrap().handle.join() {
                self.avg_rows = rows;
            }
        }
        if self.alt_job.as_ref().is_some_and(|j| j.handle.is_finished()) {
            if let Ok((a, ms, snap)) = self.alt_job.take().unwrap().handle.join() {
                let mb = a.memory_bytes() as f64 / 1e6;
                self.alt_stale = costs_decreased(&snap, &self.cur);
                self.alt_snap = Arc::new(snap);
                self.alt = Some(Pre { data: Arc::new(a), ms, mb });
                refresh = true;
            }
        }
        if self.ch_job.as_ref().is_some_and(|j| j.handle.is_finished()) {
            if let Ok((c, ms, epoch)) = self.ch_job.take().unwrap().handle.join() {
                let mb = c.memory_bytes() as f64 / 1e6;
                self.ch = Some(Pre { data: Arc::new(c), ms, mb });
                self.ch_epoch = epoch;
                refresh = true;
            }
        }
        if self.cch_job.as_ref().is_some_and(|j| j.handle.is_finished()) {
            if let Ok(c) = self.cch_job.take().unwrap().handle.join() {
                self.cch_info = Some((c.stats.clone(), c.memory_bytes() as f64 / 1e6));
                self.cch = Some(c);
                self.request(None, false, true);
            }
        }
        self.poll_stage1();
        if self.upd.as_ref().is_some_and(|j| j.handle.is_finished()) {
            self.poll_stage1();
            self.stage1 = None;
            let j = self.upd.take().unwrap();
            if let Ok(out) = j.handle.join() {
                self.finish_update(out);
            }
        }
        if refresh {
            self.request(None, false, false);
        }
        // never let one slow frame turn into a burst of steps or rush-hour jumps
        if std::env::var("VIZ_PROFILE").is_ok() {
            let raw = ctx.input(|i| i.unstable_dt);
            if raw > 0.12 && (self.upd.is_some() || self.base_job.is_some()) {
                eprintln!("slow frame: {:.0} ms at t={:.1}s (update job {}, raster job {})", raw * 1000.0, ctx.input(|i| i.time), self.upd.is_some(), self.base_job.is_some());
            }
        }
        let dt = ctx.input(|i| i.stable_dt).min(0.05);
        if let Some(t) = self.rush {
            // simulated time, shared with the vehicle: one 30 min step of the day per 1800 simulated seconds;
            // with a driver the day only advances while the vehicle is driving
            if self.driver.is_none() || self.playing {
                self.rush_clock += (dt * self.sim_speed) as f64;
            }
            if self.rush_clock >= 1800.0 {
                self.rush_clock = 0.0;
                let t = t + 1.0 / 48.0;
                if t > 1.0 {
                    self.rush = None;
                    self.congestion = 0.0;
                    self.apply_traffic("rush hour over".into());
                } else {
                    self.rush = Some(t);
                    self.congestion = rush_hour(t);
                    self.apply_traffic(format!("rush hour {}", clock(t)));
                }
            }
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        if self.playing {
            if let Some(d) = &mut self.driver {
                // simulated time in tenths of a second; each edge costs its weight, so a slow road takes longer
                self.tick_accum += dt * self.sim_speed * 10.0;
                let mut steps = 0;
                while steps < 8 && !(d.arrived || d.stuck) {
                    let c = d.next_cost().unwrap_or(1).max(1) as f32;
                    if self.tick_accum < c {
                        break;
                    }
                    self.tick_accum -= c;
                    d.tick();
                    steps += 1;
                }
                if steps == 8 || d.arrived || d.stuck {
                    self.tick_accum = 0.0; // never save up a burst
                }
                if steps > 0 {
                    if let Some(sn) = &mut self.snap {
                        sn.motion(d);
                    }
                    if d.arrived || d.stuck {
                        self.playing = false;
                    }
                }
            }
            ctx.request_repaint();
        }
        if self.upd.is_none() && !self.pend.any && !self.demo_queue.is_empty() {
            self.demo_step();
        }
        self.pump();
        if self.alt_job.is_some() || self.ch_job.is_some() || self.cch_job.is_some() || self.upd.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
        }
    }

    // ---- traffic ----
    /// Ask for a background update: apply the model's traffic (if `apply`), repair the driver, start a
    /// driver, customize the CCH, and re-run the queries. Requests made while a job runs are merged.
    fn request(&mut self, apply: Option<String>, start_driver: bool, customize: bool) {
        if let Some(l) = apply {
            self.pend.apply = Some(match self.pend.apply.take() {
                Some(old) if old != l => format!("{old} + {l}"),
                _ => l,
            });
        }
        self.pend.start_driver |= start_driver;
        self.pend.customize |= customize;
        self.pend.any = true;
        self.pump();
    }

    fn pump(&mut self) {
        if self.upd.is_some() || !self.pend.any {
            return;
        }
        let (Some(city), Some(model)) = (&self.city, &self.model) else {
            self.pend = Pending::default();
            return;
        };
        let p = std::mem::take(&mut self.pend);
        let inp = UpdIn {
            gen: self.gen,
            rg: city.rg.clone(),
            cur: self.cur.clone(),
            model: model.clone(),
            congestion: self.congestion,
            apply: p.apply,
            start_driver: p.start_driver,
            driver_alt: self.driver_alt,
            driver: self.driver.take(),
            meter: self.meter.take(),
            cch: self.cch.take(),
            cch_epoch: self.cch_epoch,
            cch_ms: self.cch_last_ms,
            cch_auto: self.cch_auto,
            customize_now: p.customize,
            alt: self.alt.clone(),
            alt_snap: self.alt_snap.clone(),
            alt_stale: self.alt_stale,
            ch: self.ch.clone(),
            ch_epoch: self.ch_epoch,
            epoch: self.epoch,
            skipped: self.skipped.is_some(),
            start: self.start,
            goal: self.goal,
        };
        let (tx, rx) = std::sync::mpsc::channel();
        self.pumped = Instant::now();
        self.stage1 = Some(rx);
        let handle = std::thread::spawn(move || run_update(inp, tx));
        self.upd = Some(Job { handle, progress: Arc::new(AtomicUsize::new(0)), total: 1 });
    }

    /// The vehicle's part of an update arrived: new graph, repaired plan; the vehicle may move again.
    fn poll_stage1(&mut self) {
        let Some(rx) = &self.stage1 else { return };
        let Ok(st) = rx.try_recv() else { return };
        if std::env::var("VIZ_PROFILE").is_ok() {
            eprintln!("vehicle may move again {:.0} ms after the request", self.pumped.elapsed().as_secs_f64() * 1e3);
        }
        if let Some((n, ms)) = st.changed {
            self.updates += 1;
            self.last_update = Some((n, ms));
            self.base_dirty = true;
        }
        self.cur = st.cur;
        self.epoch = st.epoch;
        self.alt_stale = st.alt_stale;
        if st.gen == self.gen {
            if let Some(d) = st.driver {
                match &mut self.snap {
                    Some(sn) => sn.motion(&d),
                    None => self.snap = Some(DriverSnap::new(&d)),
                }
                self.driver = Some(d);
            }
            self.tick_accum = 0.0;
            self.overlay_dirty = true;
        }
    }

    fn finish_update(&mut self, out: UpdOut) {
        self.upd_ms = out.ms;
        if std::env::var("VIZ_PROFILE").is_ok() {
            eprintln!("update complete after {:.0} ms", out.ms);
        }
        if let Some(c) = out.cch {
            self.cch_info = Some((c.stats.clone(), c.memory_bytes() as f64 / 1e6));
            self.cch = Some(c);
        }
        self.cch_epoch = out.cch_epoch;
        self.cch_last_ms = out.cch_ms;
        if out.gen == self.gen {
            if let (Some(m), Some(sn)) = (&out.meter, &mut self.snap) {
                sn.meter(m);
            }
            self.meter = out.meter;
            self.rows = out.rows;
            self.overlay_dirty = true;
        } else {
            // the query changed meanwhile: its table and measurements are void; compute them afresh
            self.pend.any = true;
        }
        if self.driver.as_ref().is_some_and(|d| d.arrived || d.stuck) {
            self.playing = false;
        }
    }

    fn apply_traffic(&mut self, label: String) {
        self.request(Some(label), false, false);
    }

    fn compare(&mut self) {
        self.request(None, false, false);
    }

    fn add_incidents(&mut self) {
        if let Some(m) = &mut self.model {
            let mut rng = Rng::new(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64));
            Arc::make_mut(m).random_incidents(&mut rng, self.n_incidents, 0.6);
        }
        self.apply_traffic("random incidents".into());
    }

    fn clear_incidents(&mut self) {
        if let Some(m) = &mut self.model {
            Arc::make_mut(m).clear_incidents();
        }
        self.apply_traffic("incidents cleared".into());
    }

    /// Close a road segment on the route ahead of the vehicle (or on the Dijkstra route).
    fn close_route_ahead(&mut self) {
        let path: Vec<u32> = match &self.snap {
            Some(d) => d.plan.clone(),
            None => self.rows.first().map(|r| r.path.clone()).unwrap_or_default(),
        };
        if path.len() < 4 {
            return;
        }
        let (Some(city), Some(model)) = (&self.city, &mut self.model) else { return };
        let g = &city.rg.graph;
        let mut rng = Rng::new(self.updates as u64 * 31 + path.len() as u64);
        let k = path.len() / 4 + rng.below((path.len() / 2).max(1));
        let k = k.min(path.len() - 2);
        if let Some(e) = g.out_range(path[k]).find(|&e| g.edge_head(e) == path[k + 1]) {
            Arc::make_mut(model).close_edge(e);
            self.apply_traffic("road closed on the route".into());
        }
    }

    fn close_at(&mut self, w: (f64, f64)) {
        if let Some(e) = self.nearest_edge(w.0, w.1) {
            if let Some(m) = &mut self.model {
                Arc::make_mut(m).close_edge(e);
            }
            self.apply_traffic("road closed by click".into());
        }
    }

    // ---- queries ----
    fn random_pair(&mut self) {
        let Some(l) = &self.city else { return };
        let n = l.rg.graph.num_vertices();
        let diag = ((l.bounds.2 - l.bounds.0).powi(2) + (l.bounds.3 - l.bounds.1).powi(2)).sqrt();
        let mut rng = Rng::new(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(7, |d| d.as_nanos() as u64));
        for _ in 0..300 {
            let (a, b) = (rng.below(n) as u32, rng.below(n) as u32);
            let (pa, pb) = (l.rg.graph.coord(a).unwrap(), l.rg.graph.coord(b).unwrap());
            if ((pa.0 - pb.0).powi(2) + (pa.1 - pb.1).powi(2)).sqrt() > diag * 0.4 {
                self.start = Some(a);
                self.goal = Some(b);
                break;
            }
        }
        self.invalidate();
        self.rows.clear();
        self.compare();
    }

    fn start_driver(&mut self) {
        if self.start.is_none() || self.goal.is_none() {
            return;
        }
        self.gen += 1;
        self.driver = None;
        self.snap = None;
        self.meter = None;
        self.playing = false;
        self.request(None, true, false);
    }

    // ---- rendering ----
    fn render_overlay(&self, size: Vec2) -> ColorImage {
        let (w, h) = (size.x as usize, size.y as usize);
        let mut img = vec![Color32::TRANSPARENT; w * h];
        let (Some(l), Some(d)) = (&self.city, &self.snap) else { return ColorImage { size: [w, h], pixels: img } };
        let rect = Rect::from_min_size(Pos2::ZERO, size);
        let mut plot = |v: u32, col: Color32| {
            let p = self.to_screen(rect, l.rg.graph.coord(v).unwrap());
            let (x, y) = (p.x as i32, p.y as i32);
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (px, py) = (x + dx, y + dy);
                    if px >= 0 && py >= 0 && (px as usize) < w && (py as usize) < h {
                        img[py as usize * w + px as usize] = col;
                    }
                }
            }
        };
        if self.show_astar {
            for &v in d.astar_marks.iter() {
                plot(v, Color32::from_rgba_unmultiplied(255, 140, 30, 150));
            }
        }
        if self.show_dstar {
            for &v in d.dstar_marks.iter() {
                plot(v, Color32::from_rgba_unmultiplied(40, 230, 230, 230));
            }
        }
        ColorImage { size: [w, h], pixels: img }
    }

    fn route_polyline(&self, rect: Rect, path: &[u32]) -> Vec<Pos2> {
        let Some(l) = &self.city else { return vec![] };
        let g = &l.rg.graph;
        let mut out = Vec::new();
        for w in path.windows(2) {
            let (u, v) = (w[0], w[1]);
            let e = g.out_range(u).filter(|&e| g.edge_head(e) == v).min_by_key(|&e| self.cur.cost(e));
            out.push(self.to_screen(rect, g.coord(u).unwrap()));
            if let Some(e) = e {
                for p in l.rg.edge_points(e) {
                    out.push(self.to_screen(rect, (p.0 as f64, p.1 as f64)));
                }
            }
        }
        if let Some(&last) = path.last() {
            out.push(self.to_screen(rect, g.coord(last).unwrap()));
        }
        out
    }

    // ---- UI ----
    pub fn side(&mut self, ui: &mut egui::Ui) {
        if self.cities.is_empty() {
            ui.label("No imported road graphs found. Import some with:");
            ui.monospace("cargo run --release -p osm-import -- Bratislava");
            if ui.button("Rescan").clicked() {
                *self = TrafficView::new();
            }
            return;
        }
        ui.horizontal(|ui| {
            let before = self.selected;
            egui::ComboBox::from_id_salt("tcity").selected_text(&self.cities[self.selected]).show_ui(ui, |ui| {
                for (i, c) in self.cities.iter().enumerate() {
                    ui.selectable_value(&mut self.selected, i, c);
                }
            });
            if before != self.selected {
                self.load_selected();
            }
            if ui.button("Fit view").clicked() {
                if let Some(l) = &self.city {
                    let b = l.bounds;
                    self.centre = ((b.0 + b.2) / 2.0, (b.1 + b.3) / 2.0);
                    self.mpp = ((b.2 - b.0) / 900.0).max((b.3 - b.1) / 700.0).max(0.5);
                }
            }
        });
        ui.label(&self.load_msg);
        // fixed-height row so the spinner appearing does not shift the layout below
        ui.horizontal(|ui| {
            ui.set_min_height(20.0);
            if self.upd.is_some() {
                ui.spinner();
                ui.weak("updating in the background (repair, queries); the vehicle waits");
            }
        });
        if let Some(s) = &self.skipped {
            ui.colored_label(Color32::from_rgb(230, 160, 40), s);
        }
        for (name, job) in [("ALT landmarks", self.alt_job.as_ref().map(|j| (j.progress.load(Ordering::Relaxed), j.total))), ("CH", self.ch_job.as_ref().map(|j| (j.progress.load(Ordering::Relaxed), j.total))), ("CCH structure (order + elimination)", self.cch_job.as_ref().map(|j| (j.progress.load(Ordering::Relaxed), j.total)))] {
            if let Some((d, t)) = job {
                if t > 1 {
                    ui.add(egui::ProgressBar::new(d as f32 / t as f32).text(format!("building {name}: {d} / {t}")));
                } else {
                    ui.label(format!("building {name}..."));
                }
            }
        }
        ui.separator();
        ui.horizontal(|ui| {
            ui.strong("Traffic");
            ui.colored_label(Color32::from_rgb(255, 190, 60), "SIMULATED, not real data");
        });
        let r = ui.add(egui::Slider::new(&mut self.congestion, 0.0..=1.0).text("congestion"));
        if r.drag_stopped() || (r.changed() && !r.dragged()) {
            self.rush = None;
            self.apply_traffic(format!("congestion {:.0}%", self.congestion * 100.0));
        }
        ui.horizontal(|ui| {
            let label = if self.rush.is_some() { "Stop rush hour" } else { "Rush hour (simulated day)" };
            if ui.button(label).clicked() {
                if self.rush.is_some() {
                    self.rush = None;
                } else {
                    self.rush = Some(0.0);
                    self.rush_clock = 1800.0;
                }
            }
            if let Some(t) = self.rush {
                ui.monospace(clock(t));
            }
        });
        ui.horizontal(|ui| {
            ui.add(egui::Slider::new(&mut self.n_incidents, 1..=40).text("incidents"));
        });
        ui.horizontal(|ui| {
            if ui.button("Random incidents").on_hover_text("closes (60%) or slows down (x5) a few road segments").clicked() {
                self.add_incidents();
            }
            if ui.button("Clear incidents").clicked() {
                self.clear_incidents();
            }
            if ui.button("Close a road on the route").clicked() {
                self.close_route_ahead();
            }
        });
        ui.horizontal(|ui| {
            if ui.checkbox(&mut self.show_congestion, "congestion colours").changed() {
                self.base_dirty = true;
            }
            ui.colored_label(lerp3(0.0), "\u{25a0} free");
            ui.colored_label(lerp3(0.5), "\u{25a0}");
            ui.colored_label(lerp3(1.0), "\u{25a0} slow");
            ui.colored_label(Color32::from_rgb(255, 0, 200), "\u{25a0} closed");
            ui.colored_label(Color32::from_rgb(150, 70, 255), "\u{25a0} x5");
        });
        if let Some((n, ms)) = self.last_update {
            ui.label(format!("traffic update {}: {n} directed edges changed (applied in {ms:.1} ms; whole background update {:.0} ms)", self.updates, self.upd_ms));
        }
        ui.separator();

        ui.strong("Query");
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.pick, Pick::Start, "click = start");
            ui.selectable_value(&mut self.pick, Pick::Goal, "click = destination");
            ui.selectable_value(&mut self.pick, Pick::Close, "click = close road");
        });
        if ui.button("Random far-apart pair").clicked() {
            self.random_pair();
        }
        self.side_table(ui);
        ui.separator();
        self.side_driver(ui);
        ui.separator();
        ui.collapsing("About / limitations", |ui| {
            ui.label("Traffic is simulated: a congestion level scales travel times by up to 3 on trunk/primary/secondary roads, 2 on motorways and 1.5 elsewhere, strongest near the centre. Incidents close or slow (x5) a road segment. There is no real-time data.");
            ui.label("Map data \u{a9} OpenStreetMap contributors (ODbL). Travel times from maxspeed or class defaults; turn restrictions and turn costs are ignored.");
        });
    }

    fn side_table(&mut self, ui: &mut egui::Ui) {
        if self.rows.is_empty() {
            ui.label("Pick start and destination on the map.");
            return;
        }
        let truth = self.rows.first().and_then(|r| r.cost);
        ui.strong("What each method does after traffic changes");
        let mut recompute_alt = false;
        let mut rebuild_ch = false;
        let mut customize = false;
        for (i, r) in self.rows.iter().enumerate() {
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.show_row[i.min(5)], "");
                crate::explain(ui.colored_label(Color32::from_rgb(r.colour[0], r.colour[1], r.colour[2]), egui::RichText::new(r.name).strong()), r.name);
                let route = match (r.cost, r.answered) {
                    (Some(c), _) => {
                        let t = fmt_time(c);
                        if Some(c) != truth && r.name != "D* Lite (vehicle)" { format!("{t} (differs!)") } else { t }
                    }
                    (None, true) => "no route".into(),
                    _ => "-".into(),
                };
                ui.monospace(format!(
                    "exp {:>6}  {:>8}  {}",
                    r.expanded.map_or("-".into(), |e| e.to_string()),
                    r.us.map_or("-".into(), fmt_us),
                    route
                ));
            });
            ui.horizontal_wrapped(|ui| {
                ui.add_space(24.0);
                let c = if r.state_ok { Color32::from_rgb(90, 200, 110) } else { Color32::from_rgb(240, 90, 80) };
                ui.colored_label(c, &r.state);
                ui.weak(format!("({})", r.maintenance));
                match r.name {
                    "ALT16" => recompute_alt |= ui.small_button("Recompute").clicked(),
                    "CH" => rebuild_ch |= ui.small_button("Rebuild").clicked(),
                    "Customizable CH" => customize |= ui.small_button("Customize").clicked(),
                    _ => {}
                }
            });
        }
        if recompute_alt {
            self.start_alt(false);
        }
        if rebuild_ch {
            self.start_ch(false);
        }
        if customize {
            self.request(None, false, true);
        }
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.cch_auto, "customize CCH automatically after each update");
        });
        ui.separator();
        ui.strong("Average over random queries (current traffic)");
        ui.horizontal(|ui| {
            ui.add(egui::Slider::new(&mut self.avg_n, 20..=1000).logarithmic(true).text("queries"));
            if self.avg_job.is_none() && ui.button("Run").clicked() {
                self.start_avg();
            }
        });
        if let Some(j) = &self.avg_job {
            let d = j.progress.load(Ordering::Relaxed);
            ui.add(egui::ProgressBar::new(d as f32 / j.total as f32).text(format!("{d} / {}", j.total)));
        }
        if !self.avg_rows.is_empty() {
            egui::Grid::new("avg_rows").striped(true).show(ui, |ui| {
                for h in ["method", "expanded", "query", "wrong", "of"] {
                    ui.strong(h);
                }
                ui.end_row();
                for r in &self.avg_rows {
                    ui.label(r.name);
                    ui.monospace(format!("{:.0}", r.expanded));
                    ui.monospace(fmt_us(r.us as u64));
                    if r.wrong > 0 {
                        ui.colored_label(Color32::from_rgb(240, 90, 80), r.wrong.to_string());
                    } else {
                        ui.monospace("0");
                    }
                    ui.monospace(r.queries.to_string());
                    ui.end_row();
                }
            });
            ui.weak("\"wrong\" = differs from Dijkstra on the current weights: a stale CH answers for the old ones. CCH uses at most 150 of the queries.");
        }
        if let (Some((st, mb)), Some(ch)) = (&self.cch_info, &self.ch) {
            ui.label(format!(
                "CCH: order {:.0} ms + structure {:.0} ms once (metric independent), {} edges ({} shortcuts), {:.0} MB; customization {:.0} ms vs CH rebuild {:.0} ms",
                st.order_ms,
                st.structure_ms,
                st.edges,
                st.shortcuts,
                mb,
                self.cch_last_ms.unwrap_or(0.0),
                ch.data.build.contraction_ms
            ));
        }
        ui.label("An old CH or ALT keeps answering with the weights it was built for; the \"differs from exact\" mark is that stale answer. ALT is exact as long as no cost dropped below its preprocessed value, only slower.");
    }

    fn side_driver(&mut self, ui: &mut egui::Ui) {
        crate::explain(ui.strong("Driver scenario (D* Lite)"), "D* Lite");
        ui.label("A vehicle follows the best route. Close roads ahead of it (button, click, incidents, congestion): D* Lite repairs the plan, A* is rerun from the vehicle's position for comparison.");
        let can = self.start.is_some() && self.goal.is_some();
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.driver_alt, "ALT heuristic (landmarks must be valid)").on_hover_text("D* Lite and the A* rerun use max(ALT, geographic)");
        });
        ui.horizontal(|ui| {
            if ui.add_enabled(can, egui::Button::new("Start driver")).clicked() {
                self.start_driver();
            }
            let playing = self.playing;
            let has = self.snap.is_some();
            if ui.add_enabled(has, egui::Button::new(if playing { "Pause" } else { "Drive" })).clicked() {
                self.playing = !playing;
            }
            if ui.add_enabled(has && self.driver.is_some(), egui::Button::new("Step")).clicked() {
                if let Some(d) = &mut self.driver {
                    d.tick();
                    if let Some(sn) = &mut self.snap {
                        sn.motion(d);
                    }
                }
            }
        });
        ui.add(egui::Slider::new(&mut self.sim_speed, 1.0..=3600.0).logarithmic(true).text("simulated s per s (vehicle, rush hour)"));
        ui.horizontal(|ui| {
            if ui.checkbox(&mut self.show_dstar, "D* Lite expansions (teal)").changed() {
                self.overlay_dirty = true;
            }
            if ui.checkbox(&mut self.show_astar, "A* rerun expansions (orange)").changed() {
                self.overlay_dirty = true;
            }
        });
        let Some(d) = &self.snap else { return };
        ui.label(format!(
            "heuristic: {}   vehicle at vertex {} ({} steps driven){}",
            if d.use_alt { "ALT + geographic" } else { "geographic" },
            d.pos,
            d.trail.len() - 1,
            if d.arrived { "   ARRIVED" } else if d.stuck { "   NO ROUTE (blocked)" } else { "" }
        ));
        egui::Grid::new("edits").striped(true).show(ui, |ui| {
            for h in ["#", "event", "edges", "D* Lite", "A* rerun", "R-R"] {
                crate::explain(ui.strong(h), h);
            }
            ui.end_row();
            for (i, e) in d.edits.iter().enumerate().rev().take(12) {
                ui.monospace(i.to_string());
                ui.label(&e.label);
                ui.monospace(e.changed.to_string());
                ui.monospace(e.dstar.to_string());
                ui.monospace(e.astar.to_string());
                ui.monospace(if i == 0 { "-".into() } else { format!("{}", e.rr) }).on_hover_text(format!("{} vertices changed their distance", e.rr_changed));
                ui.end_row();
            }
        });
        let max = d.cum_dstar.max(d.cum_astar).max(1) as f32;
        ui.label(format!("Repairs only (the initial plan is excluded; D* Lite expands more than A* there). D* Lite equals exact A* from the vehicle after every repair: {}", if d.verified { "yes" } else { "NO (bug)" }));
        ui.add(egui::ProgressBar::new(d.cum_dstar as f32 / max).fill(Color32::from_rgb(40, 200, 200)).text(format!("D* Lite cumulative: {}", d.cum_dstar)));
        ui.add(egui::ProgressBar::new(d.cum_astar as f32 / max).fill(Color32::from_rgb(255, 140, 30)).text(format!("A* from scratch cumulative: {} (D* Lite needs {:.0}% of that)", d.cum_astar, 100.0 * d.cum_dstar as f64 / d.cum_astar.max(1) as f64)));
        ui.label(format!("Ramalingam-Reps keeps distances from the origin to all {} vertices; Dijkstra from scratch would expand about that many.", d.n_vertices));
    }

    pub fn canvas(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let (resp, painter) = ui.allocate_painter(ui.available_size(), egui::Sense::click_and_drag());
        let rect = resp.rect;
        painter.rect_filled(rect, 0.0, Color32::from_gray(24));
        if self.city.is_none() {
            return;
        }
        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll != 0.0 {
                if let Some(p) = resp.hover_pos() {
                    let before = self.to_world(rect, p);
                    self.mpp = (self.mpp * (1.0 - scroll as f64 * 0.002).clamp(0.5, 2.0)).clamp(0.2, 2000.0);
                    let after = self.to_world(rect, p);
                    self.centre = (self.centre.0 + before.0 - after.0, self.centre.1 + before.1 - after.1);
                }
            }
        }
        if resp.dragged() {
            let d = resp.drag_delta();
            self.centre = (self.centre.0 - d.x as f64 * self.mpp, self.centre.1 + d.y as f64 * self.mpp);
        }
        if resp.clicked() {
            if let Some(p) = resp.interact_pointer_pos() {
                let w = self.to_world(rect, p);
                match self.pick {
                    Pick::Close => self.close_at(w),
                    Pick::Start | Pick::Goal => {
                        if let Some(v) = self.nearest_vertex(w.0, w.1) {
                            if self.pick == Pick::Start {
                                self.start = Some(v);
                                self.pick = Pick::Goal;
                            } else {
                                self.goal = Some(v);
                            }
                            self.invalidate();
                            self.rows.clear();
                            self.compare();
                        }
                    }
                }
            }
        }
        let size = rect.size();
        // base raster: rendered on a worker thread; the old texture stays on screen until the new one is ready
        if self.base_job.as_ref().is_some_and(|(h, ..)| h.is_finished()) {
            let (h, c, m, s) = self.base_job.take().unwrap();
            if let Ok(img) = h.join() {
                self.base = Some((ctx.load_texture("traffic_base", img, TextureOptions::NEAREST), c, m, s));
            }
        }
        let stale = self.base_dirty || self.base.as_ref().is_none_or(|(_, c, m, s)| *c != self.centre || *m != self.mpp || *s != size);
        if stale && self.base_job.is_none() && !resp.dragged() {
            if let (Some(city), Some(model)) = (&self.city, &self.model) {
                let prm = BaseParams {
                    rg: city.rg.clone(),
                    tails: city.tails.clone(),
                    order: city.order.clone(),
                    cur: self.cur.clone(),
                    incidents: model.incidents.clone(),
                    show_congestion: self.show_congestion,
                    centre: self.centre,
                    mpp: self.mpp,
                    size,
                };
                self.base_job = Some((std::thread::spawn(move || render_base(&prm)), self.centre, self.mpp, size));
                self.base_dirty = false;
            }
        }
        if self.base_job.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(30));
        }
        let place = |view: &(TextureHandle, (f64, f64), f64, Vec2), me: &Self| -> Rect {
            let old = Rect::from_center_size(rect.center(), view.3);
            let tl = me.to_screen(rect, (view.1 .0 - (old.width() as f64 / 2.0) * view.2, view.1 .1 + (old.height() as f64 / 2.0) * view.2));
            let br = me.to_screen(rect, (view.1 .0 + (old.width() as f64 / 2.0) * view.2, view.1 .1 - (old.height() as f64 / 2.0) * view.2));
            Rect::from_two_pos(tl, br)
        };
        let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
        let painter = painter.with_clip_rect(rect);
        if let Some(v) = &self.base {
            painter.image(v.0.id(), place(v, self), uv, Color32::WHITE);
        }
        if self.snap.is_some() && (self.show_dstar || self.show_astar) {
            let ostale = self.overlay_dirty || self.overlay.as_ref().is_none_or(|(_, c, m, s)| *c != self.centre || *m != self.mpp || *s != size);
            if ostale && !resp.dragged() {
                let img = self.render_overlay(size);
                self.overlay = Some((ctx.load_texture("traffic_overlay", img, TextureOptions::NEAREST), self.centre, self.mpp, size));
                self.overlay_dirty = false;
            }
            if let Some(v) = &self.overlay {
                painter.image(v.0.id(), place(v, self), uv, Color32::WHITE);
            }
        }
        // routes
        for (i, r) in self.rows.iter().enumerate() {
            if !self.show_row[i.min(5)] || r.path.len() < 2 || (r.name == "D* Lite (vehicle)") {
                continue;
            }
            let pts = self.route_polyline(rect, &r.path);
            let w = 6.0 - i as f32 * 0.9;
            painter.add(egui::Shape::line(pts.clone(), egui::Stroke::new(w.max(2.0) + 2.0, Color32::BLACK)));
            painter.add(egui::Shape::line(pts, egui::Stroke::new(w.max(2.0), Color32::from_rgb(r.colour[0].max(80), r.colour[1].max(80), r.colour[2].max(80)))));
        }
        if let Some(d) = &self.snap {
            let plan = &d.plan;
            if plan.len() > 1 {
                let pts = self.route_polyline(rect, plan);
                painter.add(egui::Shape::line(pts.clone(), egui::Stroke::new(7.0, Color32::BLACK)));
                painter.add(egui::Shape::line(pts, egui::Stroke::new(4.5, Color32::from_rgb(70, 230, 120))));
            }
            if d.trail.len() > 1 {
                let pts = self.route_polyline(rect, &d.trail);
                painter.add(egui::Shape::line(pts, egui::Stroke::new(3.0, Color32::WHITE)));
            }
        }
        if let Some(l) = &self.city {
            let at = |v: u32| self.to_screen(rect, l.rg.graph.coord(v).unwrap());
            if let Some(s) = self.start {
                painter.circle_filled(at(s), 8.0, Color32::from_rgb(30, 200, 60));
                painter.circle_stroke(at(s), 8.0, egui::Stroke::new(2.0, Color32::BLACK));
            }
            if let Some(t) = self.goal {
                painter.circle_filled(at(t), 8.0, Color32::from_rgb(230, 40, 40));
                painter.circle_stroke(at(t), 8.0, egui::Stroke::new(2.0, Color32::BLACK));
            }
            if let Some(d) = &self.snap {
                let p = at(d.pos);
                painter.circle_filled(p, 9.0, Color32::WHITE);
                painter.circle_stroke(p, 9.0, egui::Stroke::new(3.0, Color32::from_rgb(20, 90, 220)));
            }
        }
        painter.text(rect.right_bottom() - Vec2::new(8.0, 6.0), egui::Align2::RIGHT_BOTTOM, "\u{a9} OpenStreetMap contributors (ODbL)   |   traffic: SIMULATED", egui::FontId::proportional(12.0), Color32::from_gray(200));
        let hint = match self.pick {
            Pick::Close => "click a road to close it",
            _ => "click = place point",
        };
        painter.text(rect.left_top() + Vec2::new(8.0, 6.0), egui::Align2::LEFT_TOP, format!("{:.1} m/pixel; scroll = zoom, drag = pan, {hint}", self.mpp), egui::FontId::proportional(13.0), Color32::from_gray(210));
    }
}

fn clock(t: f64) -> String {
    let m = (t * 24.0 * 60.0) as u32;
    format!("{:02}:{:02}", m / 60, m % 60)
}

/// Congestion colour: green -> yellow -> red.
fn lerp3(t: f32) -> Color32 {
    let (a, b, c) = ([70.0, 210.0, 90.0], [245.0, 215.0, 50.0], [230.0, 40.0, 40.0]);
    let (from, to, u) = if t < 0.5 { (a, b, t * 2.0) } else { (b, c, (t - 0.5) * 2.0) };
    Color32::from_rgb((from[0] + (to[0] - from[0]) * u) as u8, (from[1] + (to[1] - from[1]) * u) as u8, (from[2] + (to[2] - from[2]) * u) as u8)
}

/// Everything the base-map raster needs, so it can be drawn on a worker thread.
struct BaseParams {
    rg: Arc<RoadGraph>,
    tails: Arc<Vec<u32>>,
    order: Arc<Vec<usize>>,
    cur: Arc<CsrGraph>,
    incidents: HashMap<u32, Incident>,
    show_congestion: bool,
    centre: (f64, f64),
    mpp: f64,
    size: Vec2,
}

fn render_base(p: &BaseParams) -> ColorImage {
    let (w, h) = (p.size.x as usize, p.size.y as usize);
    let mut img = vec![Color32::from_gray(24); w * h];
    let rg = &p.rg;
    let to_px = |q: (f64, f64)| Pos2::new(p.size.x / 2.0 + ((q.0 - p.centre.0) / p.mpp) as f32, p.size.y / 2.0 - ((q.1 - p.centre.1) / p.mpp) as f32);
    let to_world = |q: Pos2| (p.centre.0 + (q.x - p.size.x / 2.0) as f64 * p.mpp, p.centre.1 - (q.y - p.size.y / 2.0) as f64 * p.mpp);
    let (wx0, wy0) = to_world(Pos2::new(0.0, p.size.y));
    let (wx1, wy1) = to_world(Pos2::new(p.size.x, 0.0));
    let margin = 50.0 * p.mpp;
    let ng = rg.num_geoms();
    // congestion ratio per road segment (max over both directions); closed = 99
    let mut ratio = vec![1.0f32; ng];
    for e in 0..rg.graph.num_edges() {
        let g = (rg.edge_geom[e] / 2) as usize;
        let c = p.cur.cost(e);
        let r = if c >= INF { 99.0 } else { c as f32 / rg.graph.base_cost(e) as f32 };
        ratio[g] = ratio[g].max(r);
    }
    let mut seen = vec![false; ng];
    let cmax: u8 = if p.mpp < 20.0 { 8 } else if p.mpp < 40.0 { 6 } else if p.mpp < 70.0 { 5 } else if p.mpp < 120.0 { 4 } else if p.mpp < 250.0 { 3 } else { 2 };
    // closed and slowed roads are drawn last so they stay visible
    let mut late: Vec<usize> = Vec::new();
    for &e in p.order.iter() {
        let g = (rg.edge_geom[e] / 2) as usize;
        if seen[g] || rg.edge_class[e] > cmax {
            continue;
        }
        seen[g] = true;
        if p.incidents.contains_key(&(g as u32)) {
            late.push(e);
            continue;
        }
        draw_edge(p, &mut img, w, h, e, ratio[g], None, (wx0, wy0, wx1, wy1, margin), &to_px);
    }
    for e in late {
        let g = rg.edge_geom[e] / 2;
        draw_edge(p, &mut img, w, h, e, ratio[g as usize], p.incidents.get(&g).copied(), (wx0, wy0, wx1, wy1, margin), &to_px);
    }
    ColorImage { size: [w, h], pixels: img }
}

#[allow(clippy::too_many_arguments)]
fn draw_edge(p: &BaseParams, img: &mut [Color32], w: usize, h: usize, e: usize, ratio: f32, inc: Option<Incident>, win: (f64, f64, f64, f64, f64), to_px: &dyn Fn((f64, f64)) -> Pos2) {
    let rg = &p.rg;
    let (wx0, wy0, wx1, wy1, margin) = win;
    let (tail, head) = (p.tails[e], rg.graph.edge_head(e));
    let (a, b) = (rg.graph.coord(tail).unwrap(), rg.graph.coord(head).unwrap());
    let pts = rg.edge_points(e);
    let outside = |x: f64, y: f64| x < wx0 - margin || x > wx1 + margin || y < wy0 - margin || y > wy1 + margin;
    if outside(a.0, a.1) && outside(b.0, b.1) && pts.iter().all(|q| outside(q.0 as f64, q.1 as f64)) {
        return;
    }
    let (mut col, mut width) = match rg.edge_class[e] {
        0 => (Color32::from_rgb(120, 110, 100), 3),
        1 => (Color32::from_rgb(115, 112, 105), 3),
        2 => (Color32::from_rgb(110, 110, 110), 2),
        3 => (Color32::from_rgb(105, 105, 108), 2),
        4 => (Color32::from_rgb(85, 85, 90), 1),
        _ => (Color32::from_rgb(70, 70, 75), 1),
    };
    if p.mpp > 60.0 {
        width = 1;
    }
    if p.show_congestion && ratio > 1.02 {
        col = lerp3(((ratio - 1.0) / 1.6).clamp(0.0, 1.0));
        width = width.max(2);
    }
    match inc {
        Some(Incident::Closed) => {
            col = Color32::from_rgb(255, 0, 200);
            width = 4;
        }
        Some(Incident::Slowed) => {
            col = Color32::from_rgb(150, 70, 255);
            width = 4;
        }
        None => {}
    }
    let mut prev = to_px(a);
    let mut path: Vec<Pos2> = pts.iter().map(|q| to_px((q.0 as f64, q.1 as f64))).collect();
    path.push(to_px(b));
    for q in path {
        draw_line(img, w, h, prev, q, col, width);
        prev = q;
    }
}
