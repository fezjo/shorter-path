//! "City traffic" mode (demo 3): a city road network with *simulated* traffic. After every traffic
//! update the table shows what each method needs to stay correct (nothing, a landmark recompute, a CH
//! rebuild, a CCH customization) and what a query then costs; the driver scenario lets D* Lite repair
//! the plan of a vehicle en route, next to A* from scratch.
use crate::roads::{draw_line, fmt_time, fmt_us, Job};
use eframe::egui::{self, Color32, ColorImage, Pos2, Rect, TextureHandle, TextureOptions, Vec2};
use spcore::alt::{Alt, LandmarkStrategy};
use spcore::astar::{astar, dijkstra, AStar};
use spcore::cch::Cch;
use spcore::ch::{ch_query, Ch, ChParams};
use spcore::dstar::DStarLite;
use spcore::graph::{Cost, CsrGraph, Graph, INF};
use spcore::rng::Rng;
use spcore::roadnet::{available_graphs, load_graph, RoadGraph};
use spcore::rr::DynSssp;
use spcore::traffic::{costs_decreased, rush_hour, snapshot, Incident, TrafficModel};
use std::sync::atomic::{AtomicUsize, Ordering};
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

struct City {
    rg: Arc<RoadGraph>,
    tails: Vec<u32>,
    /// edge ids, least important class first (so motorways are drawn last)
    order: Vec<usize>,
    bucket: Vec<Vec<u32>>,
    bucket_dim: (usize, usize),
    bucket_size: f64,
    bounds: (f64, f64, f64, f64),
}

struct EditRow {
    label: String,
    changed: usize,
    dstar: u64,
    astar: u64,
    rr: u64,
    rr_changed: usize,
}

struct Driver {
    d: DStarLite<CsrGraph>,
    rr: DynSssp<CsrGraph>,
    use_alt: bool,
    alt: Option<Arc<Alt>>,
    trail: Vec<u32>,
    edits: Vec<EditRow>,
    cum_dstar: u64,
    cum_astar: u64,
    arrived: bool,
    stuck: bool,
    /// D* Lite's distance equals the exact A* distance from the vehicle after the last repair
    verified: bool,
    /// vertices expanded by the last D* Lite repair, and by the last A* from scratch
    dstar_marks: Vec<u32>,
    astar_marks: Vec<u32>,
}

impl Driver {
    fn new(rg: &Arc<RoadGraph>, cur: &CsrGraph, s: u32, t: u32, alt: Option<Arc<Alt>>) -> Driver {
        let geo = rg.geo_pair_owned();
        let use_alt = alt.is_some();
        let a2 = alt.clone();
        let h = move |a: u32, b: u32| match &a2 {
            Some(al) => al.lower_bound(a, b).max(geo(a, b)),
            None => geo(a, b),
        };
        let mut d = DStarLite::new(cur.clone(), s, t, h);
        d.compute_shortest_path();
        let mut drv = Driver {
            rr: DynSssp::new(cur.clone(), s),
            d,
            use_alt,
            alt,
            trail: vec![s],
            edits: Vec::new(),
            cum_dstar: 0,
            cum_astar: 0,
            arrived: s == t,
            stuck: false,
            verified: true,
            dstar_marks: Vec::new(),
            astar_marks: Vec::new(),
        };
        let (dst, ast) = (drv.d.stats.expanded, drv.scratch_astar(rg));
        drv.edits.push(EditRow { label: "initial plan".into(), changed: 0, dstar: dst, astar: ast, rr: drv.rr.stats.expanded, rr_changed: 0 });
        drv.dstar_marks = (0..drv.d.expanded_in.len() as u32).filter(|&v| drv.d.expanded_in[v as usize] == drv.d.batch).collect();
        drv
    }

    /// A* from the vehicle's current vertex with the same heuristic family; returns its expansions.
    fn scratch_astar(&mut self, rg: &RoadGraph) -> u64 {
        let (e, c) = self.scratch_astar_cost(rg);
        self.verified = self.d.start_distance() == c;
        e
    }

    fn scratch_astar_cost(&mut self, rg: &RoadGraph) -> (u64, Cost) {
        let (s, t) = (self.d.start, self.d.goal);
        let h: Box<dyn Fn(u32) -> Cost> = match (&self.alt, self.use_alt) {
            (Some(a), true) => Box::new(a.heuristic(t, rg.geo_heuristic_owned(t))),
            _ => Box::new(rg.geo_heuristic_owned(t)),
        };
        let mut a = AStar::new(self.d.graph(), s, t, h);
        a.run();
        self.astar_marks = (0..a.closed.len() as u32).filter(|&v| a.closed[v as usize]).collect();
        (a.stats.expanded, a.stats.path_cost)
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

    /// Apply the model's current costs to the driver's graphs and repair.
    fn apply(&mut self, rg: &RoadGraph, model: &TrafficModel, congestion: f64, label: String) {
        let ch = model.apply(self.d.graph_mut(), congestion);
        let ch2 = model.apply(self.rr.graph_mut(), congestion);
        if ch.is_empty() {
            return;
        }
        self.d.update_edges(&ch);
        self.d.compute_shortest_path();
        let dstar = self.d.batch_expanded;
        self.dstar_marks = (0..self.d.expanded_in.len() as u32).filter(|&v| self.d.expanded_in[v as usize] == self.d.batch).collect();
        let before = self.rr.stats.expanded;
        self.rr.update_edges(&ch2);
        let rr = self.rr.stats.expanded - before;
        let ast = self.scratch_astar(rg);
        self.stuck = self.d.next_step().is_none() && !self.arrived;
        self.cum_dstar += dstar;
        self.cum_astar += ast;
        self.edits.push(EditRow { label, changed: ch.len(), dstar, astar: ast, rr, rr_changed: self.rr.last_changed });
    }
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
    model: Option<TrafficModel>,
    congestion: f64,
    epoch: u32,
    updates: u32,
    last_update: Option<(usize, f64)>,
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
    alt_snap: Vec<Cost>,
    alt_stale: bool,
    alt_job: Option<Job<(Alt, f64, Vec<Cost>)>>,
    ch: Option<Pre<Arc<Ch>>>,
    ch_epoch: u32,
    ch_job: Option<Job<(Ch, f64, u32)>>,
    cch: Option<Cch>,
    cch_epoch: Option<u32>,
    cch_job: Option<Job<Cch>>,
    cch_auto: bool,
    cch_last_ms: Option<f64>,
    skipped: Option<String>,
    // driver
    driver: Option<Driver>,
    driver_alt: bool,
    playing: bool,
    ticks_per_s: f32,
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
            alt_snap: Vec::new(),
            alt_stale: false,
            alt_job: None,
            ch: None,
            ch_epoch: 0,
            ch_job: None,
            cch: None,
            cch_epoch: None,
            cch_job: None,
            cch_auto: true,
            cch_last_ms: None,
            skipped: None,
            driver: None,
            driver_alt: false,
            playing: false,
            ticks_per_s: 10.0,
            tick_accum: 0.0,
            show_dstar: true,
            show_astar: true,
        };
        if !v.cities.is_empty() {
            v.load_selected();
        }
        v
    }

    /// Scripted setups for screenshots (`VIZ_DEMO=table|driver`).
    pub fn demo(&mut self, kind: &str) {
        self.random_pair();
        self.congestion = 0.8;
        self.n_incidents = 6;
        self.add_incidents();
        if kind == "driver" {
            self.start_driver();
            for _ in 0..8 {
                if let Some(d) = &mut self.driver {
                    d.tick();
                }
            }
            self.close_route_ahead();
            self.close_route_ahead();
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
        self.driver = None;
        self.playing = false;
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
                let tails = rg.graph.tails();
                let mut order: Vec<usize> = (0..rg.graph.num_edges()).collect();
                order.sort_by_key(|&e| std::cmp::Reverse(rg.edge_class[e]));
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
                self.model = Some(TrafficModel::new(&rg, 1));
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
        self.start_alt();
        self.start_ch();
        self.start_cch();
    }

    fn too_large(&self) -> bool {
        self.city.as_ref().is_some_and(|c| c.rg.graph.num_vertices() > MAX_HIERARCHY_VERTICES)
    }

    fn start_alt(&mut self) {
        if self.alt_job.is_some() || self.city.is_none() {
            return;
        }
        let g = self.cur.clone();
        let handle = std::thread::spawn(move || {
            let t = Instant::now();
            let a = Alt::build(&*g, 16, LandmarkStrategy::Farthest, false);
            (a, t.elapsed().as_secs_f64() * 1000.0, snapshot(&g))
        });
        self.alt_job = Some(Job { handle, progress: Arc::new(AtomicUsize::new(0)), total: 1 });
    }

    fn start_ch(&mut self) {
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
        let handle = std::thread::spawn(move || {
            let t = Instant::now();
            let c = Ch::build_with_progress(&*g, ChParams::default(), |d, _| pr.store(d, Ordering::Relaxed));
            (c, t.elapsed().as_secs_f64() * 1000.0, epoch)
        });
        self.ch_job = Some(Job { handle, progress, total });
    }

    fn start_cch(&mut self) {
        if self.cch_job.is_some() || self.cch.is_some() || self.city.is_none() || self.too_large() {
            return;
        }
        let g = self.cur.clone();
        let handle = std::thread::spawn(move || Cch::build_structure(&*g));
        self.cch_job = Some(Job { handle, progress: Arc::new(AtomicUsize::new(0)), total: 1 });
    }

    fn customize_cch(&mut self) {
        if let Some(c) = &mut self.cch {
            let t = Instant::now();
            c.customize(&*self.cur);
            self.cch_last_ms = Some(t.elapsed().as_secs_f64() * 1000.0);
            self.cch_epoch = Some(self.epoch);
        }
    }

    /// Collect finished background work.
    pub fn tick(&mut self, ctx: &egui::Context) {
        let mut changed = false;
        if self.alt_job.as_ref().is_some_and(|j| j.handle.is_finished()) {
            if let Ok((a, ms, snap)) = self.alt_job.take().unwrap().handle.join() {
                let mb = a.memory_bytes() as f64 / 1e6;
                self.alt_stale = costs_decreased(&snap, &self.cur);
                self.alt_snap = snap;
                self.alt = Some(Pre { data: Arc::new(a), ms, mb });
                changed = true;
            }
        }
        if self.ch_job.as_ref().is_some_and(|j| j.handle.is_finished()) {
            if let Ok((c, ms, epoch)) = self.ch_job.take().unwrap().handle.join() {
                let mb = c.memory_bytes() as f64 / 1e6;
                self.ch = Some(Pre { data: Arc::new(c), ms, mb });
                self.ch_epoch = epoch;
                changed = true;
            }
        }
        if self.cch_job.as_ref().is_some_and(|j| j.handle.is_finished()) {
            if let Ok(c) = self.cch_job.take().unwrap().handle.join() {
                self.cch = Some(c);
                self.customize_cch();
                changed = true;
            }
        }
        if changed {
            self.compare();
        }
        // rush hour: one simulated step every half second
        if let Some(t) = self.rush {
            self.rush_clock += ctx.input(|i| i.stable_dt) as f64;
            if self.rush_clock >= 0.5 {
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
            let dt = ctx.input(|i| i.stable_dt);
            self.tick_accum += dt * self.ticks_per_s;
            let mut moved = false;
            while self.tick_accum >= 1.0 {
                self.tick_accum -= 1.0;
                if let Some(d) = &mut self.driver {
                    d.tick();
                    moved = true;
                    if d.arrived || d.stuck {
                        self.playing = false;
                    }
                }
            }
            if moved {
                self.overlay_dirty = true;
            }
            ctx.request_repaint();
        }
        if self.alt_job.is_some() || self.ch_job.is_some() || self.cch_job.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
    }

    // ---- traffic ----
    /// Bring every graph in line with the model + congestion level; repair the driver; re-run queries.
    fn apply_traffic(&mut self, label: String) {
        let Some(model) = &self.model else { return };
        let t = Instant::now();
        let changes = model.apply(Arc::make_mut(&mut self.cur), self.congestion);
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        if changes.is_empty() {
            return;
        }
        self.epoch += 1;
        self.updates += 1;
        self.last_update = Some((changes.len(), ms));
        self.base_dirty = true;
        self.overlay_dirty = true;
        if !self.alt_snap.is_empty() {
            self.alt_stale = costs_decreased(&self.alt_snap, &self.cur);
        }
        if self.cch_auto {
            self.customize_cch();
        }
        if let (Some(d), Some(city), Some(model)) = (&mut self.driver, &self.city, &self.model) {
            d.apply(&city.rg, model, self.congestion, label);
        }
        self.compare();
    }

    fn add_incidents(&mut self) {
        if let Some(m) = &mut self.model {
            let mut rng = Rng::new(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64));
            m.random_incidents(&mut rng, self.n_incidents, 0.6);
        }
        self.apply_traffic("random incidents".into());
    }

    fn clear_incidents(&mut self) {
        if let Some(m) = &mut self.model {
            m.clear_incidents();
        }
        self.apply_traffic("incidents cleared".into());
    }

    /// Close a road segment on the route ahead of the vehicle (or on the Dijkstra route).
    fn close_route_ahead(&mut self) {
        let path: Vec<u32> = match &self.driver {
            Some(d) => d.d.plan(1_000_000),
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
            model.close_edge(e);
            self.apply_traffic("road closed on the route".into());
        }
    }

    fn close_at(&mut self, w: (f64, f64)) {
        if let Some(e) = self.nearest_edge(w.0, w.1) {
            if let Some(m) = &mut self.model {
                m.close_edge(e);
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
        self.driver = None;
        self.playing = false;
        self.compare();
    }

    fn compare(&mut self) {
        self.rows.clear();
        self.overlay_dirty = true;
        let (Some(city), Some(s), Some(t)) = (&self.city, self.start, self.goal) else { return };
        let rg = city.rg.clone();
        let g = &*self.cur;
        let truth = dijkstra(g, s, t);
        let want = truth.cost;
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
        self.rows.push(mk("Dijkstra", 0, "none".into(), "exact".into(), true, Some(&truth)));
        let a = astar(g, s, t, rg.geo_heuristic(t));
        self.rows.push(mk("A* (geographic)", 1, "none".into(), "exact".into(), true, Some(&a)));
        // ALT
        match &self.alt {
            Some(p) => {
                let r = astar(g, s, t, p.data.heuristic(t, |_| 0));
                let (st, ok) = if self.alt_stale { ("STALE: a cost dropped".to_string(), false) } else { ("valid (costs only rose)".to_string(), true) };
                self.rows.push(mk("ALT16", 2, format!("recompute {:.0} ms, {:.0} MB", p.ms, p.mb), st, ok, Some(&r)));
            }
            None => self.rows.push(mk("ALT16", 2, "building...".into(), "not built".into(), false, None)),
        }
        // CH
        match &self.ch {
            Some(p) => {
                let r = ch_query(&p.data, s, t, true);
                let stale = self.ch_epoch != self.epoch;
                let st = if stale { format!("STALE: old weights (update {}, now {})", self.ch_epoch, self.epoch) } else { "current".to_string() };
                self.rows.push(mk("CH", 3, format!("rebuild {:.0} ms, {:.0} MB", p.ms, p.mb), st, !stale, Some(&r)));
            }
            None => {
                let m = if self.skipped.is_some() { "skipped: too large".to_string() } else { "building...".to_string() };
                self.rows.push(mk("CH", 3, m, "not built".into(), false, None));
            }
        }
        // CCH
        match (&self.cch, self.cch_epoch) {
            (Some(c), Some(e)) if e == self.epoch => {
                let r = c.query(s, t);
                self.rows.push(mk("Customizable CH", 4, format!("customize {:.0} ms", self.cch_last_ms.unwrap_or(0.0)), "customized, current".into(), true, Some(&r)));
            }
            (Some(_), _) => self.rows.push(mk("Customizable CH", 4, format!("customize {:.0} ms", self.cch_last_ms.unwrap_or(0.0)), "needs customization".into(), false, None)),
            _ => {
                let m = if self.skipped.is_some() { "skipped: too large".to_string() } else { "building...".to_string() };
                self.rows.push(mk("Customizable CH", 4, m, "not built".into(), false, None));
            }
        }
        // D* Lite: the plan of the driver, if there is one
        if let Some(d) = &self.driver {
            let dist = d.d.start_distance();
            let mut row = mk("D* Lite (vehicle)", 5, "repair, see below".into(), if d.verified { "repaired, equals exact A* from the vehicle".into() } else { "MISMATCH".into() }, d.verified, None);
            row.expanded = Some(d.d.batch_expanded);
            row.cost = (dist < INF).then_some(dist);
            row.answered = true;
            row.path = d.d.plan(1_000_000);
            self.rows.push(row);
        }
        let _ = want;
    }

    fn start_driver(&mut self) {
        let (Some(city), Some(s), Some(t)) = (&self.city, self.start, self.goal) else { return };
        let alt = if self.driver_alt && !self.alt_stale { self.alt.as_ref().map(|a| a.data.clone()) } else { None };
        let mut drv = Driver::new(&city.rg, &self.cur, s, t, alt);
        drv.edits[0].label = "initial plan (current traffic)".into();
        self.driver = Some(drv);
        self.playing = false;
        self.compare();
    }

    // ---- rendering ----
    fn render_base(&self, size: Vec2) -> ColorImage {
        let (w, h) = (size.x as usize, size.y as usize);
        let mut img = vec![Color32::from_gray(24); w * h];
        let Some(l) = &self.city else { return ColorImage { size: [w, h], pixels: img } };
        let rg = &l.rg;
        let rect = Rect::from_min_size(Pos2::ZERO, size);
        let to_px = |p: (f64, f64)| self.to_screen(rect, p);
        let (wx0, wy0) = self.to_world(rect, rect.left_bottom());
        let (wx1, wy1) = self.to_world(rect, rect.right_top());
        let margin = 50.0 * self.mpp;
        let ng = rg.num_geoms();
        // congestion ratio per road segment (max over both directions); closed = 99
        let mut ratio = vec![1.0f32; ng];
        for e in 0..rg.graph.num_edges() {
            let g = (rg.edge_geom[e] / 2) as usize;
            let c = self.cur.cost(e);
            let r = if c >= INF { 99.0 } else { c as f32 / rg.graph.base_cost(e) as f32 };
            ratio[g] = ratio[g].max(r);
        }
        let incidents = self.model.as_ref().map(|m| &m.incidents);
        let mut seen = vec![false; ng];
        let cmax: u8 = if self.mpp < 20.0 { 8 } else if self.mpp < 40.0 { 6 } else if self.mpp < 70.0 { 5 } else if self.mpp < 120.0 { 4 } else if self.mpp < 250.0 { 3 } else { 2 };
        // closed and slowed roads are drawn last so they stay visible
        let mut late: Vec<usize> = Vec::new();
        for &e in &l.order {
            let g = (rg.edge_geom[e] / 2) as usize;
            if seen[g] || rg.edge_class[e] > cmax {
                continue;
            }
            seen[g] = true;
            if incidents.is_some_and(|m| m.contains_key(&(g as u32))) {
                late.push(e);
                continue;
            }
            self.draw_edge(&mut img, w, h, e, ratio[g], None, (wx0, wy0, wx1, wy1, margin), &to_px);
        }
        for e in late {
            let g = rg.edge_geom[e] / 2;
            let inc = incidents.and_then(|m| m.get(&g)).copied();
            self.draw_edge(&mut img, w, h, e, ratio[g as usize], inc, (wx0, wy0, wx1, wy1, margin), &to_px);
        }
        ColorImage { size: [w, h], pixels: img }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_edge(&self, img: &mut [Color32], w: usize, h: usize, e: usize, ratio: f32, inc: Option<Incident>, win: (f64, f64, f64, f64, f64), to_px: &dyn Fn((f64, f64)) -> Pos2) {
        let l = self.city.as_ref().unwrap();
        let rg = &l.rg;
        let (wx0, wy0, wx1, wy1, margin) = win;
        let (tail, head) = (l.tails[e], rg.graph.edge_head(e));
        let (a, b) = (rg.graph.coord(tail).unwrap(), rg.graph.coord(head).unwrap());
        let pts = rg.edge_points(e);
        let outside = |x: f64, y: f64| x < wx0 - margin || x > wx1 + margin || y < wy0 - margin || y > wy1 + margin;
        if outside(a.0, a.1) && outside(b.0, b.1) && pts.iter().all(|p| outside(p.0 as f64, p.1 as f64)) {
            return;
        }
        let class = rg.edge_class[e];
        let (mut col, mut width) = match class {
            0 => (Color32::from_rgb(120, 110, 100), 3),
            1 => (Color32::from_rgb(115, 112, 105), 3),
            2 => (Color32::from_rgb(110, 110, 110), 2),
            3 => (Color32::from_rgb(105, 105, 108), 2),
            4 => (Color32::from_rgb(85, 85, 90), 1),
            _ => (Color32::from_rgb(70, 70, 75), 1),
        };
        if self.mpp > 60.0 {
            width = 1;
        }
        if self.show_congestion && ratio > 1.02 {
            let t = ((ratio - 1.0) / 1.6).clamp(0.0, 1.0);
            col = lerp3(t);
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
        let mut path: Vec<Pos2> = pts.iter().map(|p| to_px((p.0 as f64, p.1 as f64))).collect();
        path.push(to_px(b));
        for p in path {
            draw_line(img, w, h, prev, p, col, width);
            prev = p;
        }
    }

    fn render_overlay(&self, size: Vec2) -> ColorImage {
        let (w, h) = (size.x as usize, size.y as usize);
        let mut img = vec![Color32::TRANSPARENT; w * h];
        let (Some(l), Some(d)) = (&self.city, &self.driver) else { return ColorImage { size: [w, h], pixels: img } };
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
            for &v in &d.astar_marks {
                plot(v, Color32::from_rgba_unmultiplied(255, 140, 30, 150));
            }
        }
        if self.show_dstar {
            for &v in &d.dstar_marks {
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
                    self.base = None;
                }
            }
        });
        ui.label(&self.load_msg);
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
                    self.rush_clock = 1.0;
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
            ui.label(format!("traffic update {}: {n} directed edges changed (applied in {ms:.1} ms)", self.updates));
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
                ui.colored_label(Color32::from_rgb(r.colour[0], r.colour[1], r.colour[2]), egui::RichText::new(r.name).strong());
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
            self.start_alt();
        }
        if rebuild_ch {
            self.start_ch();
        }
        if customize {
            self.customize_cch();
            self.compare();
        }
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.cch_auto, "customize CCH automatically after each update");
        });
        if let (Some(c), Some(ch)) = (&self.cch, &self.ch) {
            let st = &c.stats;
            ui.label(format!(
                "CCH: order {:.0} ms + structure {:.0} ms once (metric independent), {} edges ({} shortcuts), {:.0} MB; customization {:.0} ms vs CH rebuild {:.0} ms",
                st.order_ms,
                st.structure_ms,
                st.edges,
                st.shortcuts,
                c.memory_bytes() as f64 / 1e6,
                self.cch_last_ms.unwrap_or(0.0),
                ch.ms
            ));
        }
        ui.label("An old CH or ALT keeps answering with the weights it was built for; the \"differs from exact\" mark is that stale answer. ALT is exact as long as no cost dropped below its preprocessed value, only slower.");
    }

    fn side_driver(&mut self, ui: &mut egui::Ui) {
        ui.strong("Driver scenario (D* Lite)");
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
            if ui.add_enabled(self.driver.is_some(), egui::Button::new(if playing { "Pause" } else { "Drive" })).clicked() {
                self.playing = !playing;
            }
            if ui.add_enabled(self.driver.is_some(), egui::Button::new("Step")).clicked() {
                if let Some(d) = &mut self.driver {
                    d.tick();
                }
                self.overlay_dirty = true;
            }
        });
        ui.add(egui::Slider::new(&mut self.ticks_per_s, 1.0..=60.0).logarithmic(true).text("vertices/s"));
        ui.horizontal(|ui| {
            if ui.checkbox(&mut self.show_dstar, "D* Lite expansions (teal)").changed() {
                self.overlay_dirty = true;
            }
            if ui.checkbox(&mut self.show_astar, "A* rerun expansions (orange)").changed() {
                self.overlay_dirty = true;
            }
        });
        let Some(d) = &self.driver else { return };
        ui.label(format!(
            "heuristic: {}   vehicle at vertex {} ({} steps driven){}",
            if d.use_alt { "ALT + geographic" } else { "geographic" },
            d.d.start,
            d.trail.len() - 1,
            if d.arrived { "   ARRIVED" } else if d.stuck { "   NO ROUTE (blocked)" } else { "" }
        ));
        egui::Grid::new("edits").striped(true).show(ui, |ui| {
            for h in ["#", "event", "edges", "D* Lite", "A* rerun", "R-R"] {
                ui.strong(h);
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
        ui.label(format!("Ramalingam-Reps keeps distances from the origin to all {} vertices; Dijkstra from scratch would expand about that many.", d.rr.g.len()));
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
                            self.driver = None;
                            self.playing = false;
                            self.compare();
                        }
                    }
                }
            }
        }
        let size = rect.size();
        let stale = self.base_dirty || self.base.as_ref().is_none_or(|(_, c, m, s)| *c != self.centre || *m != self.mpp || *s != size);
        if stale && !resp.dragged() {
            let img = self.render_base(size);
            self.base = Some((ctx.load_texture("traffic_base", img, TextureOptions::NEAREST), self.centre, self.mpp, size));
            self.base_dirty = false;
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
        if self.driver.is_some() && (self.show_dstar || self.show_astar) {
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
        if let Some(d) = &self.driver {
            let plan = d.d.plan(1_000_000);
            if plan.len() > 1 {
                let pts = self.route_polyline(rect, &plan);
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
            if let Some(d) = &self.driver {
                let p = at(d.d.start);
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
