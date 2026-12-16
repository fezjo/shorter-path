//! Road-network mode: pan/zoom map of an imported city or country, pick start and destination,
//! run every algorithm on the same query, compare counters, and overlay their search spaces.
use eframe::egui::{self, Color32, ColorImage, Pos2, Rect, TextureHandle, TextureOptions, Vec2};
use spcore::alt::{Alt, LandmarkStrategy};
use spcore::astar::{sssp, AStar};
use spcore::bidir::BiDijkstra;
use spcore::ch::{ch_query, Ch, ChParams, ChSearch};
use spcore::persist::{load_alt, load_ch, save_alt, save_ch};
use spcore::phast::{table_buckets, Phast, PhastStats, RphastScratch};
use spcore::hublabel::{order_by_ch, HubLabels};
use spcore::graph::{Cost, CsrOutOrIn, Graph, INF};
use spcore::rng::Rng;
use spcore::roadnet::{available_graphs, load_graph, RoadGraph, CLASS_NAMES};
use spcore::search::{Mark, MarkKind, Search};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// `Graph` view of an `Arc<RoadGraph>` so searches can own it.
#[derive(Clone)]
struct RgGraph(Arc<RoadGraph>);

impl Graph for RgGraph {
    type Iter<'a> = CsrOutOrIn<'a>;
    fn num_vertices(&self) -> usize {
        self.0.graph.num_vertices()
    }
    fn out_edges(&self, u: u32) -> CsrOutOrIn<'_> {
        self.0.graph.out_edges(u)
    }
    fn in_edges(&self, u: u32) -> CsrOutOrIn<'_> {
        self.0.graph.in_edges(u)
    }
    fn coord(&self, u: u32) -> Option<(f64, f64)> {
        self.0.graph.coord(u)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RAlgo {
    Dijkstra,
    Bidir,
    AStar,
    Alt,
    Ch,
}

const ALGOS: [(RAlgo, &str, [u8; 3]); 5] = [
    (RAlgo::Dijkstra, "Dijkstra", [60, 120, 255]),
    (RAlgo::Bidir, "Bidirectional", [60, 200, 90]),
    (RAlgo::AStar, "A* (geographic)", [255, 140, 30]),
    (RAlgo::Alt, "ALT16", [220, 70, 200]),
    (RAlgo::Ch, "CH", [240, 60, 60]),
];

/// One algorithm on the current query. `search` is stepped for the live animation; `final_us` is
/// the query time measured by a separate silent run (animation frame delays must not count).
struct Run {
    algo: usize,
    search: Box<dyn Search>,
    marks: Vec<Mark>,
    final_us: u64,
}

pub(crate) struct Job<T> {
    pub(crate) handle: std::thread::JoinHandle<T>,
    pub(crate) progress: Arc<AtomicUsize>,
    pub(crate) total: usize,
}

struct Pre<T> {
    data: Arc<T>,
    ms: f64,
    mb: f64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pick {
    Start,
    Goal,
    Iso,
    Table,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RTab {
    Routes,
    Iso,
    Table,
    Hub,
    Scaling,
}

struct Iso {
    source: u32,
    d: Vec<Cost>,
    st: PhastStats,
    dijkstra_us: u64,
    reached: usize,
    agree: bool,
    /// width of one colour band in tenths of a second (rescaled to the farthest reached vertex)
    band: Cost,
}

struct TableResult {
    n: usize,
    matrix: Vec<Cost>,
    times: Vec<(String, u64)>,
    agree: bool,
    set_size: usize,
}

#[derive(Default, Clone)]
struct Avg {
    queries: usize,
    expanded: [u64; 5],
    relaxed: [u64; 5],
    us: [u64; 5],
}

struct Loaded {
    rg: Arc<RoadGraph>,
    tails: Vec<u32>,
    /// uniform grid of vertices for nearest-vertex lookups
    bucket: Vec<Vec<u32>>,
    bucket_dim: (usize, usize),
    bucket_size: f64,
    bounds: (f64, f64, f64, f64),
}

pub struct RoadView {
    cities: Vec<String>,
    selected: usize,
    loaded: Option<Loaded>,
    load_msg: String,
    centre: (f64, f64),
    mpp: f64,
    base: Option<(TextureHandle, (f64, f64), f64, Vec2)>, // texture, centre, mpp, size when rendered
    overlay: Option<(TextureHandle, (f64, f64), f64, Vec2)>,
    overlay_dirty: bool,
    start: Option<u32>,
    goal: Option<u32>,
    pick: Pick,
    use_algo: [bool; 5],
    show: [bool; 5],
    runs: Vec<Run>,
    alt: Option<Pre<Alt>>,
    alt_job: Option<Job<(Alt, f64)>>,
    ch: Option<Pre<Ch>>,
    ch_job: Option<Job<(Ch, f64)>>,
    hl: Option<Pre<HubLabels>>,
    hl_job: Option<Job<(HubLabels, f64)>>,
    hl_pending: bool,
    hl_msg: String,
    hl_show: bool,
    load_job: Option<(String, std::thread::JoinHandle<Result<Loaded, String>>)>,
    pending_run: bool,
    pending_animate: bool,
    playing: bool,
    speed: f32,
    avg_job: Option<Job<Avg>>,
    avg: Option<Avg>,
    avg_n: usize,
    show_overlay: bool,
    show_routes: bool,
    rtab: RTab,
    phast: Option<Pre<Phast>>,
    pending_iso: Option<u32>,
    iso: Option<Iso>,
    iso_tex: Option<(TextureHandle, (f64, f64), f64, Vec2)>,
    iso_dirty: bool,
    show_iso: bool,
    table_points: Vec<u32>,
    table_n: usize,
    table_job: Option<Job<TableResult>>,
    table: Option<TableResult>,
    pending_table: bool,
    scaling: crate::scaling::ScalingPanel,
    /// "Clean reset" pressed: the next ALT / CH build ignores the disk cache (it still saves)
    fresh_alt: bool,
    fresh_ch: bool,
}

/// " (cache N ms)" when a structure came from the disk cache much faster than it was built.
pub(crate) fn cache_tag(build_ms: f64, ready_ms: f64) -> String {
    if ready_ms * 3.0 < build_ms { format!(" (cache {ready_ms:.0} ms)") } else { String::new() }
}

pub(crate) fn fmt_time(tenths: Cost) -> String {
    let s = tenths / 10;
    format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
}

pub(crate) fn fmt_us(us: u64) -> String {
    if us >= 10_000 {
        format!("{:.1} ms", us as f64 / 1000.0)
    } else {
        format!("{us} us")
    }
}

impl RoadView {
    pub fn new() -> Self {
        let cities = available_graphs();
        let selected = cities.iter().position(|c| c == "Bratislava").unwrap_or(0);
        let mut v = RoadView {
            cities,
            selected,
            loaded: None,
            load_msg: String::new(),
            centre: (0.0, 0.0),
            mpp: 10.0,
            base: None,
            overlay: None,
            overlay_dirty: true,
            start: None,
            goal: None,
            pick: Pick::Start,
            use_algo: [true; 5],
            show: [true; 5],
            runs: Vec::new(),
            alt: None,
            alt_job: None,
            ch: None,
            ch_job: None,
            hl: None,
            hl_job: None,
            hl_pending: false,
            hl_msg: String::new(),
            hl_show: true,
            load_job: None,
            pending_run: false,
            pending_animate: true,
            playing: false,
            speed: 2.5,
            avg_job: None,
            avg: None,
            avg_n: 1000,
            show_overlay: true,
            show_routes: true,
            rtab: RTab::Routes,
            phast: None,
            pending_iso: None,
            iso: None,
            iso_tex: None,
            iso_dirty: true,
            show_iso: true,
            table_points: Vec::new(),
            table_n: 20,
            table_job: None,
            table: None,
            pending_table: false,
            scaling: crate::scaling::ScalingPanel::new(),
            fresh_alt: false,
            fresh_ch: false,
        };
        if !v.cities.is_empty() {
            v.load_selected();
        }
        v
    }

    /// Scripted setups for screenshots (`VIZ_DEMO=routes|flood|iso|table`).
    pub fn demo(&mut self, kind: &str) {
        self.random_pair();
        match kind {
            "scaling" => {
                self.rtab = RTab::Scaling;
                self.scaling.start_demo(150);
            }
            "iso" => {
                self.rtab = RTab::Iso;
                self.pending_iso = self.start;
                self.start_ch();
            }
            "table" => {
                self.rtab = RTab::Table;
                if let Some(l) = &self.loaded {
                    let n = l.rg.graph.num_vertices();
                    let mut rng = Rng::new(5);
                    self.table_points = (0..12).map(|_| rng.below(n) as u32).collect();
                }
                self.pending_table = true;
                self.start_ch();
            }
            "hub" => {
                self.rtab = RTab::Hub;
                self.hl_pending = true;
                self.start_ch();
            }
            "flood" => self.run_all(true),
            _ => self.run_all(false),
        }
    }

    /// Load the selected city synchronously (start-up and demos).
    fn load_selected(&mut self) {
        let Some(name) = self.cities.get(self.selected).cloned() else { return };
        self.reset_for_load();
        let res = build_loaded(&name);
        self.apply_loaded(&name, res);
    }

    /// Load the selected city on a worker thread; `tick` applies the result.
    fn load_selected_async(&mut self) {
        let Some(name) = self.cities.get(self.selected).cloned() else { return };
        self.reset_for_load();
        self.loaded = None;
        self.load_msg = format!("loading {name}...");
        let n2 = name.clone();
        self.load_job = Some((name, std::thread::spawn(move || build_loaded(&n2))));
    }

    fn reset_for_load(&mut self) {
        self.load_job = None;
        self.runs.clear();
        self.alt = None;
        self.ch = None;
        self.alt_job = None;
        self.ch_job = None;
        self.hl = None;
        self.hl_job = None;
        self.hl_pending = false;
        self.hl_msg.clear();
        self.avg = None;
        self.avg_job = None;
        self.phast = None;
        self.iso = None;
        self.iso_tex = None;
        self.table = None;
        self.table_job = None;
        self.table_points.clear();
        self.pending_iso = None;
        self.pending_table = false;
        self.start = None;
        self.goal = None;
        self.base = None;
        self.overlay = None;
    }

    fn apply_loaded(&mut self, name: &str, res: Result<Loaded, String>) {
        match res {
            Ok(l) => {
                let b = l.bounds;
                self.centre = ((b.0 + b.2) / 2.0, (b.1 + b.3) / 2.0);
                self.mpp = ((b.2 - b.0) / 900.0).max((b.3 - b.1) / 700.0).max(0.5);
                self.load_msg = format!("{}: {} vertices, {} edges", name, l.rg.graph.num_vertices(), l.rg.graph.num_edges());
                self.loaded = Some(l);
            }
            Err(e) => {
                self.load_msg = format!("cannot load {name}: {e}");
                self.loaded = None;
            }
        }
        self.base = None;
        self.overlay = None;
    }

    fn nearest_vertex(&self, x: f64, y: f64) -> Option<u32> {
        let l = self.loaded.as_ref()?;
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

    fn to_screen(&self, rect: Rect, p: (f64, f64)) -> Pos2 {
        Pos2::new(rect.center().x + ((p.0 - self.centre.0) / self.mpp) as f32, rect.center().y - ((p.1 - self.centre.1) / self.mpp) as f32)
    }
    fn to_world(&self, rect: Rect, p: Pos2) -> (f64, f64) {
        (self.centre.0 + (p.x - rect.center().x) as f64 * self.mpp, self.centre.1 - (p.y - rect.center().y) as f64 * self.mpp)
    }

    // ---- preprocessing ----
    fn start_alt(&mut self) {
        let Some(l) = &self.loaded else { return };
        if self.alt.is_some() || self.alt_job.is_some() {
            return;
        }
        let rg = l.rg.clone();
        let fresh = std::mem::take(&mut self.fresh_alt);
        let handle = std::thread::spawn(move || {
            let t = Instant::now();
            let cached = if fresh { None } else { load_alt(&rg.name, &rg.graph, 16) };
            let a = cached.unwrap_or_else(|| {
                let a = Alt::build(&rg.graph, 16, LandmarkStrategy::Farthest, false);
                let _ = save_alt(&rg.name, &rg.graph, &a);
                a
            });
            (a, t.elapsed().as_secs_f64() * 1000.0)
        });
        self.alt_job = Some(Job { handle, progress: Arc::new(AtomicUsize::new(0)), total: 1 });
    }

    fn start_hl(&mut self, ch: Arc<Ch>) {
        let Some(l) = &self.loaded else { return };
        let rg = l.rg.clone();
        let progress = Arc::new(AtomicUsize::new(0));
        let pr = progress.clone();
        let total = rg.graph.num_vertices();
        let handle = std::thread::spawn(move || {
            let t = Instant::now();
            let order = order_by_ch(&ch);
            let h = HubLabels::build_with_progress(&rg.graph, &order, |k| pr.store(k, Ordering::Relaxed));
            (h, t.elapsed().as_secs_f64() * 1000.0)
        });
        self.hl_job = Some(Job { handle, progress, total });
    }

    fn side_hub(&mut self, ui: &mut egui::Ui) {
        crate::explain(ui.strong("Hub labels (pruned landmark labeling)"), "Hub labels");
        ui.label("Each vertex stores a sorted list of (hub, distance); a query is a merge of two lists. Built in CH order, so a CH is built first if missing.");
        let n = self.loaded.as_ref().map_or(0, |l| l.rg.graph.num_vertices());
        if n == 0 {
            return;
        }
        if n > HL_ROAD_MAX_VERTICES {
            ui.colored_label(Color32::from_rgb(200, 120, 40), format!("skipped: too large ({n} vertices, limit {HL_ROAD_MAX_VERTICES}); pick a city"));
            return;
        }
        if let Some(j) = &self.hl_job {
            let d = j.progress.load(Ordering::Relaxed);
            ui.add(egui::ProgressBar::new(d as f32 / j.total.max(1) as f32).text(format!("building labels: {d} / {}", j.total)));
        } else if self.hl_pending {
            ui.label("building CH first...");
            self.start_ch();
        } else if self.hl.is_none() && ui.button("Build hub labels").clicked() {
            self.hl_pending = true;
            self.start_ch();
        }
        let Some(hl) = self.hl.as_ref().map(|p| (p.data.clone(), p.ms, p.mb)) else { return };
        let (h, ms, mb) = hl;
        ui.label(format!(
            "built in {ms:.0} ms (incl. CH order), {mb:.1} MB, average label {:.1} entries, largest {}; {} of {} pruned-search visits pruned",
            h.avg_label_size(),
            h.max_label_size(),
            h.stats.pruned,
            h.stats.visited
        ));
        // label size distribution: buckets of the combined out+in label size
        let sizes: Vec<usize> = (0..h.n).map(|v| h.out[v].len() + h.inn[v].len()).collect();
        let max = sizes.iter().copied().max().unwrap_or(1).max(1);
        let bins = 12usize;
        let mut hist = vec![0usize; bins];
        for &z in &sizes {
            hist[(z * bins / (max + 1)).min(bins - 1)] += 1;
        }
        let top = hist.iter().copied().max().unwrap_or(1).max(1);
        ui.label("label size distribution (out + in entries per vertex):");
        for (i, &c) in hist.iter().enumerate() {
            let (lo, hi) = (i * (max + 1) / bins, (i + 1) * (max + 1) / bins - 1);
            ui.horizontal(|ui| {
                ui.monospace(format!("{lo:>4}-{hi:<4}"));
                let (r, _) = ui.allocate_exact_size(Vec2::new(160.0 * c as f32 / top as f32 + 1.0, 10.0), egui::Sense::hover());
                ui.painter().rect_filled(r, 0.0, Color32::from_rgb(90, 140, 200));
                ui.label(format!("{c}"));
            });
        }
        ui.separator();
        ui.checkbox(&mut self.hl_show, "draw the hubs of the query on the map");
        if self.hl_show {
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(Color32::from_rgb(70, 140, 255), "blue: hubs of the start's out-label");
                ui.colored_label(Color32::from_rgb(255, 150, 40), "orange: hubs of the destination's in-label");
                ui.colored_label(Color32::from_rgb(120, 230, 120), "green: common hubs (the merge)");
                ui.colored_label(Color32::YELLOW, "yellow ring: best hub; gold line: route through it");
            });
        }
        ui.strong("Query for the current start / destination");
        if let (Some(a), Some(b)) = (self.start, self.goal) {
            let t = Instant::now();
            let (d, hub, scanned) = h.query(a, b);
            let us = t.elapsed().as_secs_f64() * 1e6;
            let exact = self.loaded.as_ref().map(|l| sssp(&l.rg.graph, a, false)[b as usize]);
            ui.label(format!(
                "route time {}, merged {} entries ({} + {} in the two labels) in {us:.1} us{}",
                if d >= INF { "unreachable".to_string() } else { fmt_time(d) },
                scanned,
                h.out[a as usize].len(),
                h.inn[b as usize].len(),
                match hub {
                    Some(r) => format!(", best hub = vertex {}", h.order[r as usize]),
                    None => String::new(),
                }
            ));
            if let Some(e) = exact {
                if e == d {
                    ui.label("equals Dijkstra");
                } else {
                    ui.colored_label(Color32::RED, format!("DIFFERS from Dijkstra ({})", fmt_time(e)));
                }
            }
        } else {
            ui.label("Place start and destination on the Routes tab (or pick a town).");
        }
        ui.horizontal(|ui| {
            ui.add(egui::Slider::new(&mut self.avg_n, 100..=5000).logarithmic(true).text("random queries"));
            if ui.button("Average").clicked() {
                let mut rng = Rng::new(7);
                let (mut tot_scan, mut tot_us) = (0u64, 0.0);
                let q = self.avg_n;
                for _ in 0..q {
                    let (a, b) = (rng.below(h.n) as u32, rng.below(h.n) as u32);
                    let t = Instant::now();
                    let (_, _, sc) = h.query(a, b);
                    tot_us += t.elapsed().as_secs_f64() * 1e6;
                    tot_scan += sc;
                }
                self.hl_msg = format!("{q} random queries: {:.1} entries merged and {:.2} us on average", tot_scan as f64 / q as f64, tot_us / q as f64);
            }
        });
        if !self.hl_msg.is_empty() {
            ui.label(&self.hl_msg);
        }
    }

    fn start_ch(&mut self) {
        let Some(l) = &self.loaded else { return };
        if self.ch.is_some() || self.ch_job.is_some() {
            return;
        }
        let rg = l.rg.clone();
        let progress = Arc::new(AtomicUsize::new(0));
        let pr = progress.clone();
        let total = rg.graph.num_vertices();
        let fresh = std::mem::take(&mut self.fresh_ch);
        let handle = std::thread::spawn(move || {
            let t = Instant::now();
            let cached = if fresh { None } else { load_ch(&rg.name, &rg.graph, &ChParams::default()) };
            let c = cached.unwrap_or_else(|| {
                let c = Ch::build_with_progress(&rg.graph, ChParams::default(), |d, _| pr.store(d, Ordering::Relaxed));
                let _ = save_ch(&rg.name, &rg.graph, &c);
                c
            });
            (c, t.elapsed().as_secs_f64() * 1000.0)
        });
        self.ch_job = Some(Job { handle, progress, total });
    }

    /// Collect finished background work; returns true if the UI should repaint soon.
    pub fn tick(&mut self, ctx: &egui::Context) {
        self.scaling.tick(ctx);
        if self.load_job.as_ref().is_some_and(|(_, h)| h.is_finished()) {
            let (name, h) = self.load_job.take().unwrap();
            let res = h.join().unwrap_or_else(|_| Err("loader thread panicked".into()));
            self.apply_loaded(&name, res);
        }
        if self.alt_job.as_ref().is_some_and(|j| j.handle.is_finished()) {
            let j = self.alt_job.take().unwrap();
            if let Ok((a, ms)) = j.handle.join() {
                let mb = a.memory_bytes() as f64 / 1e6;
                self.alt = Some(Pre { data: Arc::new(a), ms, mb });
            }
        }
        if self.ch_job.as_ref().is_some_and(|j| j.handle.is_finished()) {
            let j = self.ch_job.take().unwrap();
            if let Ok((c, ms)) = j.handle.join() {
                let mb = c.memory_bytes() as f64 / 1e6;
                self.ch = Some(Pre { data: Arc::new(c), ms, mb });
            }
        }
        if self.hl_job.as_ref().is_some_and(|j| j.handle.is_finished()) {
            let j = self.hl_job.take().unwrap();
            if let Ok((h, ms)) = j.handle.join() {
                let mb = h.memory_bytes() as f64 / 1e6;
                self.hl = Some(Pre { data: Arc::new(h), ms, mb });
            }
        }
        if self.hl_pending && self.hl.is_none() && self.hl_job.is_none() {
            if let Some(ch) = self.ch.as_ref().map(|c| c.data.clone()) {
                self.hl_pending = false;
                self.start_hl(ch);
            }
        }
        if self.avg_job.as_ref().is_some_and(|j| j.handle.is_finished()) {
            let j = self.avg_job.take().unwrap();
            self.avg = j.handle.join().ok();
        }
        if let (Some(c), None) = (&self.ch, &self.phast) {
            let (ch, t) = (c.data.clone(), Instant::now());
            let ph = Phast::new(&ch);
            let mb = ph.memory_bytes() as f64 / 1e6;
            self.phast = Some(Pre { data: Arc::new(ph), ms: t.elapsed().as_secs_f64() * 1000.0, mb });
        }
        if self.table_job.as_ref().is_some_and(|j| j.handle.is_finished()) {
            let j = self.table_job.take().unwrap();
            self.table = j.handle.join().ok();
        }
        if self.phast.is_some() {
            if let Some(v) = self.pending_iso.take() {
                self.compute_iso(v);
            }
            if self.pending_table {
                self.pending_table = false;
                self.start_table();
            }
        }
        if self.pending_run && self.ready() {
            self.pending_run = false;
            self.run_all(self.pending_animate);
        }
        if self.playing {
            self.advance(10f32.powf(self.speed) as usize);
            ctx.request_repaint();
        }
        if self.alt_job.is_some() || self.ch_job.is_some() || self.avg_job.is_some() || self.table_job.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
    }

    fn ready(&self) -> bool {
        (!self.use_algo[3] || self.alt.is_some()) && (!self.use_algo[4] || self.ch.is_some())
    }

    fn make_search(&self, a: RAlgo, s: u32, t: u32) -> Option<Box<dyn Search>> {
        let rg = self.loaded.as_ref()?.rg.clone();
        let g = RgGraph(rg.clone());
        Some(match a {
            RAlgo::Dijkstra => Box::new(AStar::new(g, s, t, Box::new(|_| 0u64) as Box<dyn Fn(u32) -> Cost>)),
            RAlgo::Bidir => Box::new(BiDijkstra::new(g, s, t)),
            RAlgo::AStar => Box::new(AStar::new(g, s, t, Box::new(move |u| rg.geo_h(u, t)) as Box<dyn Fn(u32) -> Cost>)),
            RAlgo::Alt => {
                let alt = self.alt.as_ref()?.data.clone();
                Box::new(AStar::new(g, s, t, Box::new(alt.heuristic(t, |_| 0)) as Box<dyn Fn(u32) -> Cost>))
            }
            RAlgo::Ch => Box::new(ChSearch::new(self.ch.as_ref()?.data.clone(), s, t, true)),
        })
    }

    /// Start all selected algorithms on the current query; `animate` steps them live, otherwise
    /// they run to completion at once.
    fn run_all(&mut self, animate: bool) {
        let (Some(s), Some(t)) = (self.start, self.goal) else { return };
        if !self.ready() {
            if self.use_algo[3] {
                self.start_alt();
            }
            if self.use_algo[4] {
                self.start_ch();
            }
            self.pending_run = true;
            self.pending_animate = animate;
            return;
        }
        self.runs.clear();
        for (i, (a, _, _)) in ALGOS.iter().enumerate() {
            if !self.use_algo[i] {
                continue;
            }
            let Some(mut silent) = self.make_search(*a, s, t) else { continue };
            silent.run();
            let final_us = silent.stats().wall_time_us;
            let Some(mut search) = self.make_search(*a, s, t) else { continue };
            if !animate {
                search.run();
            }
            let mut marks = Vec::new();
            search.marks(&mut marks);
            self.runs.push(Run { algo: i, search, marks, final_us });
        }
        self.playing = animate;
        self.overlay_dirty = true;
    }

    /// Step every unfinished run by `steps` expansions (lockstep, like the grid panes).
    fn advance(&mut self, steps: usize) {
        let mut any = false;
        for r in &mut self.runs {
            if r.search.finished() {
                continue;
            }
            for _ in 0..steps {
                if !r.search.step() {
                    break;
                }
            }
            r.search.marks(&mut r.marks);
            any |= !r.search.finished();
        }
        self.playing = self.playing && any;
        self.overlay_dirty = true;
    }

    fn run_to_end(&mut self) {
        for r in &mut self.runs {
            r.search.run();
            r.search.marks(&mut r.marks);
        }
        self.playing = false;
        self.overlay_dirty = true;
    }

    /// Towns whose position lies inside the loaded graph (within 1 km of some vertex).
    fn towns_here(&self) -> Vec<(&'static str, u32)> {
        let Some(l) = &self.loaded else { return Vec::new() };
        let mut out = Vec::new();
        for &(name, lon, lat) in TOWNS {
            let (x, y) = l.rg.project(lon, lat);
            if x < l.bounds.0 || x > l.bounds.2 || y < l.bounds.1 || y > l.bounds.3 {
                continue;
            }
            if let Some(v) = self.nearest_vertex(x, y) {
                let (vx, vy) = l.rg.graph.coord(v).unwrap();
                if (vx - x).hypot(vy - y) < 1000.0 {
                    out.push((name, v));
                }
            }
        }
        out
    }

    fn random_pair(&mut self) {
        let Some(l) = &self.loaded else { return };
        let n = l.rg.graph.num_vertices();
        let diag = ((l.bounds.2 - l.bounds.0).powi(2) + (l.bounds.3 - l.bounds.1).powi(2)).sqrt();
        let mut rng = Rng::new(Instant::now().elapsed().as_nanos() as u64 ^ (self.runs.len() as u64 + 77) ^ std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64));
        for _ in 0..300 {
            let (a, b) = (rng.below(n) as u32, rng.below(n) as u32);
            let (pa, pb) = (l.rg.graph.coord(a).unwrap(), l.rg.graph.coord(b).unwrap());
            if ((pa.0 - pb.0).powi(2) + (pa.1 - pb.1).powi(2)).sqrt() > diag * 0.4 {
                self.start = Some(a);
                self.goal = Some(b);
                break;
            }
        }
        self.runs.clear();
        self.overlay_dirty = true;
    }

    fn start_avg(&mut self) {
        let (Some(l), true) = (&self.loaded, self.ready()) else { return };
        let rg = l.rg.clone();
        let (alt, ch) = (self.alt.as_ref().map(|a| a.data.clone()), self.ch.as_ref().map(|c| c.data.clone()));
        let (use_algo, n_q) = (self.use_algo, self.avg_n);
        let progress = Arc::new(AtomicUsize::new(0));
        let pr = progress.clone();
        let handle = std::thread::spawn(move || {
            let n = rg.graph.num_vertices();
            let mut rng = Rng::new(12345);
            let mut avg = Avg { queries: n_q, ..Default::default() };
            for q in 0..n_q {
                let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
                for (i, (a, _, _)) in ALGOS.iter().enumerate() {
                    if !use_algo[i] {
                        continue;
                    }
                    let g = RgGraph(rg.clone());
                    let mut search: Box<dyn Search> = match a {
                        RAlgo::Dijkstra => Box::new(AStar::new(g, s, t, Box::new(|_| 0u64) as Box<dyn Fn(u32) -> Cost>)),
                        RAlgo::Bidir => Box::new(BiDijkstra::new(g, s, t)),
                        RAlgo::AStar => {
                            let r2 = rg.clone();
                            Box::new(AStar::new(g, s, t, Box::new(move |u| r2.geo_h(u, t)) as Box<dyn Fn(u32) -> Cost>))
                        }
                        RAlgo::Alt => match &alt {
                            Some(alt) => Box::new(AStar::new(g, s, t, Box::new(alt.heuristic(t, |_| 0)) as Box<dyn Fn(u32) -> Cost>)),
                            None => continue,
                        },
                        RAlgo::Ch => match &ch {
                            Some(ch) => Box::new(ChSearch::new(ch.clone(), s, t, true)),
                            None => continue,
                        },
                    };
                    search.run();
                    let st = search.stats();
                    avg.expanded[i] += st.expanded;
                    avg.relaxed[i] += st.relaxed;
                    avg.us[i] += st.wall_time_us;
                }
                pr.store(q + 1, Ordering::Relaxed);
            }
            avg
        });
        self.avg = None;
        self.avg_job = Some(Job { handle, progress, total: n_q });
    }

    // ---- rendering ----
    fn render_base(&self, size: Vec2) -> ColorImage {
        let (w, h) = (size.x as usize, size.y as usize);
        let mut img = vec![Color32::from_gray(24); w * h];
        let Some(l) = &self.loaded else { return ColorImage { size: [w, h], pixels: img } };
        let rg = &l.rg;
        let rect = Rect::from_min_size(Pos2::ZERO, size);
        let to_px = |p: (f64, f64)| self.to_screen(rect, p);
        let (wx0, wy0) = self.to_world(rect, rect.left_bottom());
        let (wx1, wy1) = self.to_world(rect, rect.right_top());
        let margin = 50.0 * self.mpp;
        let mut seen = vec![false; rg.num_geoms()];
        // draw unimportant roads first so motorways end up on top
        let mut order: Vec<usize> = (0..rg.graph.num_edges()).collect();
        order.sort_by_key(|&e| std::cmp::Reverse(rg.edge_class[e]));
        let max_class = |mpp: f64| -> u8 {
            if mpp < 20.0 { 8 } else if mpp < 40.0 { 6 } else if mpp < 70.0 { 5 } else if mpp < 120.0 { 4 } else if mpp < 250.0 { 3 } else { 2 }
        };
        let cmax = max_class(self.mpp);
        for e in order {
            let g = (rg.edge_geom[e] / 2) as usize;
            if seen[g] || rg.edge_class[e] > cmax {
                continue;
            }
            seen[g] = true;
            let (tail, head) = (l.tails[e], rg.graph.edge_head(e));
            let (a, b) = (rg.graph.coord(tail).unwrap(), rg.graph.coord(head).unwrap());
            if a.0.max(b.0) < wx0 - margin || a.0.min(b.0) > wx1 + margin || a.1.max(b.1) < wy0 - margin || a.1.min(b.1) > wy1 + margin {
                // endpoints outside; the polyline can still cross, but long segments are rare: test points too
                let pts = rg.edge_points(e);
                if pts.iter().all(|p| (p.0 as f64) < wx0 - margin || (p.0 as f64) > wx1 + margin || (p.1 as f64) < wy0 - margin || (p.1 as f64) > wy1 + margin) {
                    continue;
                }
            }
            let class = rg.edge_class[e];
            let (col, width) = match class {
                0 => (Color32::from_rgb(255, 140, 0), 3),
                1 => (Color32::from_rgb(240, 170, 60), 3),
                2 => (Color32::from_rgb(235, 210, 100), 2),
                3 => (Color32::from_rgb(225, 225, 225), 2),
                4 => (Color32::from_rgb(190, 190, 190), 1),
                _ => (Color32::from_rgb(120, 120, 125), 1),
            };
            let width = if self.mpp > 60.0 { 1 } else { width };
            let mut prev = to_px(a);
            let mut pts: Vec<Pos2> = rg.edge_points(e).iter().map(|p| to_px((p.0 as f64, p.1 as f64))).collect();
            pts.push(to_px(b));
            for p in pts {
                draw_line(&mut img, w, h, prev, p, col, width);
                prev = p;
            }
        }
        ColorImage { size: [w, h], pixels: img }
    }

    fn compute_iso(&mut self, v: u32) {
        let (Some(l), Some(ph), Some(ch)) = (&self.loaded, &self.phast, &self.ch) else { return };
        let t = Instant::now();
        let truth = sssp(&l.rg.graph, v, false);
        let dijkstra_us = t.elapsed().as_micros() as u64;
        let (d, st) = ph.data.one_to_all(&ch.data, v);
        let reached = d.iter().filter(|&&x| x < INF).count();
        // about 12 bands over the reached range, in a round number of minutes
        let max = d.iter().copied().filter(|&x| x < INF).max().unwrap_or(0);
        let want_min = (max as f64 / 600.0 / 12.0).max(0.5);
        let steps = [0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 60.0, 120.0];
        let step = steps.iter().copied().find(|&x| x >= want_min).unwrap_or(120.0);
        let band = (step * 600.0) as Cost;
        self.iso = Some(Iso { source: v, agree: d == truth, d, st, dijkstra_us, reached, band });
        self.iso_dirty = true;
    }

    fn start_table(&mut self) {
        let (Some(l), Some(ph), Some(ch)) = (&self.loaded, &self.phast, &self.ch) else { return };
        if self.table_points.len() < 2 || self.table_job.is_some() {
            return;
        }
        let (rg, ph, ch, pts) = (l.rg.clone(), ph.data.clone(), ch.data.clone(), self.table_points.clone());
        let handle = std::thread::spawn(move || {
            let n = rg.graph.num_vertices();
            let k = pts.len();
            let t = Instant::now();
            let truth: Vec<Vec<Cost>> = pts.iter().map(|&s| sssp(&rg.graph, s, false)).collect();
            let dij = t.elapsed().as_micros() as u64;
            let mut p2p = vec![0; k * k];
            let mut p2p_us = 0u64;
            for (i, &s) in pts.iter().enumerate() {
                for (j, &d) in pts.iter().enumerate() {
                    let r = ch_query(&ch, s, d, true);
                    p2p_us += r.stats.wall_time_us;
                    p2p[i * k + j] = r.cost.unwrap_or(INF);
                }
            }
            let t = Instant::now();
            let buckets = table_buckets(&ch, &pts, &pts);
            let b_us = t.elapsed().as_micros() as u64;
            let t = Instant::now();
            let sel = ph.select(&ch, &pts);
            let mut sc = RphastScratch::new(n);
            let mut rp = Vec::with_capacity(k * k);
            for &s in &pts {
                rp.extend(ph.rphast_query(&ch, &sel, s, &mut sc));
            }
            let rp_us = t.elapsed().as_micros() as u64;
            let mut agree = true;
            for i in 0..k {
                for j in 0..k {
                    let want = truth[i][pts[j] as usize];
                    agree &= p2p[i * k + j] == want && buckets[i * k + j] == want && rp[i * k + j] == want;
                }
            }
            TableResult {
                n: k,
                matrix: buckets,
                times: vec![
                    (format!("Dijkstra from each of {k} sources"), dij),
                    (format!("{} CH point-to-point queries (search time only)", k * k), p2p_us),
                    ("CH buckets".to_string(), b_us),
                    (format!("RPHAST (selection {} us, {} of {n} vertices)", sel.selection_us, sel.set.len()), rp_us),
                ],
                agree,
                set_size: sel.set.len(),
            }
        });
        self.table = None;
        self.table_job = Some(Job { handle, progress: Arc::new(AtomicUsize::new(0)), total: 1 });
    }

    fn render_iso(&self, size: Vec2) -> ColorImage {
        let (w, h) = (size.x as usize, size.y as usize);
        let mut img = vec![Color32::TRANSPARENT; w * h];
        let (Some(l), Some(iso)) = (&self.loaded, &self.iso) else { return ColorImage { size: [w, h], pixels: img } };
        let rg = &l.rg;
        let rect = Rect::from_min_size(Pos2::ZERO, size);
        let (wx0, wy0) = self.to_world(rect, rect.left_bottom());
        let (wx1, wy1) = self.to_world(rect, rect.right_top());
        let margin = 50.0 * self.mpp;
        let mut seen = vec![false; rg.num_geoms()];
        for e in 0..rg.graph.num_edges() {
            let g = (rg.edge_geom[e] / 2) as usize;
            if seen[g] {
                continue;
            }
            seen[g] = true;
            let (tail, head) = (l.tails[e], rg.graph.edge_head(e));
            let d = iso.d[tail as usize].min(iso.d[head as usize]);
            if d >= INF {
                continue;
            }
            let (a, b) = (rg.graph.coord(tail).unwrap(), rg.graph.coord(head).unwrap());
            let pts = rg.edge_points(e);
            let outside = |x: f64, y: f64| x < wx0 - margin || x > wx1 + margin || y < wy0 - margin || y > wy1 + margin;
            if outside(a.0, a.1) && outside(b.0, b.1) && pts.iter().all(|p| outside(p.0 as f64, p.1 as f64)) {
                continue;
            }
            let col = iso_color((d / iso.band) as usize);
            let width = match rg.edge_class[e] {
                0..=2 => 3,
                3 | 4 => 2,
                _ => 1,
            };
            let mut prev = self.to_screen(rect, a);
            let mut path: Vec<Pos2> = pts.iter().map(|p| self.to_screen(rect, (p.0 as f64, p.1 as f64))).collect();
            path.push(self.to_screen(rect, b));
            for p in path {
                draw_line(&mut img, w, h, prev, p, col, width);
                prev = p;
            }
        }
        ColorImage { size: [w, h], pixels: img }
    }

    fn render_overlay(&self, size: Vec2) -> ColorImage {
        let (w, h) = (size.x as usize, size.y as usize);
        let mut img = vec![Color32::TRANSPARENT; w * h];
        let Some(l) = &self.loaded else { return ColorImage { size: [w, h], pixels: img } };
        let rect = Rect::from_min_size(Pos2::ZERO, size);
        for run in &self.runs {
            if !self.show[run.algo] {
                continue;
            }
            let c = ALGOS[run.algo].2;
            for (v, m) in run.marks.iter().enumerate() {
                let col = match m.kind {
                    MarkKind::Closed => Color32::from_rgba_unmultiplied(c[0], c[1], c[2], 190),
                    MarkKind::ClosedBack => Color32::from_rgba_unmultiplied(c[2], c[0], c[1], 190),
                    MarkKind::Open | MarkKind::OpenBack => Color32::from_rgba_unmultiplied(255, 255, 255, 130),
                    MarkKind::None => continue,
                };
                let p = self.to_screen(rect, l.rg.graph.coord(v as u32).unwrap());
                let (x, y) = (p.x as i32, p.y as i32);
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let (px, py) = (x + dx, y + dy);
                        if px >= 0 && py >= 0 && (px as usize) < w && (py as usize) < h {
                            img[py as usize * w + px as usize] = col;
                        }
                    }
                }
            }
        }
        ColorImage { size: [w, h], pixels: img }
    }

    fn route_polyline(&self, rect: Rect, path: &[u32]) -> Vec<Pos2> {
        let Some(l) = &self.loaded else { return vec![] };
        let g = &l.rg.graph;
        let mut out = Vec::new();
        for w in path.windows(2) {
            let (u, v) = (w[0], w[1]);
            let e = g.out_range(u).filter(|&e| g.edge_head(e) == v).min_by_key(|&e| g.cost(e));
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
            ui.label("(extracts go to ~/.cache/shorter-path, see cities.toml and README)");
            if ui.button("Rescan").clicked() {
                *self = RoadView::new();
            }
            return;
        }
        ui.horizontal(|ui| {
            let before = self.selected;
            egui::ComboBox::from_id_salt("city").selected_text(&self.cities[self.selected]).show_ui(ui, |ui| {
                for (i, c) in self.cities.iter().enumerate() {
                    ui.selectable_value(&mut self.selected, i, c);
                }
            });
            if before != self.selected {
                self.load_selected_async();
            }
            if ui.button("Rescan").clicked() {
                let cur = self.cities.get(self.selected).cloned();
                self.cities = available_graphs();
                self.selected = cur.and_then(|c| self.cities.iter().position(|x| *x == c)).unwrap_or(0);
            }
        });
        ui.label(&self.load_msg);
        ui.separator();
        ui.horizontal(|ui| {
            for (t, n) in [(RTab::Routes, "Routes"), (RTab::Iso, "Isochrones (PHAST)"), (RTab::Table, "Distance tables"), (RTab::Hub, "Hub labels"), (RTab::Scaling, "Scaling")] {
                ui.selectable_value(&mut self.rtab, t, n);
            }
        });
        ui.separator();
        match self.rtab {
            RTab::Routes => self.side_routes(ui),
            RTab::Iso => self.side_iso(ui),
            RTab::Table => self.side_table(ui),
            RTab::Hub => self.side_hub(ui),
            RTab::Scaling => self.scaling.side(ui),
        }
        self.side_about(ui);
    }

    fn side_routes(&mut self, ui: &mut egui::Ui) {
        ui.strong("Query");
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.pick, Pick::Start, "click = start");
            ui.selectable_value(&mut self.pick, Pick::Goal, "click = destination");
        });
        ui.horizontal(|ui| {
            if ui.button("Random far-apart pair").clicked() {
                self.random_pair();
            }
            let towns = self.towns_here();
            if !towns.is_empty() {
                egui::ComboBox::from_id_salt("town_pick").selected_text("Town...").show_ui(ui, |ui| {
                    for (name, v) in &towns {
                        if ui.selectable_label(false, *name).clicked() {
                            match self.pick {
                                Pick::Goal => self.goal = Some(*v),
                                _ => {
                                    self.start = Some(*v);
                                    self.pick = Pick::Goal;
                                }
                            }
                            self.runs.clear();
                            self.overlay_dirty = true;
                        }
                    }
                });
            }
            if ui.button("Fit view").clicked() {
                if let Some(l) = &self.loaded {
                    let b = l.bounds;
                    self.centre = ((b.0 + b.2) / 2.0, (b.1 + b.3) / 2.0);
                    self.mpp = ((b.2 - b.0) / 900.0).max((b.3 - b.1) / 700.0).max(0.5);
                    self.base = None;
                }
            }
        });
        ui.label("Algorithms (all run on the same query):");
        for (i, (_, name, c)) in ALGOS.iter().enumerate() {
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.use_algo[i], "");
                crate::explain(ui.colored_label(Color32::from_rgb(c[0], c[1], c[2]), *name), name);
            });
        }
        let can = self.start.is_some() && self.goal.is_some();
        ui.horizontal(|ui| {
            if ui.add_enabled(can, egui::Button::new("Run")).on_hover_text("start all selected algorithms and watch the search spaces grow").clicked() {
                self.run_all(true);
            }
            let label = if self.playing { "Pause" } else { "Resume" };
            if ui.add_enabled(!self.runs.is_empty(), egui::Button::new(label)).clicked() {
                self.playing = !self.playing && self.runs.iter().any(|r| !r.search.finished());
            }
            if ui.add_enabled(!self.runs.is_empty(), egui::Button::new("Step")).clicked() {
                self.playing = false;
                self.advance(1);
            }
            if ui.add_enabled(!self.runs.is_empty(), egui::Button::new("Finish")).clicked() {
                self.run_to_end();
            }
            if ui.button("Clean reset").on_hover_text("forget ALT and CH preprocessing (and ignore the disk cache); the next run includes building it").clicked() {
                self.alt = None;
                self.ch = None;
                self.fresh_alt = true;
                self.fresh_ch = true;
                self.phast = None;
                self.alt_job = None;
                self.ch_job = None;
                self.runs.clear();
                self.playing = false;
                self.overlay_dirty = true;
            }
            if ui.button("Precompute").on_hover_text("build ALT and CH now").clicked() {
                if self.use_algo[3] {
                    self.start_alt();
                }
                if self.use_algo[4] {
                    self.start_ch();
                }
            }
        });
        ui.add(egui::Slider::new(&mut self.speed, 0.0..=4.0).text("speed (10^x expansions/frame)"));
        if self.pending_run {
            ui.label("waiting for preprocessing, then running...");
        }
        if self.alt_job.is_some() {
            ui.label("building ALT landmarks...");
        }
        if let Some(j) = &self.ch_job {
            let d = j.progress.load(Ordering::Relaxed);
            ui.add(egui::ProgressBar::new(d as f32 / j.total.max(1) as f32).text(format!("building CH: {d} / {}", j.total)));
        }

        ui.separator();
        ui.strong("Results (same query)");
        if self.runs.is_empty() {
            ui.label("Pick start and destination on the map, then Run.");
        } else {
            let best = self.runs.iter().map(|r| r.search.stats().path_cost).filter(|&c| c < INF).min();
            egui::Grid::new("runs").striped(true).show(ui, |ui| {
                for h in ["show", "algorithm", "expanded", "relaxed", "query", "route", "preproc."] {
                    ui.strong(h);
                }
                ui.end_row();
                for r in &self.runs {
                    let (_, name, c) = ALGOS[r.algo];
                    ui.checkbox(&mut self.show[r.algo], "");
                    ui.colored_label(Color32::from_rgb(c[0], c[1], c[2]), name);
                    let st = r.search.stats();
                    ui.monospace(st.expanded.to_string());
                    ui.monospace(st.relaxed.to_string());
                    ui.monospace(if r.search.finished() { fmt_us(r.final_us) } else { "...".into() });
                    let route = if st.path_cost < INF {
                        let t = fmt_time(st.path_cost);
                        if Some(st.path_cost) != best { format!("{t} (longer!)") } else { t }
                    } else {
                        "none".into()
                    };
                    ui.monospace(route);
                    let pre = match r.algo {
                        3 => self.alt.as_ref().map_or("-".into(), |a| format!("{:.0} ms, {:.0} MB{}", a.data.preprocessing_us as f64 / 1000.0, a.mb, cache_tag(a.data.preprocessing_us as f64 / 1000.0, a.ms))),
                        4 => self.ch.as_ref().map_or("-".into(), |c| format!("{:.0} ms, {:.0} MB{}", c.data.build.contraction_ms, c.mb, cache_tag(c.data.build.contraction_ms, c.ms))),
                        _ => "-".into(),
                    };
                    ui.monospace(pre);
                    ui.end_row();
                }
            });
            let ex: Vec<u64> = self.runs.iter().map(|r| r.search.stats().expanded).collect();
            let max = ex.iter().copied().max().unwrap_or(1).max(1);
            for (k, r) in self.runs.iter().enumerate() {
                let c = ALGOS[r.algo].2;
                ui.add(egui::ProgressBar::new(ex[k] as f32 / max as f32).fill(Color32::from_rgb(c[0], c[1], c[2])).text(format!("{}: {} ({:.0}x fewer than the most)", ALGOS[r.algo].1, ex[k], max as f64 / ex[k].max(1) as f64)));
            }
        }
        let a = ui.checkbox(&mut self.show_overlay, "search spaces (settled vertices)").changed();
        let b = ui.checkbox(&mut self.show_routes, "routes").changed();
        self.overlay_dirty |= a || b;

        ui.separator();
        ui.strong("Average over random queries");
        ui.add(egui::Slider::new(&mut self.avg_n, 10..=5000).logarithmic(true).text("queries"));
        ui.horizontal(|ui| {
            let ok = self.ready() && self.avg_job.is_none();
            if ui.add_enabled(ok, egui::Button::new("Run average")).on_hover_text("needs ALT/CH built (press Precompute)").clicked() {
                self.start_avg();
            }
            if let Some(j) = &self.avg_job {
                let d = j.progress.load(Ordering::Relaxed);
                ui.add(egui::ProgressBar::new(d as f32 / j.total.max(1) as f32).text(format!("{d} / {}", j.total)));
            }
        });
        if let Some(a) = &self.avg {
            egui::Grid::new("avg").striped(true).show(ui, |ui| {
                for h in ["algorithm", "expanded", "relaxed", "time"] {
                    ui.strong(h);
                }
                ui.end_row();
                for (i, (_, name, c)) in ALGOS.iter().enumerate() {
                    if !self.use_algo[i] || a.expanded[i] == 0 {
                        continue;
                    }
                    let q = a.queries as u64;
                    crate::explain(ui.colored_label(Color32::from_rgb(c[0], c[1], c[2]), *name), name);
                    ui.monospace((a.expanded[i] / q).to_string());
                    ui.monospace((a.relaxed[i] / q).to_string());
                    ui.monospace(fmt_us(a.us[i] / q));
                    ui.end_row();
                }
            });
        }

    }

    fn side_iso(&mut self, ui: &mut egui::Ui) {
        crate::explain(ui.strong("Travel-time isochrones from one source"), "PHAST");
        ui.label("PHAST: an upward CH search, then one linear sweep over all vertices in rank order. Compared with a full Dijkstra from the same source.");
        let ready = self.phast.is_some();
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.pick, Pick::Iso, "click = isochrone source");
        });
        if !ready {
            ui.label("PHAST needs the contraction hierarchy.");
            if self.ch_job.is_none() && ui.button("Build CH").clicked() {
                self.start_ch();
            }
            if let Some(j) = &self.ch_job {
                let d = j.progress.load(Ordering::Relaxed);
                ui.add(egui::ProgressBar::new(d as f32 / j.total.max(1) as f32).text(format!("building CH: {d} / {}", j.total)));
            }
        } else if let Some(p) = &self.phast {
            ui.label(format!("PHAST structure {:.1} MB", p.mb));
        }
        ui.checkbox(&mut self.show_iso, "show isochrones");
        if let Some(iso) = &self.iso {
            ui.separator();
            let phast_us = iso.st.upward_us + iso.st.sweep_us;
            egui::Grid::new("iso_times").show(ui, |ui| {
                ui.label("PHAST");
                ui.monospace(format!("{} (upward {} + sweep {})", fmt_us(phast_us), fmt_us(iso.st.upward_us), fmt_us(iso.st.sweep_us)));
                ui.end_row();
                ui.label("Dijkstra");
                ui.monospace(fmt_us(iso.dijkstra_us));
                ui.end_row();
                ui.label("speed-up");
                ui.monospace(format!("{:.1}x", iso.dijkstra_us as f64 / phast_us.max(1) as f64));
                ui.end_row();
                ui.label("upward search settled");
                ui.monospace(format!("{} of {} vertices", iso.st.upward_settled, iso.d.len()));
                ui.end_row();
                ui.label("reached");
                ui.monospace(iso.reached.to_string());
                ui.end_row();
                ui.label("distances equal Dijkstra's");
                ui.monospace(if iso.agree { "yes" } else { "NO (bug)" });
                ui.end_row();
            });
            ui.label(format!("source vertex {}", iso.source));
        }
        ui.separator();
        if let Some(iso) = &self.iso {
            let step = iso.band as f64 / 600.0;
            ui.label(format!("Colour bands ({step} minutes each, rescaled to the farthest reachable vertex):"));
            ui.horizontal_wrapped(|ui| {
                for b in 0..12 {
                    ui.colored_label(iso_color(b), format!("\u{25a0} {}-{}", b as f64 * step, (b + 1) as f64 * step));
                }
            });
        }
    }

    fn side_table(&mut self, ui: &mut egui::Ui) {
        ui.strong("Distance table between selected points");
        ui.label("Four ways to get all k x k travel times; all must agree.");
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.pick, Pick::Table, "click = add point");
            if ui.button("Clear").clicked() {
                self.table_points.clear();
                self.table = None;
            }
        });
        ui.horizontal(|ui| {
            ui.add(egui::Slider::new(&mut self.table_n, 2..=60).text("points"));
            if ui.button("Random points").clicked() {
                if let Some(l) = &self.loaded {
                    let n = l.rg.graph.num_vertices();
                    let mut rng = Rng::new(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64));
                    self.table_points = (0..self.table_n).map(|_| rng.below(n) as u32).collect();
                    self.table = None;
                }
            }
        });
        ui.label(format!("{} points selected", self.table_points.len()));
        let can = self.table_points.len() >= 2 && self.table_job.is_none();
        if ui.add_enabled(can, egui::Button::new("Compute table")).clicked() {
            if self.phast.is_some() {
                self.start_table();
            } else {
                self.pending_table = true;
                self.start_ch();
            }
        }
        if self.pending_table {
            ui.label("building the hierarchy first...");
        }
        if let Some(j) = &self.ch_job {
            let d = j.progress.load(Ordering::Relaxed);
            ui.add(egui::ProgressBar::new(d as f32 / j.total.max(1) as f32).text(format!("building CH: {d} / {}", j.total)));
        }
        if self.table_job.is_some() {
            ui.label("computing (the Dijkstra baseline is the slow part)...");
        }
        if let Some(t) = &self.table {
            ui.separator();
            let fastest = t.times.iter().map(|x| x.1).min().unwrap_or(1).max(1);
            egui::Grid::new("table_times").striped(true).show(ui, |ui| {
                for (name, us) in &t.times {
                    crate::explain(ui.label(name), name);
                    ui.monospace(format!("{}  ({:.0}x)", fmt_us(*us), *us as f64 / fastest as f64));
                    ui.end_row();
                }
            });
            ui.label(format!("all four methods agree: {}; RPHAST restricted set {} vertices", if t.agree { "yes" } else { "NO (bug)" }, t.set_size));
            ui.separator();
            ui.label("Travel times in minutes (row = from, column = to):");
            egui::ScrollArea::both().max_height(320.0).show(ui, |ui| {
                egui::Grid::new("matrix").spacing([6.0, 2.0]).show(ui, |ui| {
                    ui.label("");
                    for j in 0..t.n {
                        ui.strong((j + 1).to_string());
                    }
                    ui.end_row();
                    for i in 0..t.n {
                        ui.strong((i + 1).to_string());
                        for j in 0..t.n {
                            let c = t.matrix[i * t.n + j];
                            ui.monospace(if c >= INF { "-".to_string() } else { format!("{:.0}", c as f64 / 600.0) });
                        }
                        ui.end_row();
                    }
                });
            });
        }
    }

    fn side_about(&mut self, ui: &mut egui::Ui) {
        ui.separator();
        ui.collapsing("About / limitations", |ui| {
            ui.label("Map data \u{a9} OpenStreetMap contributors (ODbL).");
            ui.label("Travel times come from maxspeed or a per-class default. Turn restrictions and turn costs are ignored. Distances use an equirectangular projection (error up to about 2%).");
            ui.label("Road classes drawn: motorway (orange) ... residential (grey); small roads are hidden when zoomed out.");
            ui.label(format!("Classes: {}", CLASS_NAMES.join(", ")));
        });
    }

    pub fn canvas(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let (resp, painter) = ui.allocate_painter(ui.available_size(), egui::Sense::click_and_drag());
        let rect = resp.rect;
        painter.rect_filled(rect, 0.0, Color32::from_gray(24));
        if self.loaded.is_none() {
            return;
        }
        // zoom around the cursor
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
                if let Some(v) = self.nearest_vertex(w.0, w.1) {
                    match self.pick {
                        Pick::Start => {
                            self.start = Some(v);
                            self.pick = Pick::Goal;
                        }
                        Pick::Goal => self.goal = Some(v),
                        Pick::Iso => {
                            if self.phast.is_some() {
                                self.compute_iso(v);
                            } else {
                                self.pending_iso = Some(v);
                                self.start_ch();
                            }
                        }
                        Pick::Table => {
                            if self.table_points.len() < 60 {
                                self.table_points.push(v);
                                self.table = None;
                            }
                        }
                    }
                    if matches!(self.pick, Pick::Start | Pick::Goal) {
                        self.runs.clear();
                        self.playing = false;
                    }
                }
            }
        }

        // base raster: re-render when the view changed and no drag is in progress
        let size = rect.size();
        let stale = self.base.as_ref().is_none_or(|(_, c, m, s)| *c != self.centre || *m != self.mpp || *s != size);
        if stale && !resp.dragged() {
            let img = self.render_base(size);
            self.base = Some((ctx.load_texture("road_base", img, TextureOptions::NEAREST), self.centre, self.mpp, size));
        }
        let place = |view: &(TextureHandle, (f64, f64), f64, Vec2), me: &Self| -> Rect {
            // where the texture's world rectangle lies under the current view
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
        // overlay raster
        if self.show_overlay && !self.runs.is_empty() {
            let ostale = self.overlay.as_ref().is_none_or(|(_, c, m, s)| *c != self.centre || *m != self.mpp || *s != size) || self.overlay_dirty;
            if ostale && !resp.dragged() {
                let img = self.render_overlay(size);
                self.overlay = Some((ctx.load_texture("road_overlay", img, TextureOptions::NEAREST), self.centre, self.mpp, size));
                self.overlay_dirty = false;
            }
            if let Some(v) = &self.overlay {
                painter.image(v.0.id(), place(v, self), uv, Color32::WHITE);
            }
        }
        // isochrones
        if self.show_iso && self.iso.is_some() {
            let istale = self.iso_tex.as_ref().is_none_or(|(_, c, m, s)| *c != self.centre || *m != self.mpp || *s != size) || self.iso_dirty;
            if istale && !resp.dragged() {
                let img = self.render_iso(size);
                self.iso_tex = Some((ctx.load_texture("road_iso", img, TextureOptions::NEAREST), self.centre, self.mpp, size));
                self.iso_dirty = false;
            }
            if let Some(v) = &self.iso_tex {
                painter.image(v.0.id(), place(v, self), uv, Color32::WHITE);
            }
            if let (Some(l), Some(iso)) = (&self.loaded, &self.iso) {
                let p = self.to_screen(rect, l.rg.graph.coord(iso.source).unwrap());
                painter.circle_filled(p, 8.0, Color32::WHITE);
                painter.circle_stroke(p, 8.0, egui::Stroke::new(2.5, Color32::BLACK));
            }
        }
        // table points
        if let Some(l) = &self.loaded {
            for (i, &v) in self.table_points.iter().enumerate() {
                let p = self.to_screen(rect, l.rg.graph.coord(v).unwrap());
                painter.circle_filled(p, 9.0, Color32::from_rgb(40, 90, 200));
                painter.circle_stroke(p, 9.0, egui::Stroke::new(1.5, Color32::WHITE));
                painter.text(p, egui::Align2::CENTER_CENTER, (i + 1).to_string(), egui::FontId::proportional(10.0), Color32::WHITE);
            }
        }
        // routes
        if self.show_routes {
            for run in &self.runs {
                let path = if run.search.finished() { run.search.path() } else { Vec::new() };
                if !self.show[run.algo] || path.len() < 2 {
                    continue;
                }
                let c = ALGOS[run.algo].2;
                let pts = self.route_polyline(rect, &path);
                let w = 5.0 - run.algo as f32 * 0.7;
                painter.add(egui::Shape::line(pts.clone(), egui::Stroke::new(w + 2.0, Color32::BLACK)));
                painter.add(egui::Shape::line(pts, egui::Stroke::new(w, Color32::from_rgb(c[0].max(80), c[1].max(80), c[2].max(80)))));
            }
        }
        // hub labels of the current query
        if self.rtab == RTab::Hub && self.hl_show {
            if let (Some(l), Some(hl), Some(a), Some(b)) = (&self.loaded, &self.hl, self.start, self.goal) {
                let h = &hl.data;
                let (out, inn) = (&h.out[a as usize], &h.inn[b as usize]);
                let (_, best, _) = h.query(a, b);
                if best.is_some() {
                    let path = h.path(a, b);
                    if path.len() >= 2 {
                        let pts = self.route_polyline(rect, &path);
                        painter.add(egui::Shape::line(pts.clone(), egui::Stroke::new(6.0, Color32::BLACK)));
                        painter.add(egui::Shape::line(pts, egui::Stroke::new(3.5, Color32::from_rgb(255, 205, 40))));
                    }
                }
                let at = |rank: u32| self.to_screen(rect, l.rg.graph.coord(h.order[rank as usize]).unwrap());
                let in_other = |list: &[spcore::hublabel::Entry], rank: u32| list.iter().any(|e| e.hub == rank);
                for e in out {
                    let common = in_other(inn, e.hub);
                    let c = if common { Color32::from_rgb(120, 230, 120) } else { Color32::from_rgb(70, 140, 255) };
                    painter.circle_filled(at(e.hub), if common { 4.5 } else { 3.5 }, c);
                    painter.circle_stroke(at(e.hub), if common { 4.5 } else { 3.5 }, egui::Stroke::new(1.0, Color32::BLACK));
                }
                for e in inn {
                    if in_other(out, e.hub) {
                        continue;
                    }
                    painter.circle_filled(at(e.hub), 3.5, Color32::from_rgb(255, 150, 40));
                    painter.circle_stroke(at(e.hub), 3.5, egui::Stroke::new(1.0, Color32::BLACK));
                }
                if let Some(r) = best {
                    painter.circle_stroke(at(r), 10.0, egui::Stroke::new(3.0, Color32::YELLOW));
                }
            }
        }
        // markers
        if let (Some(l), Some(s)) = (&self.loaded, self.start) {
            let p = self.to_screen(rect, l.rg.graph.coord(s).unwrap());
            painter.circle_filled(p, 8.0, Color32::from_rgb(30, 200, 60));
            painter.circle_stroke(p, 8.0, egui::Stroke::new(2.0, Color32::BLACK));
        }
        if let (Some(l), Some(t)) = (&self.loaded, self.goal) {
            let p = self.to_screen(rect, l.rg.graph.coord(t).unwrap());
            painter.circle_filled(p, 8.0, Color32::from_rgb(230, 40, 40));
            painter.circle_stroke(p, 8.0, egui::Stroke::new(2.0, Color32::BLACK));
        }
        painter.text(rect.right_bottom() - Vec2::new(8.0, 6.0), egui::Align2::RIGHT_BOTTOM, "\u{a9} OpenStreetMap contributors (ODbL)", egui::FontId::proportional(12.0), Color32::from_gray(200));
        painter.text(rect.left_top() + Vec2::new(8.0, 6.0), egui::Align2::LEFT_TOP, format!("{:.1} m/pixel; scroll = zoom, drag = pan, click = place point", self.mpp), egui::FontId::proportional(13.0), Color32::from_gray(210));
    }
}

/// Isochrone colour of a band: green -> yellow -> red -> purple -> blue.
fn iso_color(band: usize) -> Color32 {
    const P: [[u8; 3]; 12] = [
        [30, 200, 80],
        [110, 215, 60],
        [190, 225, 50],
        [245, 215, 40],
        [250, 165, 40],
        [245, 115, 40],
        [230, 60, 50],
        [200, 40, 100],
        [160, 50, 160],
        [110, 70, 200],
        [70, 110, 220],
        [60, 160, 230],
    ];
    let c = P[band.min(11)];
    Color32::from_rgb(c[0], c[1], c[2])
}

/// Clip the segment to `[0,w] x [0,h]` (Liang-Barsky), then Bresenham with a square brush.
pub(crate) fn draw_line(img: &mut [Color32], w: usize, h: usize, a: Pos2, b: Pos2, col: Color32, width: i32) {
    let (x0, y0, x1, y1) = (a.x as f64, a.y as f64, b.x as f64, b.y as f64);
    let (dx, dy) = (x1 - x0, y1 - y0);
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for (p, q) in [(-dx, x0), (dx, w as f64 - 1.0 - x0), (-dy, y0), (dy, h as f64 - 1.0 - y0)] {
        if p == 0.0 {
            if q < 0.0 {
                return;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return;
                }
                t0 = t0.max(r);
            } else {
                if r < t0 {
                    return;
                }
                t1 = t1.min(r);
            }
        }
    }
    let (mut x, mut y) = ((x0 + t0 * dx).round() as i32, (y0 + t0 * dy).round() as i32);
    let (ex, ey) = ((x0 + t1 * dx).round() as i32, (y0 + t1 * dy).round() as i32);
    let (adx, ady) = ((ex - x).abs(), -(ey - y).abs());
    let (sx, sy) = (if x < ex { 1 } else { -1 }, if y < ey { 1 } else { -1 });
    let mut err = adx + ady;
    loop {
        for oy in 0..width {
            for ox in 0..width {
                let (px, py) = (x + ox - width / 2, y + oy - width / 2);
                if px >= 0 && py >= 0 && (px as usize) < w && (py as usize) < h {
                    img[py as usize * w + px as usize] = col;
                }
            }
        }
        if x == ex && y == ey {
            break;
        }
        let e2 = 2 * err;
        if e2 >= ady {
            err += ady;
            x += sx;
        }
        if e2 <= adx {
            err += adx;
            y += sy;
        }
    }
}

/// Large towns for the "Town..." picker (name, lon, lat); shown when inside the loaded graph.
const TOWNS: &[(&str, f64, f64)] = &[
    ("Bratislava", 17.107, 48.148), ("Košice", 21.261, 48.717), ("Prešov", 21.239, 49.000),
    ("Žilina", 18.739, 49.223), ("Banská Bystrica", 19.146, 48.736), ("Nitra", 18.091, 48.308),
    ("Trnava", 17.588, 48.377), ("Trenčín", 18.040, 48.894), ("Martin", 18.922, 49.066),
    ("Poprad", 20.298, 49.060), ("Zvolen", 19.126, 48.575), ("Komárno", 18.123, 47.763),
    ("Michalovce", 21.919, 48.755), ("Lučenec", 19.665, 48.331), ("Dolný Kubín", 19.297, 49.209),
    ("Berlin Mitte", 13.405, 52.520), ("Berlin Alexanderplatz", 13.413, 52.521), ("Berlin Zoo", 13.332, 52.507),
    ("Berlin Spandau", 13.200, 52.535), ("Berlin Neukölln", 13.440, 52.481), ("Berlin Pankow", 13.402, 52.569),
    ("Vienna centre", 16.373, 48.208), ("Prague centre", 14.421, 50.088), ("Budapest centre", 19.040, 47.498),
];

/// Hub labels are memory-hungry: refuse graphs above this many vertices.
const HL_ROAD_MAX_VERTICES: usize = 50_000;

/// Read a city graph and build the nearest-vertex buckets (worker-thread safe).
fn build_loaded(name: &str) -> Result<Loaded, String> {
    let rg = Arc::new(load_graph(name).map_err(|e| e.to_string())?);
    let n = rg.graph.num_vertices();
    let mut tails = vec![0u32; rg.graph.num_edges()];
    for u in 0..n as u32 {
        for e in rg.graph.out_range(u) {
            tails[e] = u;
        }
    }
    let b = rg.bounds();
    let size = 400.0;
    let dim = (((b.2 - b.0) / size) as usize + 1, ((b.3 - b.1) / size) as usize + 1);
    let mut bucket = vec![Vec::new(); dim.0 * dim.1];
    for v in 0..n as u32 {
        let (x, y) = rg.graph.coord(v).unwrap();
        let (bx, by) = (((x - b.0) / size) as usize, ((y - b.1) / size) as usize);
        bucket[by * dim.0 + bx].push(v);
    }
    Ok(Loaded { rg, tails, bucket, bucket_dim: dim, bucket_size: size, bounds: b })
}
