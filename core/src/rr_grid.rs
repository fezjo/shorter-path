//! Ramalingam-Reps dynamic SSSP on the terrain grid, for the GUI: the source's distance field is
//! kept across terrain edits and repaired with `DynSssp`; every repair can be replayed as a
//! `Search` (one expansion per step) so the audience sees the repaired region grow.
use crate::astar::Stats;
use crate::graph::{Cost, INF};
use crate::grid::{diff_edges, Grid};
use crate::rr::DynSssp;
use crate::search::{Mark, MarkKind, Search};

/// What the last build or repair did.
#[derive(Clone, Default)]
pub struct RrBatch {
    /// `None` for the initial build
    pub before: Option<Vec<Cost>>,
    pub order: Vec<u32>,
    pub relaxed: u64,
    pub pushed: u64,
    /// vertices whose distance changed
    pub changed: usize,
    /// the paper's `||delta||`
    pub delta: usize,
    pub edges_changed: usize,
    /// cells reachable from the source: what Dijkstra from scratch would settle
    pub scratch_expanded: u64,
    pub micros: u64,
}

pub struct GridRr {
    pub rr: DynSssp<Grid>,
    pub last: RrBatch,
    /// cumulative expansions of all repairs since the build (initial build excluded)
    pub repair_expanded: u64,
    pub repair_scratch: u64,
}

impl GridRr {
    pub fn new(grid: &Grid, source: u32) -> Self {
        let t = std::time::Instant::now();
        let rr = DynSssp::new(grid.clone(), source);
        let micros = t.elapsed().as_micros() as u64;
        let reach = rr.g.iter().filter(|&&d| d < INF).count() as u64;
        let last = RrBatch {
            order: rr.order.clone(),
            relaxed: rr.stats.relaxed,
            pushed: rr.stats.pushed,
            changed: reach as usize,
            scratch_expanded: reach,
            micros,
            ..Default::default()
        };
        GridRr { rr, last, repair_expanded: 0, repair_scratch: 0 }
    }

    pub fn grid(&self) -> &Grid {
        self.rr.graph()
    }

    /// Adopt the edited grid (same size). Returns false if nothing differed.
    pub fn sync(&mut self, new: &Grid) -> bool {
        let old = self.rr.graph();
        assert_eq!((old.w, old.h), (new.w, new.h));
        let toggled = old.corner_cutting != new.corner_cutting;
        let changed: Vec<u32> = if toggled {
            (0..new.cells.len() as u32).collect()
        } else {
            (0..new.cells.len() as u32).filter(|&v| new.cells[v as usize] != old.cells[v as usize]).collect()
        };
        if changed.is_empty() && !toggled {
            return false;
        }
        let diff = diff_edges(old, new, &changed);
        let before = self.rr.g.clone();
        let s0 = self.rr.stats.clone();
        *self.rr.graph_mut() = new.clone();
        let t = std::time::Instant::now();
        self.rr.update_edges(&diff);
        let micros = t.elapsed().as_micros() as u64;
        let reach = self.rr.g.iter().filter(|&&d| d < INF).count() as u64;
        self.repair_expanded += self.rr.last_expanded;
        self.repair_scratch += reach;
        self.last = RrBatch {
            before: Some(before),
            order: self.rr.order.clone(),
            relaxed: self.rr.stats.relaxed - s0.relaxed,
            pushed: self.rr.stats.pushed - s0.pushed,
            changed: self.rr.last_changed,
            delta: self.rr.last_delta,
            edges_changed: diff.len(),
            scratch_expanded: reach,
            micros,
        };
        true
    }

    pub fn replay(&self) -> RrReplay {
        let n = self.rr.g.len();
        let mut info = Vec::new();
        let b = &self.last;
        match &b.before {
            None => info.push(format!("initial build: {} expansions (every reachable cell once)", b.order.len())),
            Some(_) => {
                info.push(format!(
                    "repair: {} directed edges changed, {} expansions ({} cells changed their distance, ||delta|| = {}); Dijkstra from scratch settles {}",
                    b.edges_changed, b.order.len(), b.changed, b.delta, b.scratch_expanded
                ));
                info.push(format!("since the build: {} expansions repairing against {} for the same number of reruns", self.repair_expanded, self.repair_scratch));
            }
        }
        RrReplay {
            n,
            order: b.order.clone(),
            after: self.rr.g.clone(),
            before: b.before.clone(),
            pos: 0,
            stats: Stats { path_cost: INF, ..Default::default() },
            full: Stats { expanded: b.order.len() as u64, relaxed: b.relaxed, pushed: b.pushed, wall_time_us: b.micros, path_cost: INF, ..Default::default() },
            info,
            done: false,
        }
    }
}

/// One repair (or the initial build) replayed one expansion per step. White-ish `Closed` cells
/// were expanded but ended with the distance they had; `ClosedBack` cells ended with a new one.
pub struct RrReplay {
    n: usize,
    order: Vec<u32>,
    after: Vec<Cost>,
    before: Option<Vec<Cost>>,
    pos: usize,
    stats: Stats,
    full: Stats,
    info: Vec<String>,
    done: bool,
}

impl Search for RrReplay {
    fn step(&mut self) -> bool {
        if self.done {
            return false;
        }
        if self.pos < self.order.len() {
            self.pos += 1;
            self.stats.expanded = self.pos as u64;
            if self.pos < self.order.len() {
                return true;
            }
        }
        self.done = true;
        self.stats = self.full.clone();
        false
    }
    fn finished(&self) -> bool {
        self.done
    }
    fn stats(&self) -> &Stats {
        &self.stats
    }
    fn path(&self) -> Vec<u32> {
        Vec::new()
    }
    fn marks(&self, out: &mut Vec<Mark>) {
        out.clear();
        out.resize(self.n, Mark::default());
        let total = self.order.len().max(1) as f32;
        for (i, &v) in self.order[..self.pos].iter().enumerate() {
            let changed = self.before.as_ref().is_none_or(|b| b[v as usize] != self.after[v as usize]);
            out[v as usize] = Mark { kind: if changed { MarkKind::ClosedBack } else { MarkKind::Closed }, t: i as f32 / total };
        }
    }
    fn info(&self) -> Vec<String> {
        self.info.clone()
    }
    fn field(&self) -> Option<Vec<f32>> {
        Some(self.after.iter().map(|&d| if d >= INF { f32::NAN } else { d as f32 }).collect())
    }
}

/// For tests and the GUI: is the maintained field equal to a fresh Dijkstra?
pub fn field_matches_dijkstra(g: &GridRr) -> bool {
    let fresh = crate::astar::sssp(g.grid(), g.rr.source, false);
    fresh.iter().zip(&g.rr.g).all(|(a, b)| a == b)
}

