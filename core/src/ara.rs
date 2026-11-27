//! ARA* (Likhachev, Gordon, Thrun 2003): anytime A* with an inflated heuristic `eps * h`,
//! lowering `eps` step by step and reusing earlier work.
//!
//! Follows Figure 3 of the paper: each `ImprovePath` iteration expands every state at most once
//! (CLOSED), a state whose g drops after it was expanded goes to INCONS, the next iteration starts
//! from OPEN + INCONS. Published bound: `eps' = min(eps, g(goal) / min over OPEN u INCONS of g + h)`.
//!
//! `eps` is kept in percent (300 = 3.0) so every key stays an integer.
use crate::astar::Stats;
use crate::graph::{Cost, Graph, INF};
use crate::search::{Mark, MarkKind, Search};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::time::Instant;

const NONE: u32 = u32::MAX;

/// Result of one `ImprovePath` call.
#[derive(Clone, Debug)]
pub struct AraIter {
    /// inflation used, percent
    pub eps_pct: u32,
    /// expansions in this iteration only
    pub expanded: u64,
    /// published bound eps' in percent (never below 100), `None` if there is no solution yet
    pub bound_pct: Option<u32>,
    /// cost of the path found (`INF` if none)
    pub path_cost: Cost,
    pub g_goal: Cost,
}

/// Default schedule of the lecture: 3.0, 2.0, 1.5, 1.0.
pub const DEFAULT_SCHEDULE: [u32; 4] = [300, 200, 150, 100];

pub struct AraStar<G: Graph, H: Fn(u32) -> Cost> {
    graph: G,
    h: H,
    pub source: u32,
    pub target: u32,
    schedule: Vec<u32>,
    /// index of the current iteration in `schedule`
    pub iter: usize,
    pub g: Vec<Cost>,
    parent: Vec<u32>,
    /// expanded in the current iteration
    pub closed: Vec<bool>,
    /// in OPEN
    pub open: Vec<bool>,
    /// in INCONS
    pub incons: Vec<bool>,
    /// how many times each state was expanded in the current iteration (always <= 1)
    iter_count: Vec<u32>,
    /// settle order inside the current iteration
    order: Vec<u32>,
    heap: BinaryHeap<Reverse<(Cost, Cost, u32)>>,
    pub stats: Stats,
    pub iters: Vec<AraIter>,
    iter_expanded: u64,
    /// the path published at the end of the last iteration
    published: Vec<u32>,
    done: bool,
    started: Instant,
}

impl<G: Graph, H: Fn(u32) -> Cost> AraStar<G, H> {
    /// `schedule`: inflation factors in percent, normally decreasing and ending at 100.
    pub fn new(graph: G, source: u32, target: u32, h: H, schedule: Vec<u32>) -> Self {
        assert!(!schedule.is_empty() && schedule.iter().all(|&e| e >= 100));
        let n = graph.num_vertices();
        let mut s = AraStar {
            graph,
            h,
            source,
            target,
            schedule,
            iter: 0,
            g: vec![INF; n],
            parent: vec![NONE; n],
            closed: vec![false; n],
            open: vec![false; n],
            incons: vec![false; n],
            iter_count: vec![0; n],
            order: vec![NONE; n],
            heap: BinaryHeap::new(),
            stats: Stats { path_cost: INF, ..Default::default() },
            iters: Vec::new(),
            iter_expanded: 0,
            published: Vec::new(),
            done: false,
            started: Instant::now(),
        };
        s.g[source as usize] = 0;
        s.insert_open(source);
        s
    }

    pub fn eps_pct(&self) -> u32 {
        self.schedule[self.iter]
    }
    pub fn schedule(&self) -> &[u32] {
        &self.schedule
    }
    fn fval(&self, v: u32) -> Cost {
        let g = self.g[v as usize];
        if g >= INF {
            return INF;
        }
        let h = (self.h)(v);
        if h >= INF {
            return INF; // the heuristic proves the goal unreachable from here
        }
        g + h * self.eps_pct() as u64 / 100
    }
    fn insert_open(&mut self, v: u32) {
        self.open[v as usize] = true;
        let f = self.fval(v);
        self.heap.push(Reverse((f, INF - self.g[v as usize], v)));
        self.stats.pushed += 1;
        self.stats.max_queue = self.stats.max_queue.max(self.heap.len() as u64);
    }
    /// Smallest f in OPEN (drops stale heap entries); `INF` if OPEN is empty.
    fn min_open_f(&mut self) -> Cost {
        while let Some(&Reverse((f, _, v))) = self.heap.peek() {
            if self.open[v as usize] && self.fval(v) == f {
                return f;
            }
            self.heap.pop();
        }
        INF
    }

    pub fn finished(&self) -> bool {
        self.done
    }

    /// One expansion. Returns `false` at the end of an iteration (the solution of that iteration is
    /// then published; call again to start the next one) and when everything is finished.
    pub fn step(&mut self) -> bool {
        if self.done {
            return false;
        }
        let fgoal = self.fval(self.target);
        let top = self.min_open_f();
        if fgoal <= top {
            self.end_iteration();
            return false;
        }
        // top < fgoal, so OPEN is non-empty
        let Reverse((_, _, u)) = self.heap.pop().unwrap();
        self.open[u as usize] = false;
        self.closed[u as usize] = true;
        self.iter_count[u as usize] += 1;
        debug_assert!(self.iter_count[u as usize] == 1, "state expanded twice in one iteration");
        self.order[u as usize] = self.iter_expanded as u32;
        self.iter_expanded += 1;
        self.stats.expanded += 1;
        let gu = self.g[u as usize];
        let edges: Vec<_> = self.graph.out_edges(u).collect();
        for e in edges {
            self.stats.relaxed += 1;
            let nd = gu + e.cost;
            let v = e.to as usize;
            if nd < self.g[v] {
                self.g[v] = nd;
                self.parent[v] = u;
                if !self.closed[v] {
                    self.incons[v] = false;
                    self.insert_open(e.to);
                } else {
                    self.incons[v] = true;
                }
            }
        }
        true
    }

    /// Path along parent pointers from the start to `v` (cost never above `g(v)`).
    fn trace(&self, v: u32) -> Vec<u32> {
        if self.g[v as usize] >= INF {
            return Vec::new();
        }
        let mut p = vec![v];
        let mut x = v;
        while x != self.source {
            x = self.parent[x as usize];
            p.push(x);
        }
        p.reverse();
        p
    }

    fn path_cost_of(&self, p: &[u32]) -> Cost {
        p.windows(2).map(|w| self.graph.edge_cost(w[0], w[1]).expect("parent edge exists")).sum()
    }

    /// Publish the solution of the finished iteration and prepare the next one.
    fn end_iteration(&mut self) {
        let path = self.trace(self.target);
        let g_goal = self.g[self.target as usize];
        let eps = self.eps_pct();
        let mut bound_pct = None;
        if !path.is_empty() {
            // min over OPEN and INCONS of g + h (unweighted)
            let mut lo = INF;
            for v in 0..self.g.len() {
                if (self.open[v] || self.incons[v]) && self.g[v] < INF {
                    lo = lo.min(self.g[v].saturating_add((self.h)(v as u32)).min(INF));
                }
            }
            let ratio_pct = if lo == 0 || lo >= INF { eps as u64 } else { (g_goal * 100).div_ceil(lo).max(100) };
            bound_pct = Some(ratio_pct.min(eps as u64) as u32);
            self.stats.path_cost = self.path_cost_of(&path);
        }
        self.iters.push(AraIter { eps_pct: eps, expanded: self.iter_expanded, bound_pct, path_cost: self.stats.path_cost, g_goal });
        self.published = path;
        let unreachable = self.g[self.target as usize] >= INF; // OPEN ran dry without reaching it
        let last = self.iter + 1 >= self.schedule.len();
        if unreachable || last || bound_pct == Some(100) {
            self.done = true;
            self.stats.wall_time_us = self.started.elapsed().as_micros() as u64;
            return;
        }
        // next iteration: lower eps, move INCONS into OPEN, re-key OPEN, clear CLOSED
        self.iter += 1;
        self.heap.clear();
        for v in 0..self.g.len() {
            self.closed[v] = false;
            self.iter_count[v] = 0;
            self.order[v] = NONE;
            if self.incons[v] {
                self.incons[v] = false;
                self.open[v] = true;
            }
            if self.open[v] {
                let f = self.fval(v as u32);
                self.heap.push(Reverse((f, INF - self.g[v], v as u32)));
            }
        }
        self.stats.pushed += self.heap.len() as u64;
        self.stats.max_queue = self.stats.max_queue.max(self.heap.len() as u64);
        self.iter_expanded = 0;
    }

    pub fn run(&mut self) {
        while !self.done {
            self.step();
        }
    }

    /// Path published at the end of the last finished iteration.
    pub fn path(&self) -> Vec<u32> {
        self.published.clone()
    }
}

impl<G: Graph, H: Fn(u32) -> Cost> Search for AraStar<G, H> {
    fn step(&mut self) -> bool {
        AraStar::step(self)
    }
    fn finished(&self) -> bool {
        self.done
    }
    fn stats(&self) -> &Stats {
        &self.stats
    }
    fn path(&self) -> Vec<u32> {
        AraStar::path(self)
    }
    fn run(&mut self) {
        AraStar::run(self)
    }
    fn marks(&self, out: &mut Vec<Mark>) {
        out.clear();
        out.resize(self.g.len(), Mark::default());
        let total = self.iter_expanded.max(1) as f32;
        for (v, m) in out.iter_mut().enumerate() {
            if self.closed[v] {
                *m = Mark { kind: MarkKind::Closed, t: self.order[v] as f32 / total };
            } else if self.incons[v] {
                *m = Mark { kind: MarkKind::OpenBack, t: 0.0 };
            } else if self.open[v] {
                *m = Mark { kind: MarkKind::Open, t: 0.0 };
            }
        }
    }
    fn info(&self) -> Vec<String> {
        let mut v = vec![format!(
            "iteration {} of {}: eps {:.2}, {} expanded in it",
            self.iter + 1,
            self.schedule.len(),
            self.eps_pct() as f64 / 100.0,
            self.iter_expanded
        )];
        for (i, it) in self.iters.iter().enumerate() {
            let cost = if it.path_cost < INF { format!("{:.2}", it.path_cost as f64 / 100_000.0) } else { "-".into() };
            let b = it.bound_pct.map_or("-".into(), |b| format!("{:.3}", b as f64 / 100.0));
            v.push(format!("#{} eps {:.2}: {} expanded, path {}, bound {}", i + 1, it.eps_pct as f64 / 100.0, it.expanded, cost, b));
        }
        v
    }
}
