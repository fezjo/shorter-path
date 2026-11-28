//! Lifelong Planning A* (Koenig, Likhachev, Furcy 2004; Figure 2 of the D* Lite paper): A* that
//! keeps its search between runs and repairs it when edge costs change. The start is fixed (D* Lite
//! is the version that lets it move). `g(s)` is the distance from the start, `rhs(s)` the one-step
//! lookahead over the predecessors, keys are `[min(g, rhs) + h(s); min(g, rhs)]`.
//!
//! ```text
//! UpdateVertex(u): if u != start: rhs(u) = min over s' in Pred(u) of g(s') + c(s', u)
//!                  remove u from U; if g(u) != rhs(u): insert u with CalculateKey(u)
//! ComputeShortestPath: while U.TopKey < CalculateKey(goal) or rhs(goal) != g(goal):
//!     u = U.Pop(); if g(u) > rhs(u): g(u) = rhs(u); UpdateVertex(s) for s in Succ(u)
//!     else: g(u) = inf; UpdateVertex(s) for s in Succ(u) + [u]
//! edge (u, v) changes cost: UpdateVertex(v)
//! ```
//! Unlike the optimized D* Lite the loop is exactly this (no early stop on the start's key), so
//! `g(goal)` is final when it returns.
use crate::astar::Stats;
use crate::graph::{Cost, EdgeChange, Graph, INF};
use crate::grid::{diff_edges, Grid};
use crate::search::{Mark, MarkKind, Search};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

type Key = (Cost, Cost);

pub struct LpaStar<G: Graph> {
    graph: G,
    pub start: u32,
    pub goal: u32,
    pub g: Vec<Cost>,
    pub rhs: Vec<Cost>,
    key: Vec<Option<Key>>,
    heap: BinaryHeap<Reverse<(Cost, Cost, u32)>>,
    h: Box<dyn Fn(u32) -> Cost + Send>,
    /// cumulative counters; `expanded` counts the loop iterations of ComputeShortestPath
    pub stats: Stats,
    /// expansions of the last `compute`
    pub last_expanded: u64,
    /// vertices expanded by the last `compute`, in order (repeats included)
    pub order: Vec<u32>,
}

impl<G: Graph> LpaStar<G> {
    /// `h(s)`: admissible and consistent estimate of the distance from `s` to the goal.
    pub fn new(graph: G, start: u32, goal: u32, h: impl Fn(u32) -> Cost + Send + 'static) -> Self {
        let n = graph.num_vertices();
        let mut d = LpaStar {
            graph,
            start,
            goal,
            g: vec![INF; n],
            rhs: vec![INF; n],
            key: vec![None; n],
            heap: BinaryHeap::new(),
            h: Box::new(h),
            stats: Stats { path_cost: INF, ..Default::default() },
            last_expanded: 0,
            order: Vec::new(),
        };
        d.rhs[start as usize] = 0;
        let k = (d.h_(start), 0);
        d.key[start as usize] = Some(k);
        d.heap.push(Reverse((k.0, k.1, start)));
        d.stats.pushed += 1;
        d
    }

    fn h_(&self, s: u32) -> Cost {
        (self.h)(s)
    }
    pub fn graph(&self) -> &G {
        &self.graph
    }
    pub fn graph_mut(&mut self) -> &mut G {
        &mut self.graph
    }

    fn calc_key(&self, s: u32) -> Key {
        let m = self.g[s as usize].min(self.rhs[s as usize]);
        if m >= INF {
            (INF, INF)
        } else {
            (m + self.h_(s), m)
        }
    }

    fn update_vertex(&mut self, u: u32) {
        let ui = u as usize;
        if u != self.start {
            let mut best = INF;
            let preds: Vec<_> = self.graph.in_edges(u).collect();
            for e in preds {
                self.stats.relaxed += 1;
                best = best.min((self.g[e.to as usize] + e.cost).min(INF));
            }
            self.rhs[ui] = best;
        }
        if self.g[ui] != self.rhs[ui] {
            let k = self.calc_key(u);
            self.key[ui] = Some(k);
            self.heap.push(Reverse((k.0, k.1, u)));
            self.stats.pushed += 1;
            self.stats.max_queue = self.stats.max_queue.max(self.heap.len() as u64);
        } else {
            self.key[ui] = None;
        }
    }

    fn top(&mut self) -> Option<(Key, u32)> {
        while let Some(&Reverse((k1, k2, v))) = self.heap.peek() {
            if self.key[v as usize] == Some((k1, k2)) {
                return Some(((k1, k2), v));
            }
            self.heap.pop();
        }
        None
    }

    /// One iteration of the loop; `false` when `g(goal)` is final.
    pub fn step(&mut self) -> bool {
        let goal = self.goal as usize;
        let Some((k, u)) = self.top() else { return false };
        if !(k < self.calc_key(self.goal) || self.rhs[goal] != self.g[goal]) {
            return false;
        }
        let ui = u as usize;
        self.heap.pop();
        self.key[ui] = None;
        self.stats.expanded += 1;
        self.order.push(u);
        let succs: Vec<_> = self.graph.out_edges(u).collect();
        if self.g[ui] > self.rhs[ui] {
            self.g[ui] = self.rhs[ui];
            for e in succs {
                self.update_vertex(e.to);
            }
        } else {
            self.g[ui] = INF;
            for e in succs {
                self.update_vertex(e.to);
            }
            self.update_vertex(u);
        }
        true
    }

    pub fn compute(&mut self) {
        let before = self.stats.expanded;
        self.order.clear();
        while self.step() {}
        self.last_expanded = self.stats.expanded - before;
        self.stats.path_cost = self.g[self.goal as usize];
    }

    /// The edge costs of the (already modified) graph changed.
    pub fn update_edges(&mut self, changes: &[EdgeChange]) {
        for ch in changes {
            if ch.old != ch.new {
                self.update_vertex(ch.v);
            }
        }
    }

    pub fn distance(&self) -> Cost {
        self.g[self.goal as usize]
    }

    /// Shortest path start -> goal from the current `g` (empty if unreachable).
    pub fn path(&self) -> Vec<u32> {
        if self.g[self.goal as usize] >= INF {
            return Vec::new();
        }
        let mut p = vec![self.goal];
        let mut v = self.goal;
        while v != self.start && p.len() <= self.g.len() {
            let pred = self.graph.in_edges(v).filter(|e| self.g[e.to as usize] < INF && self.g[e.to as usize] + e.cost == self.g[v as usize]).map(|e| e.to).next();
            match pred {
                Some(u) => {
                    p.push(u);
                    v = u;
                }
                None => return Vec::new(),
            }
        }
        p.reverse();
        p
    }
}

/// LPA* on the terrain grid, kept across edits for the GUI.
pub struct GridLpa {
    pub lpa: LpaStar<Grid>,
    pub last: LpaBatch,
    /// repair expansions and from-scratch A* expansions summed over all edit batches
    pub total_lpa: u64,
    pub total_astar: u64,
}

#[derive(Clone, Default)]
pub struct LpaBatch {
    pub initial: bool,
    pub order: Vec<u32>,
    pub relaxed: u64,
    pub pushed: u64,
    pub edges_changed: usize,
    /// expansions of A* from scratch on the same map
    pub astar_expanded: u64,
    pub micros: u64,
}

impl GridLpa {
    pub fn new(grid: &Grid, start: u32, goal: u32) -> Self {
        let t = std::time::Instant::now();
        let mut lpa = LpaStar::new(grid.clone(), start, goal, grid.heuristic_owned(goal));
        lpa.compute();
        let micros = t.elapsed().as_micros() as u64;
        let astar_expanded = crate::astar::astar(grid, start, goal, grid.heuristic_to(goal)).stats.expanded;
        let last = LpaBatch { initial: true, order: lpa.order.clone(), relaxed: lpa.stats.relaxed, pushed: lpa.stats.pushed, astar_expanded, micros, ..Default::default() };
        GridLpa { lpa, last, total_lpa: 0, total_astar: 0 }
    }

    pub fn grid(&self) -> &Grid {
        self.lpa.graph()
    }

    pub fn sync(&mut self, new: &Grid) -> bool {
        let old = self.lpa.graph();
        let toggled = old.corner_cutting != new.corner_cutting;
        let changed: Vec<u32> = if toggled { (0..new.cells.len() as u32).collect() } else { (0..new.cells.len() as u32).filter(|&v| new.cells[v as usize] != old.cells[v as usize]).collect() };
        if changed.is_empty() && !toggled {
            return false;
        }
        let diff = diff_edges(old, new, &changed);
        let s0 = self.lpa.stats.clone();
        *self.lpa.graph_mut() = new.clone();
        let t = std::time::Instant::now();
        self.lpa.update_edges(&diff);
        self.lpa.compute();
        let micros = t.elapsed().as_micros() as u64;
        let astar_expanded = crate::astar::astar(new, self.lpa.start, self.lpa.goal, new.heuristic_to(self.lpa.goal)).stats.expanded;
        self.total_lpa += self.lpa.last_expanded;
        self.total_astar += astar_expanded;
        self.last = LpaBatch { initial: false, order: self.lpa.order.clone(), relaxed: self.lpa.stats.relaxed - s0.relaxed, pushed: self.lpa.stats.pushed - s0.pushed, edges_changed: diff.len(), astar_expanded, micros };
        true
    }

    pub fn replay(&self) -> LpaReplay {
        let b = &self.last;
        let mut info = Vec::new();
        if b.initial {
            info.push(format!("first search: {} expansions (A* from scratch: {}; LPA* is the same work plus bookkeeping)", b.order.len(), b.astar_expanded));
        } else {
            info.push(format!("repair: {} directed edges changed, {} expansions; A* from scratch on the new map: {}", b.edges_changed, b.order.len(), b.astar_expanded));
            info.push(format!("since the first search: LPA* {} against A* reruns {}", self.total_lpa, self.total_astar));
        }
        info.push("the start is fixed: if it moved, LPA* would have to start over (that is what D* Lite fixes)".to_string());
        LpaReplay {
            n: self.lpa.g.len(),
            order: b.order.clone(),
            g: self.lpa.g.clone(),
            path: self.lpa.path(),
            pos: 0,
            stats: Stats { path_cost: INF, ..Default::default() },
            full: Stats { expanded: b.order.len() as u64, relaxed: b.relaxed, pushed: b.pushed, wall_time_us: b.micros, path_cost: self.lpa.distance(), ..Default::default() },
            info,
            done: false,
        }
    }
}

pub struct LpaReplay {
    n: usize,
    order: Vec<u32>,
    g: Vec<Cost>,
    path: Vec<u32>,
    pos: usize,
    stats: Stats,
    full: Stats,
    info: Vec<String>,
    done: bool,
}

impl Search for LpaReplay {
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
        if self.done {
            self.path.clone()
        } else {
            Vec::new()
        }
    }
    fn marks(&self, out: &mut Vec<Mark>) {
        out.clear();
        out.resize(self.n, Mark::default());
        let total = self.order.len().max(1) as f32;
        for (i, &v) in self.order[..self.pos].iter().enumerate() {
            out[v as usize] = Mark { kind: MarkKind::Closed, t: i as f32 / total };
        }
    }
    fn info(&self) -> Vec<String> {
        self.info.clone()
    }
    fn field(&self) -> Option<Vec<f32>> {
        Some(self.g.iter().map(|&d| if d >= INF { f32::NAN } else { d as f32 }).collect())
    }
}
