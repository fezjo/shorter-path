//! D* Lite, the optimized version of Figure 4 (Koenig and Likhachev, AAAI 2002).
//!
//! The search runs backward from the goal: `g(s)` estimates the distance from `s` to the goal and
//! `h(s_start, s)` estimates the distance from the robot to `s`. The priority queue is a binary
//! heap with lazy deletion (`key[v]` holds the live key of a queued vertex).
//!
//! Usage: modify the owned graph with `graph_mut()`, describe the directed edges whose cost
//! changed (`grid::diff_edges` does this for grids), call `update_edges`, then
//! `compute_shortest_path`. Move the robot with `move_to`.
//!
//! Interpretation note: in the underconsistent branch the paper loops over `Pred(u) + [u]` using
//! `c(s,u)`, which is undefined for `s = u`; for `u` itself we always recompute `rhs(u)` from its
//! successors (cheap, and never wrong).
use crate::astar::Stats;
use crate::graph::{Cost, EdgeChange, Graph, INF};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

type Key = (Cost, Cost);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VState {
    /// g = rhs = infinity: never reached
    Unseen,
    Consistent,
    /// g > rhs
    Over,
    /// g < rhs
    Under,
}

pub struct DStarLite<G: Graph> {
    graph: G,
    pub start: u32,
    pub goal: u32,
    last: u32,
    km: Cost,
    pub g: Vec<Cost>,
    pub rhs: Vec<Cost>,
    key: Vec<Option<Key>>,
    heap: BinaryHeap<Reverse<(Cost, Cost, u32)>>,
    h: Box<dyn Fn(u32, u32) -> Cost + Send>,
    /// cumulative counters; `expanded` counts vertex expansions in ComputeShortestPath
    pub stats: Stats,
    /// stale-key re-insertions (not counted as expansions)
    pub reprioritized: u64,
    /// per-vertex: id of the batch in which it was last expanded (0 = never)
    pub expanded_in: Vec<u32>,
    /// current batch id (incremented by every `update_edges`)
    pub batch: u32,
    /// expansions since the last `update_edges` (or construction)
    pub batch_expanded: u64,
}

impl<G: Graph> DStarLite<G> {
    /// `h(a, b)`: admissible, consistent estimate of the distance from `a` to `b`
    /// (and `h(a,c) <= h(a,b) + h(b,c)`).
    pub fn new(graph: G, start: u32, goal: u32, h: impl Fn(u32, u32) -> Cost + Send + 'static) -> Self {
        let n = graph.num_vertices();
        let mut d = DStarLite {
            graph,
            start,
            goal,
            last: start,
            km: 0,
            g: vec![INF; n],
            rhs: vec![INF; n],
            key: vec![None; n],
            heap: BinaryHeap::new(),
            h: Box::new(h),
            stats: Stats { path_cost: INF, ..Default::default() },
            reprioritized: 0,
            expanded_in: vec![0; n],
            batch: 1,
            batch_expanded: 0,
        };
        d.rhs[goal as usize] = 0;
        let k = (d.h_(start, goal), 0);
        d.key[goal as usize] = Some(k);
        d.heap.push(Reverse((k.0, k.1, goal)));
        d.stats.pushed += 1;
        d
    }

    fn h_(&self, a: u32, b: u32) -> Cost {
        (self.h)(a, b)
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
            (m + self.h_(self.start, s) + self.km, m)
        }
    }

    fn update_vertex(&mut self, u: u32) {
        let ui = u as usize;
        if self.g[ui] != self.rhs[ui] {
            let k = self.calc_key(u);
            self.key[ui] = Some(k);
            self.heap.push(Reverse((k.0, k.1, u)));
            self.stats.pushed += 1;
            self.stats.max_queue = self.stats.max_queue.max(self.heap.len() as u64);
        } else {
            self.key[ui] = None; // lazy removal
        }
    }

    /// Smallest live (key, vertex), discarding stale heap entries.
    fn top(&mut self) -> Option<(Key, u32)> {
        while let Some(&Reverse((k1, k2, v))) = self.heap.peek() {
            if self.key[v as usize] == Some((k1, k2)) {
                return Some(((k1, k2), v));
            }
            self.heap.pop();
        }
        None
    }

    fn min_succ(&mut self, s: u32) -> Cost {
        let mut best = INF;
        for e in self.graph.out_edges(s) {
            self.stats.relaxed += 1;
            best = best.min((e.cost + self.g[e.to as usize]).min(INF));
        }
        best
    }

    /// One iteration of the ComputeShortestPath loop. Returns `false` when the loop condition
    /// no longer holds (the shortest path to the start is final).
    pub fn step(&mut self) -> bool {
        let Some((k_old, u)) = self.top() else { return false };
        let s = self.start as usize;
        if !(k_old < self.calc_key(self.start) || self.rhs[s] > self.g[s]) {
            return false;
        }
        let ui = u as usize;
        let k_new = self.calc_key(u);
        if k_old < k_new {
            // stale key: put back with the fresh key
            self.key[ui] = Some(k_new);
            self.heap.push(Reverse((k_new.0, k_new.1, u)));
            self.stats.pushed += 1;
            self.reprioritized += 1;
            return true;
        }
        self.stats.expanded += 1;
        self.batch_expanded += 1;
        self.expanded_in[ui] = self.batch;
        let preds: Vec<_> = self.graph.in_edges(u).collect();
        if self.g[ui] > self.rhs[ui] {
            // overconsistent
            self.g[ui] = self.rhs[ui];
            self.key[ui] = None;
            for e in preds {
                self.stats.relaxed += 1;
                let si = e.to as usize;
                if e.to != self.goal {
                    self.rhs[si] = self.rhs[si].min(e.cost + self.g[ui]);
                }
                self.update_vertex(e.to);
            }
        } else {
            // underconsistent
            let g_old = self.g[ui];
            self.g[ui] = INF;
            for e in preds {
                self.stats.relaxed += 1;
                let si = e.to as usize;
                if self.rhs[si] == e.cost + g_old && e.to != self.goal {
                    self.rhs[si] = self.min_succ(e.to);
                }
                self.update_vertex(e.to);
            }
            if u != self.goal {
                self.rhs[ui] = self.min_succ(u);
            }
            self.update_vertex(u);
        }
        true
    }

    pub fn compute_shortest_path(&mut self) {
        while self.step() {}
        self.stats.path_cost = self.start_distance();
    }

    /// Distance from the robot to the goal after `compute_shortest_path`. This is `rhs(s_start)`:
    /// the optimized algorithm stops as soon as the start's key is minimal, which can be before
    /// `g(s_start)` itself is set (the robot only needs `g` of its successors, line 34).
    pub fn start_distance(&self) -> Cost {
        self.rhs[self.start as usize].min(self.g[self.start as usize])
    }

    /// Edge costs of the (already modified) graph changed. Does not run the search.
    pub fn update_edges(&mut self, changes: &[EdgeChange]) {
        self.batch += 1;
        self.batch_expanded = 0;
        if changes.is_empty() {
            return;
        }
        self.km += self.h_(self.last, self.start);
        self.last = self.start;
        for ch in changes {
            let (u, v) = (ch.u, ch.v);
            if ch.old == ch.new {
                continue;
            }
            if ch.old > ch.new {
                if u != self.goal {
                    let c = ch.new + self.g[v as usize];
                    let r = &mut self.rhs[u as usize];
                    *r = (*r).min(c);
                }
            } else if self.rhs[u as usize] == ch.old + self.g[v as usize] && u != self.goal {
                self.rhs[u as usize] = self.min_succ(u);
            }
            self.update_vertex(u);
        }
    }

    /// The robot's next cell: argmin over successors of c + g. `None` if at the goal or no path.
    pub fn next_step(&self) -> Option<u32> {
        if self.start == self.goal || self.rhs[self.start as usize] >= INF {
            return None;
        }
        self.graph
            .out_edges(self.start)
            .filter(|e| self.g[e.to as usize] < INF)
            .min_by_key(|e| e.cost + self.g[e.to as usize])
            .map(|e| e.to)
    }

    /// Move the robot (the caller scans for changes afterwards, then `update_edges`).
    pub fn move_to(&mut self, v: u32) {
        self.start = v;
    }

    pub fn state(&self, v: u32) -> VState {
        let (g, r) = (self.g[v as usize], self.rhs[v as usize]);
        if g >= INF && r >= INF {
            VState::Unseen
        } else if g == r {
            VState::Consistent
        } else if g > r {
            VState::Over
        } else {
            VState::Under
        }
    }

    /// Follow the current greedy policy from the robot to the goal (for drawing).
    /// Stops after `max_len` vertices or when no step exists.
    pub fn plan(&self, max_len: usize) -> Vec<u32> {
        let mut p = vec![self.start];
        let mut v = self.start;
        while v != self.goal && p.len() < max_len {
            let next = self
                .graph
                .out_edges(v)
                .filter(|e| self.g[e.to as usize] < INF)
                .min_by_key(|e| e.cost + self.g[e.to as usize])
                .map(|e| e.to);
            match next {
                Some(n) if self.g[n as usize] < self.g[v as usize] => {
                    p.push(n);
                    v = n;
                }
                _ => break,
            }
        }
        p
    }
}
