//! Ramalingam-Reps style dynamic single-source shortest paths: distances from a fixed source to
//! *all* vertices, repaired after a batch of edge-cost changes.
//!
//! Same machinery as LPA* (and D* Lite) without a goal or heuristic. `rhs(v)` is the best
//! one-step lookahead over in-edges; a vertex whose `g` is too large is lowered, one whose `g` is
//! too small is first set to infinity and then re-derived. The queue is ordered by
//! `min(g, rhs)`, so every vertex is expanded at most twice per batch.
//!
//! The cost measure of the paper is `||delta||`: the number of vertices whose distance changed plus
//! their incident edges; `last_delta` reports it after each repair.
use crate::astar::Stats;
use crate::graph::{Cost, EdgeChange, Graph, INF};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub struct DynSssp<G: Graph> {
    graph: G,
    pub source: u32,
    pub g: Vec<Cost>,
    rhs: Vec<Cost>,
    key: Vec<Option<Cost>>,
    heap: BinaryHeap<Reverse<(Cost, u32)>>,
    /// cumulative counters (`expanded` counts overconsistent and underconsistent expansions)
    pub stats: Stats,
    /// per-batch: g value at the start of the batch of every vertex touched, to count changes
    touched: Vec<(u32, Cost)>,
    stamp: Vec<u32>,
    batch: u32,
    /// vertices whose distance differs from before the last repair
    pub last_changed: usize,
    /// `||delta||` of the last repair: changed vertices plus their incident edges
    pub last_delta: usize,
    /// expansions of the last repair
    pub last_expanded: u64,
    /// vertices expanded by the last repair (or the initial build), in order, repeats included
    pub order: Vec<u32>,
}

impl<G: Graph> DynSssp<G> {
    pub fn new(graph: G, source: u32) -> Self {
        let n = graph.num_vertices();
        let mut d = DynSssp {
            graph,
            source,
            g: vec![INF; n],
            rhs: vec![INF; n],
            key: vec![None; n],
            heap: BinaryHeap::new(),
            stats: Stats { path_cost: INF, ..Default::default() },
            touched: Vec::new(),
            stamp: vec![0; n],
            batch: 1,
            last_changed: 0,
            last_delta: 0,
            last_expanded: 0,
            order: Vec::new(),
        };
        d.rhs[source as usize] = 0;
        d.key[source as usize] = Some(0);
        d.heap.push(Reverse((0, source)));
        d.run();
        d
    }

    pub fn graph(&self) -> &G {
        &self.graph
    }
    pub fn graph_mut(&mut self) -> &mut G {
        &mut self.graph
    }

    fn update(&mut self, v: u32) {
        let vi = v as usize;
        if self.g[vi] != self.rhs[vi] {
            let k = self.g[vi].min(self.rhs[vi]);
            self.key[vi] = Some(k);
            self.heap.push(Reverse((k, v)));
            self.stats.pushed += 1;
            self.stats.max_queue = self.stats.max_queue.max(self.heap.len() as u64);
        } else {
            self.key[vi] = None;
        }
    }

    fn min_pred(&mut self, v: u32) -> Cost {
        let mut best = INF;
        let preds: Vec<_> = self.graph.in_edges(v).collect();
        for e in preds {
            self.stats.relaxed += 1;
            best = best.min((e.cost + self.g[e.to as usize]).min(INF));
        }
        best
    }

    fn touch(&mut self, v: u32) {
        if self.stamp[v as usize] != self.batch {
            self.stamp[v as usize] = self.batch;
            self.touched.push((v, self.g[v as usize]));
        }
    }

    fn pop(&mut self) -> Option<(Cost, u32)> {
        while let Some(&Reverse((k, v))) = self.heap.peek() {
            self.heap.pop();
            if self.key[v as usize] == Some(k) {
                return Some((k, v));
            }
        }
        None
    }

    /// Process the queue until it is empty.
    fn run(&mut self) {
        let before = self.stats.expanded;
        while let Some((_, u)) = self.pop() {
            let ui = u as usize;
            self.stats.expanded += 1;
            self.order.push(u);
            self.key[ui] = None;
            self.touch(u);
            let succs: Vec<_> = self.graph.out_edges(u).collect();
            if self.g[ui] > self.rhs[ui] {
                self.g[ui] = self.rhs[ui];
                for e in succs {
                    self.stats.relaxed += 1;
                    let si = e.to as usize;
                    if e.to != self.source {
                        self.rhs[si] = self.rhs[si].min(e.cost + self.g[ui]);
                    }
                    self.update(e.to);
                }
            } else {
                let g_old = self.g[ui];
                self.g[ui] = INF;
                for e in succs {
                    self.stats.relaxed += 1;
                    let si = e.to as usize;
                    if self.rhs[si] == e.cost + g_old && e.to != self.source {
                        self.rhs[si] = self.min_pred(e.to);
                    }
                    self.update(e.to);
                }
                if u != self.source {
                    self.rhs[ui] = self.min_pred(u);
                }
                self.update(u);
            }
        }
        self.last_expanded = self.stats.expanded - before;
    }

    /// Edge costs of the (already modified) graph changed: repair all distances.
    pub fn update_edges(&mut self, changes: &[EdgeChange]) {
        self.batch += 1;
        self.touched.clear();
        self.order.clear();
        for ch in changes {
            if ch.old == ch.new {
                continue;
            }
            let (u, v) = (ch.u, ch.v);
            if v != self.source {
                if ch.old > ch.new {
                    let c = ch.new + self.g[u as usize];
                    let r = &mut self.rhs[v as usize];
                    *r = (*r).min(c);
                } else if self.rhs[v as usize] == ch.old + self.g[u as usize] {
                    self.rhs[v as usize] = self.min_pred(v);
                }
            }
            self.update(v);
        }
        self.run();
        let mut changed = 0;
        let mut delta = 0;
        for &(v, old) in &self.touched {
            if self.g[v as usize] != old {
                changed += 1;
                delta += 1 + self.graph.out_edges(v).count() + self.graph.in_edges(v).count();
            }
        }
        self.last_changed = changed;
        self.last_delta = delta;
    }

    pub fn dist(&self, v: u32) -> Cost {
        self.g[v as usize]
    }
}
