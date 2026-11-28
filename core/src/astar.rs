//! Dijkstra and A* (one engine; Dijkstra is A* with h = 0), with a step interface and counters.
use crate::graph::{Cost, Graph, INF};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::time::Instant;
use crate::scratch::ScratchVec;
use crate::search::{Mark, MarkKind, Search};

/// Counters shared by every algorithm.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub expanded: u64,
    pub relaxed: u64,
    pub pushed: u64,
    pub max_queue: u64,
    /// `INF` until a path is found
    pub path_cost: Cost,
    pub wall_time_us: u64,
}

#[derive(Clone, Debug)]
pub struct PathResult {
    pub cost: Option<Cost>,
    /// vertices from source to target; empty if unreachable
    pub path: Vec<u32>,
    pub stats: Stats,
}

/// Step-by-step A*. Queue key: smallest f first, among equal f the *larger* g.
/// Stale heap entries are skipped without counting as expansions.
/// The heuristic must be consistent for `expanded` to equal the settled count; an inconsistent
/// one is still handled correctly (vertices are re-opened).
pub struct AStar<G: Graph, H: Fn(u32) -> Cost> {
    graph: G,
    h: H,
    pub source: u32,
    pub target: u32,
    pub g: ScratchVec<Cost>,
    pub parent: ScratchVec<u32>,
    pub closed: ScratchVec<bool>,
    /// settle order index per vertex (u32::MAX = never), for gradient colouring
    pub order: ScratchVec<u32>,
    heap: BinaryHeap<Reverse<(Cost, Cost, u32)>>, // (f, INF - g, v)
    pub stats: Stats,
    /// Among equal f prefer larger g (default true). Off only for demonstrating tie effects.
    pub prefer_larger_g: bool,
    done: bool,
    started: Instant,
}

const NONE: u32 = u32::MAX;

impl<G: Graph, H: Fn(u32) -> Cost> AStar<G, H> {
    /// `G` may be owned (`Arc<Grid>`, for the GUI) or a reference (`&Grid`).
    pub fn new(graph: G, source: u32, target: u32, h: H) -> Self {
        let n = graph.num_vertices();
        let mut s = AStar {
            graph,
            h,
            source,
            target,
            g: ScratchVec::new(n, INF),
            parent: ScratchVec::new(n, NONE),
            closed: ScratchVec::new(n, false),
            order: ScratchVec::new(n, NONE),
            heap: BinaryHeap::new(),
            stats: Stats { path_cost: INF, ..Default::default() },
            prefer_larger_g: true,
            done: false,
            started: Instant::now(),
        };
        s.g[source as usize] = 0;
        s.push(source);
        s
    }

    fn push(&mut self, v: u32) {
        let g = self.g[v as usize];
        let f = g + (self.h)(v);
        let tie = if self.prefer_larger_g { INF - g } else { 0 };
        self.heap.push(Reverse((f, tie, v)));
        self.stats.pushed += 1;
        self.stats.max_queue = self.stats.max_queue.max(self.heap.len() as u64);
    }

    pub fn finished(&self) -> bool {
        self.done
    }

    /// One expansion. Returns `false` when the search is finished (the call that expands the
    /// target, or finds the queue empty, returns `false`; later calls do nothing).
    pub fn step(&mut self) -> bool {
        if self.done {
            return false;
        }
        loop {
            let Some(Reverse((f, _, u))) = self.heap.pop() else {
                self.finish();
                return false;
            };
            let gu = self.g[u as usize];
            if self.closed[u as usize] || f != gu + (self.h)(u) {
                continue; // stale entry (already settled, or g improved since this push)
            }
            self.closed[u as usize] = true;
            self.order[u as usize] = self.stats.expanded as u32;
            self.stats.expanded += 1;
            if u == self.target {
                self.stats.path_cost = gu;
                self.finish();
                return false;
            }
            let mut improved = Vec::new();
            for e in self.graph.out_edges(u) {
                self.stats.relaxed += 1;
                let nd = gu + e.cost;
                if nd < self.g[e.to as usize] {
                    self.g[e.to as usize] = nd;
                    self.parent[e.to as usize] = u;
                    self.closed[e.to as usize] = false;
                    improved.push(e.to);
                }
            }
            for v in improved {
                self.push(v);
            }
            return true;
        }
    }

    fn finish(&mut self) {
        self.done = true;
        self.stats.wall_time_us = self.started.elapsed().as_micros() as u64;
    }

    pub fn run(&mut self) {
        while self.step() {}
    }

    /// Path to the target if it was reached.
    pub fn path(&self) -> Vec<u32> {
        if self.stats.path_cost >= INF {
            return Vec::new();
        }
        let mut p = vec![self.target];
        let mut v = self.target;
        while v != self.source {
            v = self.parent[v as usize];
            p.push(v);
        }
        p.reverse();
        p
    }

    pub fn into_result(self) -> PathResult {
        let path = self.path();
        let cost = (self.stats.path_cost < INF).then_some(self.stats.path_cost);
        PathResult { cost, path, stats: self.stats }
    }
}

pub fn dijkstra<G: Graph>(graph: &G, s: u32, t: u32) -> PathResult {
    let mut a = AStar::new(graph, s, t, |_| 0);
    a.run();
    a.into_result()
}

pub fn astar<G: Graph, H: Fn(u32) -> Cost>(graph: &G, s: u32, t: u32, h: H) -> PathResult {
    let mut a = AStar::new(graph, s, t, h);
    a.run();
    a.into_result()
}

/// Full single-source distances (forward over out-edges, or `reverse` over in-edges).
/// Used by tests, ALT preprocessing and PHAST verification.
pub fn sssp<G: Graph>(graph: &G, s: u32, reverse: bool) -> Vec<Cost> {
    let mut d = vec![INF; graph.num_vertices()];
    let mut heap = BinaryHeap::new();
    d[s as usize] = 0;
    heap.push(Reverse((0, s)));
    while let Some(Reverse((du, u))) = heap.pop() {
        if du > d[u as usize] {
            continue;
        }
        let mut relax = |e: crate::graph::Edge| {
            let nd = du + e.cost;
            if nd < d[e.to as usize] {
                d[e.to as usize] = nd;
                heap.push(Reverse((nd, e.to)));
            }
        };
        if reverse {
            graph.in_edges(u).for_each(&mut relax);
        } else {
            graph.out_edges(u).for_each(&mut relax);
        }
    }
    d
}

/// Check that `path` is a legal walk from `s` to `t` whose summed edge costs equal `cost`.
pub fn validate_path<G: Graph>(graph: &G, path: &[u32], s: u32, t: u32, cost: Cost) -> Result<(), String> {
    if path.first() != Some(&s) || path.last() != Some(&t) {
        return Err("path endpoints wrong".into());
    }
    let mut sum = 0;
    for w in path.windows(2) {
        match graph.edge_cost(w[0], w[1]) {
            Some(c) => sum += c,
            None => return Err(format!("illegal step {} -> {}", w[0], w[1])),
        }
    }
    if sum != cost {
        return Err(format!("path sums to {sum}, reported {cost}"));
    }
    Ok(())
}

/// Debug helper: every reduced cost `c(u,v) + h(v) - h(u)` is non-negative towards `goal`.
/// Returns the first violating edge.
pub fn check_consistency<G: Graph>(graph: &G, goal: u32, h: impl Fn(u32) -> Cost) -> Result<(), (u32, u32)> {
    for u in 0..graph.num_vertices() as u32 {
        for e in graph.out_edges(u) {
            if h(u) > e.cost + h(e.to) {
                return Err((u, e.to));
            }
        }
    }
    if h(goal) != 0 {
        return Err((goal, goal));
    }
    Ok(())
}

impl<G: Graph, H: Fn(u32) -> Cost> Search for AStar<G, H> {
    fn step(&mut self) -> bool {
        AStar::step(self)
    }
    fn finished(&self) -> bool {
        self.done
    }
    fn stats(&self) -> &Stats {
        &self.stats
    }
    fn path(&self) -> Vec<u32> {
        AStar::path(self)
    }
    fn marks(&self, out: &mut Vec<Mark>) {
        out.clear();
        out.resize(self.g.len(), Mark::default());
        let total = self.stats.expanded.max(1) as f32;
        for (v, m) in out.iter_mut().enumerate() {
            if self.closed[v] {
                *m = Mark { kind: MarkKind::Closed, t: self.order[v] as f32 / total };
            } else if self.g[v] < INF {
                *m = Mark { kind: MarkKind::Open, t: 0.0 };
            }
        }
    }
}
