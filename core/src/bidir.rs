//! Bidirectional Dijkstra. The backward search runs on in-edges.
//! Stopping rule: stop when top_f + top_b >= mu (best s-t length seen so far), NOT at the first
//! meeting vertex. A queue top that is stale is discarded before it is read.
use crate::astar::Stats;
use crate::graph::{Cost, Graph, INF};
use crate::scratch::ScratchVec;
use crate::search::{Mark, MarkKind, Search};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::time::Instant;

const NONE: u32 = u32::MAX;

struct Side {
    g: ScratchVec<Cost>,
    parent: ScratchVec<u32>,
    closed: ScratchVec<bool>,
    order: ScratchVec<u32>,
    heap: BinaryHeap<Reverse<(Cost, u32)>>,
}

impl Side {
    fn new(n: usize, root: u32) -> Self {
        let mut s = Side {
            g: ScratchVec::new(n, INF),
            parent: ScratchVec::new(n, NONE),
            closed: ScratchVec::new(n, false),
            order: ScratchVec::new(n, NONE),
            heap: BinaryHeap::new(),
        };
        s.g[root as usize] = 0;
        s.heap.push(Reverse((0, root)));
        s
    }
    /// Smallest live key, discarding stale entries.
    fn top(&mut self) -> Option<Cost> {
        while let Some(&Reverse((d, v))) = self.heap.peek() {
            if self.closed[v as usize] || d > self.g[v as usize] {
                self.heap.pop();
            } else {
                return Some(d);
            }
        }
        None
    }
}

pub struct BiDijkstra<G: Graph> {
    graph: G,
    pub source: u32,
    pub target: u32,
    f: Side,
    b: Side,
    /// best s-t length found so far
    pub mu: Cost,
    /// edge `meet.0 -> meet.1` realising `mu` (for a source == target query both are the vertex)
    meet: (u32, u32),
    pub stats: Stats,
    done: bool,
    expanded_total: u32,
    started: Instant,
}

impl<G: Graph> BiDijkstra<G> {
    pub fn new(graph: G, source: u32, target: u32) -> Self {
        let n = graph.num_vertices();
        let mut s = BiDijkstra {
            graph,
            source,
            target,
            f: Side::new(n, source),
            b: Side::new(n, target),
            mu: INF,
            meet: (NONE, NONE),
            stats: Stats { path_cost: INF, pushed: 2, max_queue: 2, ..Default::default() },
            done: false,
            expanded_total: 0,
            started: Instant::now(),
        };
        if source == target {
            s.mu = 0;
            s.meet = (source, source);
            s.done = true;
            s.stats.path_cost = 0;
        }
        s
    }

    fn finish(&mut self) {
        self.done = true;
        if self.mu < INF {
            self.stats.path_cost = self.mu;
        }
        self.stats.wall_time_us = self.started.elapsed().as_micros() as u64;
    }

    /// Expand the smallest vertex of one side. `forward` selects the side.
    fn expand(&mut self, forward: bool) {
        let (side, other) = if forward { (&mut self.f, &self.b) } else { (&mut self.b, &self.f) };
        let Reverse((d, u)) = side.heap.pop().expect("top() guaranteed a live entry");
        side.closed[u as usize] = true;
        side.order[u as usize] = self.expanded_total;
        self.expanded_total += 1;
        self.stats.expanded += 1;
        let mut pushes = Vec::new();
        let edges: Vec<_> = if forward { self.graph.out_edges(u).collect() } else { self.graph.in_edges(u).collect() };
        for e in edges {
            self.stats.relaxed += 1;
            let nd = d + e.cost;
            if nd < side.g[e.to as usize] {
                side.g[e.to as usize] = nd;
                side.parent[e.to as usize] = u;
                side.closed[e.to as usize] = false;
                pushes.push((nd, e.to));
            }
            let og = other.g[e.to as usize];
            if og < INF && d + e.cost + og < self.mu {
                self.mu = d + e.cost + og;
                self.meet = if forward { (u, e.to) } else { (e.to, u) };
            }
        }
        for p in pushes {
            side.heap.push(Reverse(p));
            self.stats.pushed += 1;
        }
        let q = (self.f.heap.len() + self.b.heap.len()) as u64;
        self.stats.max_queue = self.stats.max_queue.max(q);
    }

    pub fn step(&mut self) -> bool {
        if self.done {
            return false;
        }
        let tf = self.f.top();
        let tb = self.b.top();
        let (Some(tf), Some(tb)) = (tf, tb) else {
            self.finish(); // one side exhausted: mu is final
            return false;
        };
        if tf + tb >= self.mu {
            self.finish();
            return false;
        }
        // expand the side with the smaller key (balances the two searches)
        self.expand(tf <= tb);
        true
    }

    pub fn path(&self) -> Vec<u32> {
        if self.mu >= INF {
            return Vec::new();
        }
        let (a, b) = self.meet;
        let mut p = Vec::new();
        let mut v = a;
        while v != NONE {
            p.push(v);
            v = self.f.parent[v as usize];
        }
        p.reverse();
        if a != b {
            let mut v = b;
            while v != NONE {
                p.push(v);
                v = self.b.parent[v as usize];
            }
        }
        p
    }
}

impl<G: Graph> Search for BiDijkstra<G> {
    fn step(&mut self) -> bool {
        BiDijkstra::step(self)
    }
    fn finished(&self) -> bool {
        self.done
    }
    fn stats(&self) -> &Stats {
        &self.stats
    }
    fn path(&self) -> Vec<u32> {
        BiDijkstra::path(self)
    }
    fn marks(&self, out: &mut Vec<Mark>) {
        out.clear();
        out.resize(self.f.g.len(), Mark::default());
        let total = self.expanded_total.max(1) as f32;
        for (v, m) in out.iter_mut().enumerate() {
            if self.f.closed[v] {
                *m = Mark { kind: MarkKind::Closed, t: self.f.order[v] as f32 / total };
            } else if self.b.closed[v] {
                *m = Mark { kind: MarkKind::ClosedBack, t: self.b.order[v] as f32 / total };
            } else if self.f.g[v] < INF {
                *m = Mark { kind: MarkKind::Open, t: 0.0 };
            } else if self.b.g[v] < INF {
                *m = Mark { kind: MarkKind::OpenBack, t: 0.0 };
            }
        }
    }
}

pub fn bidirectional<G: Graph>(graph: G, s: u32, t: u32) -> crate::astar::PathResult {
    let mut b = BiDijkstra::new(graph, s, t);
    b.run_all();
    let path = b.path();
    let cost = (b.mu < INF).then_some(b.mu);
    crate::astar::PathResult { cost, path, stats: b.stats }
}

impl<G: Graph> BiDijkstra<G> {
    pub fn run_all(&mut self) {
        while BiDijkstra::step(self) {}
    }
}
