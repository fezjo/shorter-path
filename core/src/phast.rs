//! PHAST, RPHAST and CH bucket distance tables, on top of a contraction hierarchy.
//!
//! PHAST (one-to-all): an upward CH search from the source, then one linear sweep over all vertices
//! in descending rank order that relaxes the incoming downward edges: `d[v] = min(d[v], d[u] + w(u,v))`
//! for edges `(u,v)` with `rank(u) > rank(v)`. The same sweep structure on the reversed edges gives
//! all-to-one distances.
//!
//! RPHAST (one-to-many): first select the vertices that can matter for a target set (start from
//! the targets and repeatedly add the tails of incoming downward edges), then sweep only those.
//!
//! Buckets: for every target a backward upward search leaves `(target, d)` entries at the vertices it
//! settles; a forward upward search from each source scans the buckets of its settled vertices.
use crate::ch::{Ch, ChEdge};
use crate::graph::{Cost, INF};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::time::Instant;

/// Reusable scratch space for upward searches (only touched entries are reset).
pub struct UpScratch {
    dist: Vec<Cost>,
    touched: Vec<u32>,
}

impl UpScratch {
    pub fn new(n: usize) -> Self {
        UpScratch { dist: vec![INF; n], touched: Vec::new() }
    }

    /// Dijkstra over the given upward adjacency (`ch.up_out` forward, `ch.up_in` backward).
    /// Returns all settled vertices with their distances. Entries stay readable via `dist` until the
    /// next call.
    pub fn search(&mut self, adj: &[Vec<ChEdge>], s: u32) -> Vec<(u32, Cost)> {
        for &v in &self.touched {
            self.dist[v as usize] = INF;
        }
        self.touched.clear();
        let mut settled = Vec::new();
        let mut heap = BinaryHeap::new();
        self.dist[s as usize] = 0;
        self.touched.push(s);
        heap.push(Reverse((0, s)));
        while let Some(Reverse((d, v))) = heap.pop() {
            if d > self.dist[v as usize] {
                continue;
            }
            settled.push((v, d));
            for e in &adj[v as usize] {
                let nd = d + e.cost;
                if nd < self.dist[e.to as usize] {
                    if self.dist[e.to as usize] >= INF {
                        self.touched.push(e.to);
                    }
                    self.dist[e.to as usize] = nd;
                    heap.push(Reverse((nd, e.to)));
                }
            }
        }
        settled
    }
}

struct Sweep {
    /// by position (descending rank): edge range
    first: Vec<u32>,
    /// source position of each edge
    src: Vec<u32>,
    cost: Vec<Cost>,
}

pub struct Phast {
    n: usize,
    /// vertices by descending rank
    pub order: Vec<u32>,
    pos: Vec<u32>,
    fwd: Sweep,
    bwd: Sweep,
}

#[derive(Clone, Debug, Default)]
pub struct PhastStats {
    /// vertices settled by the upward search
    pub upward_settled: usize,
    pub upward_us: u64,
    pub sweep_us: u64,
}

impl Phast {
    pub fn new(ch: &Ch) -> Phast {
        let n = ch.n;
        let mut order = vec![0u32; n];
        let mut pos = vec![0u32; n];
        for (v, (&r, pv)) in ch.rank.iter().zip(pos.iter_mut()).enumerate() {
            let p = n - 1 - r as usize;
            order[p] = v as u32;
            *pv = p as u32;
        }
        let build = |adj: &Vec<Vec<ChEdge>>| {
            let mut s = Sweep { first: Vec::with_capacity(n + 1), src: Vec::new(), cost: Vec::new() };
            for &v in &order {
                s.first.push(s.src.len() as u32);
                for e in &adj[v as usize] {
                    s.src.push(pos[e.to as usize]);
                    s.cost.push(e.cost);
                }
            }
            s.first.push(s.src.len() as u32);
            s
        };
        // forward distances: edge u -> v with u higher is stored in up_in[v]
        let fwd = build(&ch.up_in);
        // backward distances: edge v -> w with w higher is stored in up_out[v]
        let bwd = build(&ch.up_out);
        Phast { n, order, pos, fwd, bwd }
    }

    pub fn memory_bytes(&self) -> usize {
        let one = |s: &Sweep| s.first.len() * 4 + s.src.len() * 4 + s.cost.len() * 8;
        one(&self.fwd) + one(&self.bwd) + self.order.len() * 8
    }

    /// Distances from `s` to every vertex (`INF` if unreachable).
    pub fn one_to_all(&self, ch: &Ch, s: u32) -> (Vec<Cost>, PhastStats) {
        self.run(ch, s, false)
    }

    /// Distances from every vertex to `t`.
    pub fn all_to_one(&self, ch: &Ch, t: u32) -> (Vec<Cost>, PhastStats) {
        self.run(ch, t, true)
    }

    fn run(&self, ch: &Ch, root: u32, backward: bool) -> (Vec<Cost>, PhastStats) {
        let (adj, sweep) = if backward { (&ch.up_in, &self.bwd) } else { (&ch.up_out, &self.fwd) };
        let t0 = Instant::now();
        let mut scratch = UpScratch::new(self.n);
        let settled = scratch.search(adj, root);
        let mut d = vec![INF; self.n]; // by position
        for &(v, dv) in &settled {
            d[self.pos[v as usize] as usize] = dv;
        }
        let upward_us = t0.elapsed().as_micros() as u64;
        let t1 = Instant::now();
        for i in 0..self.n {
            let mut best = d[i];
            for k in sweep.first[i] as usize..sweep.first[i + 1] as usize {
                let c = d[sweep.src[k] as usize] + sweep.cost[k];
                if c < best {
                    best = c;
                }
            }
            d[i] = best;
        }
        let mut out = vec![INF; self.n];
        for (i, &v) in self.order.iter().enumerate() {
            out[v as usize] = d[i];
        }
        let stats = PhastStats { upward_settled: settled.len(), upward_us, sweep_us: t1.elapsed().as_micros() as u64 };
        (out, stats)
    }

    /// RPHAST target selection for one-to-many queries (forward distances to `targets`).
    pub fn select(&self, ch: &Ch, targets: &[u32]) -> RphastTargets {
        let t0 = Instant::now();
        let mut mark = vec![false; self.n];
        let mut stack: Vec<u32> = Vec::new();
        for &t in targets {
            if !mark[t as usize] {
                mark[t as usize] = true;
                stack.push(t);
            }
        }
        while let Some(v) = stack.pop() {
            for e in &ch.up_in[v as usize] {
                if !mark[e.to as usize] {
                    mark[e.to as usize] = true;
                    stack.push(e.to);
                }
            }
        }
        let mut set: Vec<u32> = (0..self.n as u32).filter(|&v| mark[v as usize]).collect();
        set.sort_unstable_by_key(|&v| self.pos[v as usize]);
        let mut first = Vec::with_capacity(set.len() + 1);
        let (mut src, mut cost) = (Vec::new(), Vec::new());
        for &v in &set {
            first.push(src.len() as u32);
            for e in &ch.up_in[v as usize] {
                src.push(e.to);
                cost.push(e.cost);
            }
        }
        first.push(src.len() as u32);
        RphastTargets { targets: targets.to_vec(), set, first, src, cost, selection_us: t0.elapsed().as_micros() as u64 }
    }

    /// Distances from `s` to each of `sel.targets` (in order). `scratch` must come from
    /// `RphastScratch::new(n)`; it is left clean.
    pub fn rphast_query(&self, ch: &Ch, sel: &RphastTargets, s: u32, scratch: &mut RphastScratch) -> Vec<Cost> {
        let settled = scratch.up.search(&ch.up_out, s);
        let d = &mut scratch.d;
        for &(v, dv) in &settled {
            d[v as usize] = dv;
        }
        for (i, &v) in sel.set.iter().enumerate() {
            let mut best = d[v as usize];
            for k in sel.first[i] as usize..sel.first[i + 1] as usize {
                let c = d[sel.src[k] as usize] + sel.cost[k];
                if c < best {
                    best = c;
                }
            }
            d[v as usize] = best;
        }
        let out = sel.targets.iter().map(|&t| d[t as usize]).collect();
        for &v in &sel.set {
            d[v as usize] = INF;
        }
        for &(v, _) in &settled {
            d[v as usize] = INF;
        }
        out
    }
}

pub struct RphastScratch {
    up: UpScratch,
    d: Vec<Cost>,
}

impl RphastScratch {
    pub fn new(n: usize) -> Self {
        RphastScratch { up: UpScratch::new(n), d: vec![INF; n] }
    }
}

/// Result of RPHAST target selection.
pub struct RphastTargets {
    pub targets: Vec<u32>,
    /// the restricted vertex set, in descending rank order
    pub set: Vec<u32>,
    first: Vec<u32>,
    src: Vec<u32>,
    cost: Vec<Cost>,
    pub selection_us: u64,
}

/// Distance table with CH buckets; row-major `sources x targets`.
pub fn table_buckets(ch: &Ch, sources: &[u32], targets: &[u32]) -> Vec<Cost> {
    let mut buckets: Vec<Vec<(u32, Cost)>> = vec![Vec::new(); ch.n];
    let mut up = UpScratch::new(ch.n);
    for (ti, &t) in targets.iter().enumerate() {
        for (v, d) in up.search(&ch.up_in, t) {
            buckets[v as usize].push((ti as u32, d));
        }
    }
    let mut table = vec![INF; sources.len() * targets.len()];
    for (si, &s) in sources.iter().enumerate() {
        for (v, d) in up.search(&ch.up_out, s) {
            for &(ti, dt) in &buckets[v as usize] {
                let cell = &mut table[si * targets.len() + ti as usize];
                *cell = (*cell).min(d + dt);
            }
        }
    }
    table
}
