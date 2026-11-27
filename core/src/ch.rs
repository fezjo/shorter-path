//! Contraction Hierarchies (Geisberger et al., WEA 2008) for directed graphs.
//!
//! * Contraction: vertices are contracted in order of a lazily updated priority
//!   (edge difference and number of already contracted neighbours). For each
//!   predecessor `u` and successor `w` of the contracted vertex `v`, a shortcut `u -> w` is added
//!   unless a witness path of at most the same cost exists that avoids `v`. Witness searches are
//!   limited by a settled-vertex count and a hop count; when the limit hits, the shortcut is added
//!   anyway (more edges, never wrong answers).
//! * Edges to higher-ranked vertices are recorded at contraction time: `up_out[v]` (edges `v -> w`,
//!   used by the forward search) and `up_in[v]` (edges `u -> v` stored at `v`, used by the backward
//!   search, which therefore also climbs).
//! * Query: bidirectional upward Dijkstra with optional stall-on-demand; shortcuts are unpacked
//!   through their stored middle vertices.
//!
//! Simplification versus the paper: the hop limit is a fixed parameter, not raised adaptively as
//! the remaining graph gets denser.
use crate::astar::Stats;
use crate::graph::{Cost, Graph, INF};
use crate::scratch::ScratchVec;
use crate::search::{Mark, MarkKind, Search};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;
use std::time::Instant;

const NONE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
pub struct ChEdge {
    pub to: u32,
    pub cost: Cost,
    /// contracted vertex this shortcut bypasses, `NONE` for an original edge
    pub mid: u32,
}

#[derive(Clone, Debug)]
pub struct ChParams {
    /// witness search gives up after settling this many vertices
    pub settle_limit: usize,
    /// witness search ignores paths with more edges than this
    pub hop_limit: usize,
    /// weight of (shortcuts added - edges removed) in the priority
    pub edge_diff_weight: f64,
    /// weight of the number of already contracted neighbours in the priority
    pub contracted_neighbors_weight: f64,
}

impl Default for ChParams {
    fn default() -> Self {
        ChParams { settle_limit: 200, hop_limit: 8, edge_diff_weight: 190.0, contracted_neighbors_weight: 120.0 }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ChBuildStats {
    pub vertices: usize,
    /// edges of the input graph
    pub original_edges: usize,
    pub shortcuts: usize,
    /// edges in the upward graphs (originals that are kept + shortcuts)
    pub upward_edges: usize,
    pub contraction_ms: f64,
    pub witness_searches: u64,
    pub max_up_degree: usize,
}

pub struct Ch {
    pub n: usize,
    /// contraction order: 0 = contracted first
    pub rank: Vec<u32>,
    pub up_out: Vec<Vec<ChEdge>>,
    pub up_in: Vec<Vec<ChEdge>>,
    /// every shortcut ever created as (tail, head, middle), for drawing (some were later
    /// replaced by a cheaper edge for the same pair)
    pub shortcuts: Vec<(u32, u32, u32)>,
    pub build: ChBuildStats,
    pub params: ChParams,
}

type Adj = Vec<Vec<ChEdge>>;

struct Builder {
    out: Adj,
    inn: Adj,
    // witness search scratch
    dist: Vec<Cost>,
    hops: Vec<u32>,
    stamp: Vec<u32>,
    cur: u32,
    witness_searches: u64,
}

impl Builder {
    /// Add `u -> w` (cost, mid), keeping only the cheapest parallel edge. Returns whether added.
    fn add_edge(&mut self, u: u32, w: u32, cost: Cost, mid: u32) -> bool {
        if let Some(e) = self.out[u as usize].iter_mut().find(|e| e.to == w) {
            if e.cost <= cost {
                return false;
            }
            e.cost = cost;
            e.mid = mid;
            let r = self.inn[w as usize].iter_mut().find(|e| e.to == u).unwrap();
            r.cost = cost;
            r.mid = mid;
            return true;
        }
        self.out[u as usize].push(ChEdge { to: w, cost, mid });
        self.inn[w as usize].push(ChEdge { to: u, cost, mid });
        true
    }

    /// Shortcuts needed to contract `v` now: (u, w, cost).
    fn shortcuts_for(&mut self, v: u32, p: &ChParams) -> Vec<(u32, u32, Cost)> {
        let mut res = Vec::new();
        let outs: Vec<ChEdge> = self.out[v as usize].clone();
        let ins: Vec<ChEdge> = self.inn[v as usize].clone();
        for iu in &ins {
            let u = iu.to;
            let max_target = outs.iter().filter(|o| o.to != u).map(|o| iu.cost + o.cost).max();
            let Some(bound) = max_target else { continue };
            self.witness(u, v, bound, p);
            for ow in outs.iter().filter(|o| o.to != u) {
                let c = iu.cost + ow.cost;
                let w = ow.to as usize;
                let d = if self.stamp[w] == self.cur { self.dist[w] } else { INF };
                if d > c {
                    res.push((u, ow.to, c));
                }
            }
        }
        res
    }

    /// Dijkstra from `u` avoiding `v`, bounded by `bound`, settle and hop limits.
    /// Leaves tentative distances in `dist` (valid upper bounds, hence valid witnesses).
    fn witness(&mut self, u: u32, v: u32, bound: Cost, p: &ChParams) {
        self.witness_searches += 1;
        self.cur += 1;
        let cur = self.cur;
        let mut heap = BinaryHeap::new();
        self.stamp[u as usize] = cur;
        self.dist[u as usize] = 0;
        self.hops[u as usize] = 0;
        heap.push(Reverse((0, u)));
        let mut settled = 0;
        while let Some(Reverse((d, x))) = heap.pop() {
            if d > self.dist[x as usize] {
                continue;
            }
            if d > bound || settled >= p.settle_limit {
                break;
            }
            settled += 1;
            let hx = self.hops[x as usize];
            if hx as usize >= p.hop_limit {
                continue;
            }
            for e in &self.out[x as usize] {
                if e.to == v {
                    continue;
                }
                let nd = d + e.cost;
                let t = e.to as usize;
                if nd <= bound && (self.stamp[t] != cur || nd < self.dist[t]) {
                    self.stamp[t] = cur;
                    self.dist[t] = nd;
                    self.hops[t] = hx + 1;
                    heap.push(Reverse((nd, e.to)));
                }
            }
        }
    }

    fn priority(&mut self, v: u32, deleted_nb: u32, p: &ChParams) -> f64 {
        let sc = self.shortcuts_for(v, p).len() as f64;
        let removed = (self.out[v as usize].len() + self.inn[v as usize].len()) as f64;
        p.edge_diff_weight * (sc - removed) + p.contracted_neighbors_weight * deleted_nb as f64
    }
}

impl Ch {
    pub fn build<G: Graph>(graph: &G, params: ChParams) -> Ch {
        Self::build_with_progress(graph, params, |_, _| {})
    }

    /// `progress(contracted, total)` is called after every contraction.
    pub fn build_with_progress<G: Graph>(graph: &G, params: ChParams, mut progress: impl FnMut(usize, usize)) -> Ch {
        let t0 = Instant::now();
        let n = graph.num_vertices();
        let mut b = Builder {
            out: vec![Vec::new(); n],
            inn: vec![Vec::new(); n],
            dist: vec![INF; n],
            hops: vec![0; n],
            stamp: vec![0; n],
            cur: 0,
            witness_searches: 0,
        };
        let mut original_edges = 0;
        for u in 0..n as u32 {
            for e in graph.out_edges(u) {
                if e.to != u {
                    original_edges += 1;
                    b.add_edge(u, e.to, e.cost, NONE);
                }
            }
        }
        let mut deleted_nb = vec![0u32; n];
        let mut rank = vec![NONE; n];
        let mut up_out: Adj = vec![Vec::new(); n];
        let mut up_in: Adj = vec![Vec::new(); n];
        let mut shortcuts = Vec::new();
        let mut version = vec![0u32; n];
        let mut pq: BinaryHeap<Reverse<(i64, u32, u32)>> = BinaryHeap::new(); // (priority*1000, vertex, version)
        let key = |x: f64| (x * 1000.0) as i64;
        for v in 0..n as u32 {
            let pr = b.priority(v, 0, &params);
            pq.push(Reverse((key(pr), v, 0)));
        }
        let mut next_rank = 0u32;
        while let Some(Reverse((_, v, ver))) = pq.pop() {
            if rank[v as usize] != NONE || ver != version[v as usize] {
                continue;
            }
            // lazy update: recompute, and if it is no longer the minimum put it back
            let pr = key(b.priority(v, deleted_nb[v as usize], &params));
            if let Some(&Reverse((top, _, _))) = pq.peek() {
                if pr > top {
                    version[v as usize] += 1;
                    pq.push(Reverse((pr, v, version[v as usize])));
                    continue;
                }
            }
            // contract v
            let sc = b.shortcuts_for(v, &params);
            // record edges to (still uncontracted, hence higher-ranked) neighbours
            up_out[v as usize] = b.out[v as usize].clone();
            up_in[v as usize] = b.inn[v as usize].clone();
            rank[v as usize] = next_rank;
            next_rank += 1;
            let nbs: Vec<u32> = b.out[v as usize].iter().chain(b.inn[v as usize].iter()).map(|e| e.to).collect();
            for &x in &nbs {
                b.out[x as usize].retain(|e| e.to != v);
                b.inn[x as usize].retain(|e| e.to != v);
            }
            b.out[v as usize].clear();
            b.inn[v as usize].clear();
            for (u, w, c) in sc {
                if b.add_edge(u, w, c, v) {
                    shortcuts.push((u, w, v));
                }
            }
            let mut seen = nbs;
            seen.sort_unstable();
            seen.dedup();
            for x in seen {
                deleted_nb[x as usize] += 1;
                version[x as usize] += 1;
                let pr = b.priority(x, deleted_nb[x as usize], &params);
                pq.push(Reverse((key(pr), x, version[x as usize])));
            }
            progress(next_rank as usize, n);
        }
        // Every edge of the final hierarchy is stored exactly once: at the lower-ranked endpoint,
        // in `up_out` (if that endpoint is the tail) or `up_in` (if it is the head).
        let all = || up_out.iter().chain(up_in.iter()).flatten();
        let upward_edges = all().count();
        let shortcut_edges = all().filter(|e| e.mid != NONE).count();
        let max_up_degree = up_out.iter().chain(up_in.iter()).map(|v| v.len()).max().unwrap_or(0);
        let build = ChBuildStats {
            vertices: n,
            original_edges,
            shortcuts: shortcut_edges,
            upward_edges,
            contraction_ms: t0.elapsed().as_secs_f64() * 1000.0,
            witness_searches: b.witness_searches,
            max_up_degree,
        };
        Ch { n, rank, up_out, up_in, shortcuts, build, params }
    }

    pub fn memory_bytes(&self) -> usize {
        let e = std::mem::size_of::<ChEdge>();
        (self.up_out.iter().chain(self.up_in.iter()).map(|v| v.len()).sum::<usize>()) * e + self.rank.len() * 4
    }

    fn find_edge(list: &[ChEdge], to: u32) -> Option<ChEdge> {
        list.iter().find(|e| e.to == to).copied()
    }

    /// Append the original-edge path of the (possibly shortcut) edge `u -> w` to `out`
    /// (excluding `u`).
    fn unpack(&self, u: u32, w: u32, mid: u32, out: &mut Vec<u32>) {
        if mid == NONE {
            out.push(w);
            return;
        }
        let a = Self::find_edge(&self.up_in[mid as usize], u).expect("shortcut half u->mid");
        let b = Self::find_edge(&self.up_out[mid as usize], w).expect("shortcut half mid->w");
        self.unpack(u, mid, a.mid, out);
        self.unpack(mid, w, b.mid, out);
    }
}

struct Side {
    dist: ScratchVec<Cost>,
    parent: ScratchVec<u32>,
    /// middle of the edge (parent -> v) in this side's orientation
    pmid: ScratchVec<u32>,
    closed: ScratchVec<bool>,
    stalled: ScratchVec<bool>,
    order: ScratchVec<u32>,
    heap: BinaryHeap<Reverse<(Cost, u32)>>,
}

impl Side {
    fn new(n: usize, root: u32) -> Self {
        let mut s = Side {
            dist: ScratchVec::new(n, INF),
            parent: ScratchVec::new(n, NONE),
            pmid: ScratchVec::new(n, NONE),
            closed: ScratchVec::new(n, false),
            stalled: ScratchVec::new(n, false),
            order: ScratchVec::new(n, NONE),
            heap: BinaryHeap::new(),
        };
        s.dist[root as usize] = 0;
        s.heap.push(Reverse((0, root)));
        s
    }
    fn top(&mut self) -> Option<Cost> {
        while let Some(&Reverse((d, v))) = self.heap.peek() {
            if self.closed[v as usize] || d > self.dist[v as usize] {
                self.heap.pop();
            } else {
                return Some(d);
            }
        }
        None
    }
}

/// Stepping CH query. One step settles one vertex of one direction.
pub struct ChSearch {
    ch: Arc<Ch>,
    pub source: u32,
    pub target: u32,
    pub stall_on_demand: bool,
    f: Side,
    b: Side,
    mu: Cost,
    meet: u32,
    pub stats: Stats,
    /// settled vertices that were stalled (not relaxed)
    pub stalled: u64,
    done: bool,
    total: u32,
    path: Vec<u32>,
    started: Instant,
}

impl ChSearch {
    pub fn new(ch: Arc<Ch>, source: u32, target: u32, stall_on_demand: bool) -> Self {
        let n = ch.n;
        let mut s = ChSearch {
            ch,
            source,
            target,
            stall_on_demand,
            f: Side::new(n, source),
            b: Side::new(n, target),
            mu: INF,
            meet: NONE,
            stats: Stats { path_cost: INF, pushed: 2, max_queue: 2, ..Default::default() },
            stalled: 0,
            done: false,
            total: 0,
            path: Vec::new(),
            started: Instant::now(),
        };
        if source == target {
            s.mu = 0;
            s.meet = source;
        }
        s
    }

    fn finish(&mut self) {
        self.done = true;
        self.stats.wall_time_us = self.started.elapsed().as_micros() as u64;
        if self.mu < INF {
            self.stats.path_cost = self.mu;
            self.path = self.unpack_path();
        }
    }

    fn unpack_path(&self) -> Vec<u32> {
        let ch = &*self.ch;
        // forward half: source ... meet (edges climb from source)
        let mut chain = vec![self.meet];
        let mut v = self.meet;
        while self.f.parent[v as usize] != NONE {
            v = self.f.parent[v as usize];
            chain.push(v);
        }
        chain.reverse();
        let mut path = vec![chain[0]];
        for w in chain.windows(2) {
            ch.unpack(w[0], w[1], self.f.pmid[w[1] as usize], &mut path);
        }
        // backward half: meet ... target; the backward search stored edges (x -> parent)
        let mut v = self.meet;
        while self.b.parent[v as usize] != NONE {
            let p = self.b.parent[v as usize];
            ch.unpack(v, p, self.b.pmid[v as usize], &mut path);
            v = p;
        }
        path
    }

    pub fn step(&mut self) -> bool {
        if self.done {
            return false;
        }
        let tf = self.f.top().filter(|&d| d < self.mu);
        let tb = self.b.top().filter(|&d| d < self.mu);
        let forward = match (tf, tb) {
            (None, None) => {
                self.finish();
                return false;
            }
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (Some(a), Some(b)) => a <= b,
        };
        self.settle(forward);
        true
    }

    fn settle(&mut self, forward: bool) {
        let ch = Arc::clone(&self.ch);
        let (side, other) = if forward { (&mut self.f, &self.b) } else { (&mut self.b, &self.f) };
        let Reverse((d, v)) = side.heap.pop().unwrap();
        side.closed[v as usize] = true;
        side.order[v as usize] = self.total;
        self.total += 1;
        self.stats.expanded += 1;
        // candidate meeting point
        let od = other.dist[v as usize];
        if od < INF && d + od < self.mu {
            self.mu = d + od;
            self.meet = v;
        }
        // stall-on-demand: a higher-ranked neighbour offers a shorter way to v
        if self.stall_on_demand {
            let back = if forward { &ch.up_in[v as usize] } else { &ch.up_out[v as usize] };
            for e in back {
                let dw = side.dist[e.to as usize];
                if dw < INF && dw + e.cost < d {
                    side.stalled[v as usize] = true;
                    self.stalled += 1;
                    return;
                }
            }
        }
        let edges = if forward { &ch.up_out[v as usize] } else { &ch.up_in[v as usize] };
        for e in edges {
            self.stats.relaxed += 1;
            let nd = d + e.cost;
            let t = e.to as usize;
            if nd < side.dist[t] {
                side.dist[t] = nd;
                side.parent[t] = v;
                side.pmid[t] = e.mid;
                side.closed[t] = false;
                side.stalled[t] = false;
                side.heap.push(Reverse((nd, e.to)));
                self.stats.pushed += 1;
            }
        }
        let q = (self.f.heap.len() + self.b.heap.len()) as u64;
        self.stats.max_queue = self.stats.max_queue.max(q);
    }

    pub fn path(&self) -> Vec<u32> {
        self.path.clone()
    }
}

impl Search for ChSearch {
    fn step(&mut self) -> bool {
        ChSearch::step(self)
    }
    fn finished(&self) -> bool {
        self.done
    }
    fn stats(&self) -> &Stats {
        &self.stats
    }
    fn path(&self) -> Vec<u32> {
        ChSearch::path(self)
    }
    fn marks(&self, out: &mut Vec<Mark>) {
        out.clear();
        out.resize(self.ch.n, Mark::default());
        let total = self.total.max(1) as f32;
        for (v, m) in out.iter_mut().enumerate() {
            if self.f.closed[v] {
                *m = Mark { kind: MarkKind::Closed, t: self.f.order[v] as f32 / total };
            } else if self.b.closed[v] {
                *m = Mark { kind: MarkKind::ClosedBack, t: self.b.order[v] as f32 / total };
            } else if self.f.dist[v] < INF {
                *m = Mark { kind: MarkKind::Open, t: 0.0 };
            } else if self.b.dist[v] < INF {
                *m = Mark { kind: MarkKind::OpenBack, t: 0.0 };
            }
        }
    }
}

pub fn ch_query(ch: &Arc<Ch>, s: u32, t: u32, stall: bool) -> crate::astar::PathResult {
    let mut q = ChSearch::new(Arc::clone(ch), s, t, stall);
    while q.step() {}
    let cost = (q.stats.path_cost < INF).then_some(q.stats.path_cost);
    crate::astar::PathResult { cost, path: q.path(), stats: q.stats }
}
