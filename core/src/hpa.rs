//! HPA* (Botea, Mueller, Schaeffer 2004), one abstraction level, on the terrain grid.
//!
//! The map is cut into `b x b` clusters. For every border between two adjacent clusters, each
//! maximal obstacle-free run of symmetric tile pairs is an *entrance*; entrances narrower than
//! `WIDE` (6) get one transition in the middle, wider ones two, at the ends (paper, section 3.1).
//! A transition is a pair of adjacent cells (one per cluster): two abstract nodes joined by an
//! *inter-edge* with the original grid cost. Nodes of one cluster are joined by *intra-edges* whose
//! cost is the optimal path inside the cluster. A query inserts start and goal (an in-cluster
//! Dijkstra from each, joined to every node of its cluster), plans on the abstract graph with A*,
//! and refines every abstract edge back into cells with an in-cluster A*.
//!
//! Deviations from the paper: terrain costs (inter-edges cost the real grid edge, not 1);
//! 8-way movement, where diagonal border crossings that are not next to an orthogonal entrance
//! become single-edge transitions of their own (otherwise reachable goals could be missed when
//! corner cutting is on); no path smoothing and no further hierarchy levels.
use crate::astar::{astar, Stats};
use crate::graph::{Cost, Graph, INF};
use crate::grid::{Grid, WALL};
use crate::search::{Mark, MarkKind, Search};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::time::Instant;

/// Entrances of at least this width get two transitions (at the ends), narrower ones one (middle).
pub const WIDE: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AbsEdge {
    pub to: u32,
    pub cost: Cost,
    /// joins two clusters (original grid edge) instead of two nodes of one cluster
    pub inter: bool,
}

#[derive(Clone, Debug, Default)]
pub struct HpaStats {
    pub build_us: u64,
    pub nodes: usize,
    pub inter_edges: usize,
    pub intra_edges: usize,
    /// in-cluster Dijkstra runs performed while building
    pub searches: u64,
    pub clusters: usize,
}

#[derive(Clone, Debug, Default)]
pub struct UpdateStats {
    pub clusters_recomputed: usize,
    pub clusters_total: usize,
    pub borders_recomputed: usize,
    pub update_us: u64,
    /// the whole structure was rebuilt (size or corner-cutting changed)
    pub full: bool,
}

#[derive(Clone)]
pub struct Hpa {
    pub grid: Grid,
    pub b: usize,
    pub cw: usize,
    pub ch: usize,
    /// per border: transition pairs `(cell in the first cluster, cell in the second)`.
    /// Borders `0..(cw-1)*ch` are horizontal (cluster (cx,cy) | (cx+1,cy)), the rest vertical.
    pub border_pairs: Vec<Vec<(u32, u32)>>,
    /// abstract nodes per cluster (sorted cell ids)
    pub nodes: Vec<Vec<u32>>,
    /// abstract adjacency indexed by cell id (empty for non-nodes)
    pub adj: Vec<Vec<AbsEdge>>,
    pub stats: HpaStats,
}

type Rect = (usize, usize, usize, usize); // x0, y0, x1, y1 (exclusive)

impl Hpa {
    pub fn cluster_of(&self, cell: u32) -> usize {
        let (x, y) = self.grid.xy(cell);
        (y / self.b) * self.cw + x / self.b
    }
    pub fn rect(&self, c: usize) -> Rect {
        let (cx, cy) = (c % self.cw, c / self.cw);
        (cx * self.b, cy * self.b, ((cx + 1) * self.b).min(self.grid.w), ((cy + 1) * self.b).min(self.grid.h))
    }
    fn n_h_borders(&self) -> usize {
        (self.cw.saturating_sub(1)) * self.ch
    }
    /// (first, second) clusters of a border.
    fn border_clusters(&self, bi: usize) -> (usize, usize) {
        let nh = self.n_h_borders();
        if bi < nh {
            let (cx, cy) = (bi % (self.cw - 1), bi / (self.cw - 1));
            (cy * self.cw + cx, cy * self.cw + cx + 1)
        } else {
            let k = bi - nh;
            let (cx, cy) = (k % self.cw, k / self.cw);
            (cy * self.cw + cx, (cy + 1) * self.cw + cx)
        }
    }
    /// Borders that touch cluster `c`.
    fn borders_of(&self, c: usize) -> Vec<usize> {
        let (cx, cy) = (c % self.cw, c / self.cw);
        let nh = self.n_h_borders();
        let mut v = Vec::new();
        if cx > 0 {
            v.push(cy * (self.cw - 1) + cx - 1);
        }
        if cx + 1 < self.cw {
            v.push(cy * (self.cw - 1) + cx);
        }
        if cy > 0 {
            v.push(nh + (cy - 1) * self.cw + cx);
        }
        if cy + 1 < self.ch {
            v.push(nh + cy * self.cw + cx);
        }
        v
    }

    /// Transition pairs of one border from the current grid.
    fn compute_border(&self, bi: usize) -> Vec<(u32, u32)> {
        let g = &self.grid;
        let nh = self.n_h_borders();
        let horizontal = bi < nh;
        let (c1, c2) = self.border_clusters(bi);
        let (r1, _) = (self.rect(c1), self.rect(c2));
        // line cells: (cell in c1, cell in c2) for k along the border
        let pair_at = |k: usize| -> (u32, u32) {
            if horizontal {
                let (x, y) = (r1.2 - 1, r1.1 + k);
                (g.id(x, y), g.id(x + 1, y))
            } else {
                let (x, y) = (r1.0 + k, r1.3 - 1);
                (g.id(x, y), g.id(x, y + 1))
            }
        };
        let len = if horizontal { r1.3 - r1.1 } else { r1.2 - r1.0 };
        let open: Vec<bool> = (0..len)
            .map(|k| {
                let (a, b) = pair_at(k);
                g.terrain(a) != WALL && g.terrain(b) != WALL
            })
            .collect();
        let mut out: Vec<(u32, u32)> = Vec::new();
        let mut k = 0;
        while k < len {
            if !open[k] {
                k += 1;
                continue;
            }
            let start = k;
            while k < len && open[k] {
                k += 1;
            }
            let width = k - start;
            if width < WIDE {
                out.push(pair_at(start + width / 2));
            } else {
                out.push(pair_at(start));
                out.push(pair_at(k - 1));
            }
        }
        // diagonal crossings not covered by an orthogonal entrance (needs corner cutting)
        if g.corner_cutting {
            for k in 0..len {
                for dk in [-1i64, 1] {
                    let k2 = k as i64 + dk;
                    if k2 < 0 || k2 as usize >= len {
                        continue;
                    }
                    let (a, _) = pair_at(k);
                    let (_, b) = pair_at(k2 as usize);
                    if !open[k] && !open[k2 as usize] && g.edge_between(a, b).is_some() {
                        out.push((a, b));
                    }
                }
            }
        }
        out
    }

    /// In-cluster Dijkstra over the cells of `rect`. Returns (distance by local index, parent cell).
    /// `events` collects expansions for the animation.
    fn local_dijkstra(grid: &Grid, rect: Rect, src: u32, mut on_expand: impl FnMut(u32, u32, u32, u32)) -> (Vec<Cost>, Vec<u32>) {
        let (bw, bh) = (rect.2 - rect.0, rect.3 - rect.1);
        let idx = |c: u32| {
            let (x, y) = grid.xy(c);
            (y - rect.1) * bw + (x - rect.0)
        };
        let inside = |c: u32| {
            let (x, y) = grid.xy(c);
            x >= rect.0 && x < rect.2 && y >= rect.1 && y < rect.3
        };
        let mut dist = vec![INF; bw * bh];
        let mut par = vec![u32::MAX; bw * bh];
        let mut heap = BinaryHeap::new();
        dist[idx(src)] = 0;
        heap.push(Reverse((0u64, src)));
        while let Some(Reverse((d, u))) = heap.pop() {
            if d > dist[idx(u)] {
                continue;
            }
            let (mut relaxed, mut pushed) = (0, 0);
            for e in grid.out_edges(u) {
                if !inside(e.to) {
                    continue;
                }
                relaxed += 1;
                let nd = d + e.cost;
                if nd < dist[idx(e.to)] {
                    dist[idx(e.to)] = nd;
                    par[idx(e.to)] = u;
                    heap.push(Reverse((nd, e.to)));
                    pushed += 1;
                }
            }
            on_expand(u, relaxed, pushed, heap.len() as u32);
        }
        (dist, par)
    }

    fn rebuild_cluster_nodes(&mut self, c: usize) {
        let mut v: Vec<u32> = Vec::new();
        for bi in self.borders_of(c) {
            let (c1, _) = self.border_clusters(bi);
            for &(a, b) in &self.border_pairs[bi] {
                v.push(if c1 == c { a } else { b });
            }
        }
        v.sort_unstable();
        v.dedup();
        self.nodes[c] = v;
    }

    fn add_inter_edges(&mut self, bi: usize, only: &dyn Fn(usize) -> bool) {
        let (c1, c2) = self.border_clusters(bi);
        let pairs = self.border_pairs[bi].clone();
        for (a, b) in pairs {
            let cost = self.grid.edge_between(a, b).expect("transition pair must be an edge");
            if only(c1) {
                self.adj[a as usize].push(AbsEdge { to: b, cost, inter: true });
            }
            if only(c2) {
                self.adj[b as usize].push(AbsEdge { to: a, cost, inter: true });
            }
        }
    }

    fn compute_intra(&mut self, c: usize) -> u64 {
        let rect = self.rect(c);
        let nodes = self.nodes[c].clone();
        let (bw, _) = (rect.2 - rect.0, rect.3 - rect.1);
        let mut searches = 0;
        for &n in &nodes {
            searches += 1;
            let (dist, _) = Self::local_dijkstra(&self.grid, rect, n, |_, _, _, _| {});
            for &m in &nodes {
                if m == n {
                    continue;
                }
                let (x, y) = self.grid.xy(m);
                let d = dist[(y - rect.1) * bw + (x - rect.0)];
                if d < INF {
                    self.adj[n as usize].push(AbsEdge { to: m, cost: d, inter: false });
                }
            }
        }
        searches
    }

    fn recount(&mut self) {
        let mut st = HpaStats { clusters: self.cw * self.ch, build_us: self.stats.build_us, searches: self.stats.searches, ..Default::default() };
        for c in 0..self.cw * self.ch {
            st.nodes += self.nodes[c].len();
        }
        for list in &self.adj {
            for e in list {
                if e.inter {
                    st.inter_edges += 1;
                } else {
                    st.intra_edges += 1;
                }
            }
        }
        self.stats = st;
    }

    pub fn build(grid: &Grid, b: usize) -> Hpa {
        assert!(b >= 2);
        let t0 = Instant::now();
        let (cw, ch) = (grid.w.div_ceil(b), grid.h.div_ceil(b));
        let nb = cw.saturating_sub(1) * ch + cw * ch.saturating_sub(1);
        let mut h = Hpa { grid: grid.clone(), b, cw, ch, border_pairs: vec![Vec::new(); nb], nodes: vec![Vec::new(); cw * ch], adj: vec![Vec::new(); grid.w * grid.h], stats: HpaStats::default() };
        for bi in 0..nb {
            h.border_pairs[bi] = h.compute_border(bi);
        }
        for c in 0..cw * ch {
            h.rebuild_cluster_nodes(c);
        }
        for bi in 0..nb {
            h.add_inter_edges(bi, &|_| true);
        }
        let mut searches = 0;
        for c in 0..cw * ch {
            searches += h.compute_intra(c);
        }
        h.stats.searches = searches;
        h.stats.build_us = t0.elapsed().as_micros() as u64;
        h.recount();
        h
    }

    /// Adopt `new` (same size, same `b`), recomputing only what the changed cells can affect:
    /// the entrances of borders a changed cell lies on, and the intra-edges of the clusters that
    /// contain a changed cell or touch such a border. Toggling corner cutting or resizing rebuilds.
    pub fn update(&mut self, new: &Grid) -> UpdateStats {
        let t0 = Instant::now();
        let total = self.cw * self.ch;
        if new.w != self.grid.w || new.h != self.grid.h || new.corner_cutting != self.grid.corner_cutting {
            *self = Hpa::build(new, self.b);
            return UpdateStats { clusters_recomputed: total, clusters_total: total, borders_recomputed: self.border_pairs.len(), update_us: t0.elapsed().as_micros() as u64, full: true };
        }
        let changed: Vec<u32> = (0..new.cells.len() as u32).filter(|&v| new.cells[v as usize] != self.grid.cells[v as usize]).collect();
        self.grid = new.clone();
        let nh = self.n_h_borders();
        let mut dirty_borders: Vec<usize> = Vec::new();
        let mut dirty: Vec<bool> = vec![false; total];
        for &cell in &changed {
            let (x, y) = new.xy(cell);
            let (cx, cy) = (x / self.b, y / self.b);
            dirty[cy * self.cw + cx] = true;
            let (lx, ly) = (x % self.b, y % self.b);
            let last_x = x == new.w - 1 || lx == self.b - 1;
            let last_y = y == new.h - 1 || ly == self.b - 1;
            if lx == self.b - 1 && cx + 1 < self.cw {
                dirty_borders.push(cy * (self.cw - 1) + cx);
            }
            if lx == 0 && cx > 0 {
                dirty_borders.push(cy * (self.cw - 1) + cx - 1);
            }
            if ly == self.b - 1 && cy + 1 < self.ch {
                dirty_borders.push(nh + cy * self.cw + cx);
            }
            if ly == 0 && cy > 0 {
                dirty_borders.push(nh + (cy - 1) * self.cw + cx);
            }
            let _ = (last_x, last_y);
        }
        dirty_borders.sort_unstable();
        dirty_borders.dedup();
        for &bi in &dirty_borders {
            let (c1, c2) = self.border_clusters(bi);
            dirty[c1] = true;
            dirty[c2] = true;
            self.border_pairs[bi] = self.compute_border(bi);
        }
        let dset: Vec<usize> = (0..total).filter(|&c| dirty[c]).collect();
        for &c in &dset {
            for &n in &self.nodes[c].clone() {
                self.adj[n as usize].clear();
            }
        }
        for &c in &dset {
            self.rebuild_cluster_nodes(c);
        }
        let mut touched: Vec<usize> = dset.iter().flat_map(|&c| self.borders_of(c)).collect();
        touched.sort_unstable();
        touched.dedup();
        for bi in touched {
            self.add_inter_edges(bi, &|c| dirty[c]);
        }
        let mut searches = 0;
        for &c in &dset {
            searches += self.compute_intra(c);
        }
        self.stats.searches = searches;
        self.recount();
        UpdateStats { clusters_recomputed: dset.len(), clusters_total: total, borders_recomputed: dirty_borders.len(), update_us: t0.elapsed().as_micros() as u64, full: false }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvKind {
    /// abstract node expanded in the abstract A*
    Abstract,
    /// cell expanded while connecting the start or the goal to the abstract graph
    Insert,
    /// cell expanded while refining an abstract edge into cells
    Refine,
}

#[derive(Clone, Copy, Debug)]
struct Event {
    cell: u32,
    kind: EvKind,
    relaxed: u32,
    pushed: u32,
    queue: u32,
}

/// One HPA* query as a stepping search (the whole query is computed up front and replayed one
/// expansion at a time, so the counters at every step are exactly the work done so far).
pub struct HpaSearch {
    n: usize,
    events: Vec<Event>,
    pos: usize,
    path: Vec<u32>,
    path_cost: Cost,
    /// exact optimum (for the quality ratio); not part of the counters
    pub optimal: Option<Cost>,
    pub abstract_expanded: u64,
    pub insert_expanded: u64,
    pub refine_expanded: u64,
    pub abstract_path_len: usize,
    stats: Stats,
    shown: Vec<u8>, // 0 none, 1 abstract, 2 insert, 3 refine
    order: Vec<u32>,
    started: Instant,
    pub hpa_stats: HpaStats,
}

impl HpaSearch {
    pub fn new(hpa: &Hpa, s: u32, t: u32) -> Self {
        let t0 = Instant::now();
        let grid = &hpa.grid;
        let mut events: Vec<Event> = Vec::new();
        let mut extra: HashMap<u32, Vec<AbsEdge>> = HashMap::new();
        // 1. insertion: in-cluster Dijkstra from s and from t
        for (end, other) in [(s, t), (t, s)] {
            if end == t && s == t {
                continue;
            }
            let c = hpa.cluster_of(end);
            let rect = hpa.rect(c);
            let (dist, _) = Hpa::local_dijkstra(grid, rect, end, |u, r, p, q| events.push(Event { cell: u, kind: EvKind::Insert, relaxed: r, pushed: p, queue: q }));
            let bw = rect.2 - rect.0;
            let d_to = |m: u32| {
                let (x, y) = grid.xy(m);
                dist[(y - rect.1) * bw + (x - rect.0)]
            };
            let mut targets: Vec<u32> = hpa.nodes[c].clone();
            if hpa.cluster_of(other) == c {
                targets.push(other);
            }
            for m in targets {
                if m == end {
                    continue;
                }
                let d = d_to(m);
                if d < INF {
                    extra.entry(end).or_default().push(AbsEdge { to: m, cost: d, inter: false });
                    extra.entry(m).or_default().push(AbsEdge { to: end, cost: d, inter: false });
                }
            }
        }
        // 2. abstract A* from s to t
        let h = |u: u32| grid.octile(u, t);
        let mut g: HashMap<u32, (Cost, u32)> = HashMap::new();
        let mut heap = BinaryHeap::new();
        g.insert(s, (0, u32::MAX));
        heap.push(Reverse((h(s), INF, s)));
        let mut closed: HashMap<u32, ()> = HashMap::new();
        let mut found = s == t;
        while let Some(Reverse((_, _, u))) = heap.pop() {
            if closed.contains_key(&u) {
                continue;
            }
            closed.insert(u, ());
            let gu = g[&u].0;
            let (mut relaxed, mut pushed) = (0u32, 0u32);
            if u == t {
                found = true;
                events.push(Event { cell: u, kind: EvKind::Abstract, relaxed, pushed, queue: heap.len() as u32 });
                break;
            }
            let base = hpa.adj[u as usize].iter();
            let ex = extra.get(&u).map(|v| v.iter()).into_iter().flatten();
            for e in base.chain(ex) {
                relaxed += 1;
                let nd = gu + e.cost;
                if g.get(&e.to).is_none_or(|&(d, _)| nd < d) {
                    g.insert(e.to, (nd, u));
                    heap.push(Reverse((nd + h(e.to), INF - nd, e.to)));
                    pushed += 1;
                }
            }
            events.push(Event { cell: u, kind: EvKind::Abstract, relaxed, pushed, queue: heap.len() as u32 });
        }
        let mut abs_path: Vec<u32> = Vec::new();
        if found {
            let mut v = t;
            abs_path.push(v);
            while v != s {
                v = g[&v].1;
                abs_path.push(v);
            }
            abs_path.reverse();
        }
        // 3. refinement
        let mut path: Vec<u32> = Vec::new();
        let mut path_cost = INF;
        if found {
            path.push(s);
            path_cost = 0;
            for w in abs_path.windows(2) {
                let (u, v) = (w[0], w[1]);
                let (cu, cv) = (hpa.cluster_of(u), hpa.cluster_of(v));
                if cu != cv {
                    path_cost += grid.edge_between(u, v).expect("inter edge");
                    path.push(v);
                } else {
                    let rect = hpa.rect(cu);
                    let (dist, par) = Hpa::local_dijkstra_to(grid, rect, u, v, |c, r, p, q| events.push(Event { cell: c, kind: EvKind::Refine, relaxed: r, pushed: p, queue: q }));
                    let bw = rect.2 - rect.0;
                    let idx = |c: u32| {
                        let (x, y) = grid.xy(c);
                        (y - rect.1) * bw + (x - rect.0)
                    };
                    path_cost += dist[idx(v)];
                    let mut seg = vec![v];
                    let mut x = v;
                    while x != u {
                        x = par[idx(x)];
                        seg.push(x);
                    }
                    seg.pop();
                    seg.reverse();
                    path.extend(seg);
                }
            }
        }
        let optimal = astar(grid, s, t, grid.heuristic_to(t)).cost;
        let mut me = HpaSearch {
            n: grid.w * grid.h,
            events,
            pos: 0,
            path,
            path_cost,
            optimal,
            abstract_expanded: 0,
            insert_expanded: 0,
            refine_expanded: 0,
            abstract_path_len: abs_path.len(),
            stats: Stats { path_cost: INF, ..Default::default() },
            shown: vec![0; grid.w * grid.h],
            order: vec![0; grid.w * grid.h],
            started: t0,
            hpa_stats: hpa.stats.clone(),
        };
        if me.events.is_empty() {
            me.finish();
        }
        me
    }

    fn finish(&mut self) {
        self.stats.path_cost = self.path_cost;
        self.stats.wall_time_us = self.started.elapsed().as_micros() as u64;
        self.pos = self.pos.max(self.events.len());
    }

    /// Path length divided by the optimum (>= 1), once finished and a path exists.
    pub fn quality_ratio(&self) -> Option<f64> {
        match (self.optimal, self.path_cost < INF) {
            (Some(o), true) if o > 0 => Some(self.path_cost as f64 / o as f64),
            _ => None,
        }
    }
}

impl Hpa {
    /// Like `local_dijkstra` but stops when `target` is settled.
    fn local_dijkstra_to(grid: &Grid, rect: Rect, src: u32, target: u32, mut on_expand: impl FnMut(u32, u32, u32, u32)) -> (Vec<Cost>, Vec<u32>) {
        let (bw, bh) = (rect.2 - rect.0, rect.3 - rect.1);
        let idx = |c: u32| {
            let (x, y) = grid.xy(c);
            (y - rect.1) * bw + (x - rect.0)
        };
        let inside = |c: u32| {
            let (x, y) = grid.xy(c);
            x >= rect.0 && x < rect.2 && y >= rect.1 && y < rect.3
        };
        let mut dist = vec![INF; bw * bh];
        let mut par = vec![u32::MAX; bw * bh];
        let mut heap = BinaryHeap::new();
        dist[idx(src)] = 0;
        heap.push(Reverse((grid.octile(src, target), 0u64, src)));
        while let Some(Reverse((_, _, u))) = heap.pop() {
            let d = dist[idx(u)];
            let (mut relaxed, mut pushed) = (0, 0);
            if u == target {
                on_expand(u, 0, 0, heap.len() as u32);
                break;
            }
            for e in grid.out_edges(u) {
                if !inside(e.to) {
                    continue;
                }
                relaxed += 1;
                let nd = d + e.cost;
                if nd < dist[idx(e.to)] {
                    dist[idx(e.to)] = nd;
                    par[idx(e.to)] = u;
                    heap.push(Reverse((nd + grid.octile(e.to, target), INF - nd, e.to)));
                    pushed += 1;
                }
            }
            on_expand(u, relaxed, pushed, heap.len() as u32);
        }
        (dist, par)
    }
}

impl Search for HpaSearch {
    fn step(&mut self) -> bool {
        if self.pos >= self.events.len() {
            self.finish();
            return false;
        }
        let e = self.events[self.pos];
        self.pos += 1;
        self.stats.expanded += 1;
        self.stats.relaxed += e.relaxed as u64;
        self.stats.pushed += e.pushed as u64;
        self.stats.max_queue = self.stats.max_queue.max(e.queue as u64);
        match e.kind {
            EvKind::Abstract => {
                self.abstract_expanded += 1;
                self.shown[e.cell as usize] = 1;
            }
            EvKind::Insert => {
                self.insert_expanded += 1;
                if self.shown[e.cell as usize] == 0 {
                    self.shown[e.cell as usize] = 2;
                }
            }
            EvKind::Refine => {
                self.refine_expanded += 1;
                if self.shown[e.cell as usize] == 0 {
                    self.shown[e.cell as usize] = 3;
                }
            }
        }
        self.order[e.cell as usize] = self.pos as u32;
        if self.pos >= self.events.len() {
            self.finish();
            return false;
        }
        true
    }
    fn finished(&self) -> bool {
        self.pos >= self.events.len()
    }
    fn stats(&self) -> &Stats {
        &self.stats
    }
    fn path(&self) -> Vec<u32> {
        if self.finished() {
            self.path.clone()
        } else {
            Vec::new()
        }
    }
    fn marks(&self, out: &mut Vec<Mark>) {
        out.clear();
        out.resize(self.n, Mark::default());
        let total = self.events.len().max(1) as f32;
        for (v, m) in out.iter_mut().enumerate() {
            let t = self.order[v] as f32 / total;
            *m = match self.shown[v] {
                1 => Mark { kind: MarkKind::Closed, t },
                2 => Mark { kind: MarkKind::ClosedBack, t },
                3 => Mark { kind: MarkKind::Open, t },
                _ => Mark::default(),
            };
        }
    }
    fn info(&self) -> Vec<String> {
        let mut v = vec![format!(
            "expanded: {} abstract nodes + {} cells inserting start/goal + {} cells refining ({} abstract hops)",
            self.abstract_expanded, self.insert_expanded, self.refine_expanded, self.abstract_path_len.saturating_sub(1)
        )];
        match (self.optimal, self.quality_ratio()) {
            (Some(o), Some(r)) if self.finished() => v.push(format!("path {:.2} vs optimal {:.2}: quality ratio {:.4} (+{:.2}%)", self.path_cost as f64 / 100_000.0, o as f64 / 100_000.0, r, (r - 1.0) * 100.0)),
            (None, _) if self.finished() => v.push("no path".into()),
            _ => {}
        }
        let h = &self.hpa_stats;
        v.push(format!("abstract graph: {} clusters, {} nodes, {} inter + {} intra edges, built in {:.1} ms ({} cluster searches)", h.clusters, h.nodes, h.inter_edges, h.intra_edges, h.build_us as f64 / 1000.0, h.searches));
        v
    }
}
