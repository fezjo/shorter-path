//! Customizable Contraction Hierarchies (Dibbelt, Strasser, Wagner) for directed graphs.
//!
//! Three phases, only the last depends on the edge costs:
//! 1. *Order* (metric independent): nested dissection by recursive coordinate bisection. At each
//!    level the vertices are cut at the median of the longer axis, the endpoints of the cut edges on
//!    the smaller side form the separator and get the highest ranks; both halves recurse.
//! 2. *Structure* (metric independent): contract in that order *without witness searches*; the upper
//!    neighbours of a contracted vertex become a clique ("elimination game"). The result is a
//!    chordal supergraph; every edge `{x,y}` is stored at its lower-ranked endpoint, with one cost per
//!    direction. All lower triangles are listed once.
//! 3. *Customization* (per metric, fast): load the original costs, then process the lower triangles
//!    bottom-up: `m(x,y) = min(m(x,y), m(x,z) + m(z,y))` for `z` below both `x` and `y`.
//!
//! Queries are bidirectional upward Dijkstra on the customized graph, and shortcuts unpack through
//! the stored triangle middle `z`. After a traffic update only phase 3 is repeated.
use crate::astar::{PathResult, Stats};
use crate::graph::{Cost, Graph, INF};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::time::Instant;

const NONE: u32 = u32::MAX;
/// Above this many lower triangles the list is not stored (they are enumerated on the fly).
const MAX_STORED_TRIANGLES: usize = 40_000_000;

#[derive(Clone, Debug, Default)]
pub struct CchStats {
    pub vertices: usize,
    pub original_edges: usize,
    /// undirected edges of the chordal supergraph
    pub edges: usize,
    /// edges that are not an original edge in either direction
    pub shortcuts: usize,
    pub triangles: u64,
    pub order_ms: f64,
    pub structure_ms: f64,
    pub customize_ms: f64,
    pub customizations: u32,
}

pub struct Cch {
    pub n: usize,
    /// position in the contraction order (0 = contracted first)
    pub rank: Vec<u32>,
    pub order: Vec<u32>,
    up_first: Vec<u32>,
    up_to: Vec<u32>,
    /// cost lo -> hi and hi -> lo per undirected edge slot (`lo` is the lower-ranked endpoint)
    fwd: Vec<Cost>,
    bwd: Vec<Cost>,
    fwd_mid: Vec<u32>,
    bwd_mid: Vec<u32>,
    /// `[slot(z,x), slot(z,y), slot(x,y), z]` with `z < x < y` in rank; ordered by `z`
    tri: Option<Vec<[u32; 4]>>,
    pub stats: CchStats,
}

fn adjacency<G: Graph>(g: &G) -> Vec<Vec<u32>> {
    let n = g.num_vertices();
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    for u in 0..n as u32 {
        for e in g.out_edges(u) {
            adj[u as usize].push(e.to);
            adj[e.to as usize].push(u);
        }
    }
    for (v, a) in adj.iter_mut().enumerate() {
        a.sort_unstable();
        a.dedup();
        a.retain(|&w| w as usize != v);
    }
    adj
}

/// Nested-dissection order from coordinates: low rank first, separators last.
fn nested_dissection(adj: &[Vec<u32>], coords: &[(f64, f64)]) -> Vec<u32> {
    let n = adj.len();
    let mut order = Vec::with_capacity(n);
    let mut side = vec![0u8; n]; // 0 = outside the current set, 1 = left, 2 = right
    let mut stack: Vec<(Vec<u32>, bool)> = vec![((0..n as u32).collect(), false)];
    // Explicit stack. A frame `(vs, true)` means "emit these vertices now" (a separator).
    while let Some((vs, emit)) = stack.pop() {
        if emit || vs.len() <= 4 {
            order.extend(vs);
            continue;
        }
        let (mut x0, mut x1, mut y0, mut y1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for &v in &vs {
            let (x, y) = coords[v as usize];
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
        }
        let by_x = x1 - x0 >= y1 - y0;
        let mut sorted = vs;
        sorted.sort_unstable_by(|&a, &b| {
            let (ka, kb) = if by_x { (coords[a as usize].0, coords[b as usize].0) } else { (coords[a as usize].1, coords[b as usize].1) };
            ka.partial_cmp(&kb).unwrap().then(a.cmp(&b))
        });
        let mid = sorted.len() / 2;
        for (i, &v) in sorted.iter().enumerate() {
            side[v as usize] = if i < mid { 1 } else { 2 };
        }
        // cut-edge endpoints per side
        let mut bl: Vec<u32> = Vec::new();
        let mut br: Vec<u32> = Vec::new();
        for &v in &sorted {
            let sv = side[v as usize];
            if adj[v as usize].iter().any(|&w| side[w as usize] != 0 && side[w as usize] != sv) {
                if sv == 1 { bl.push(v) } else { br.push(v) }
            }
        }
        let sep = if bl.len() <= br.len() { bl } else { br };
        let mut is_sep = std::collections::HashSet::with_capacity(sep.len());
        for &v in &sep {
            is_sep.insert(v);
        }
        let (mut left, mut right) = (Vec::new(), Vec::new());
        for (i, &v) in sorted.iter().enumerate() {
            if is_sep.contains(&v) {
                continue;
            }
            if i < mid { left.push(v) } else { right.push(v) }
        }
        for &v in &sorted {
            side[v as usize] = 0;
        }
        // popped last = emitted last: separator first on the stack... the stack is LIFO, so push the
        // separator first (emitted after both halves are done), then the right and left halves.
        if sep.is_empty() && (left.is_empty() || right.is_empty()) {
            // cannot split (e.g. all vertices identical): emit as is
            order.extend(left);
            order.extend(right);
            continue;
        }
        stack.push((sep, true));
        stack.push((right, false));
        stack.push((left, false));
    }
    order
}

fn slot_in(up_first: &[u32], up_to: &[u32], rank: &[u32], a: u32, b: u32) -> Option<usize> {
    let (lo, hi) = if rank[a as usize] < rank[b as usize] { (a, b) } else { (b, a) };
    let (s, e) = (up_first[lo as usize] as usize, up_first[lo as usize + 1] as usize);
    let target = rank[hi as usize];
    up_to[s..e].binary_search_by_key(&target, |&w| rank[w as usize]).ok().map(|i| s + i)
}

impl Cch {
    /// Phases 1 and 2. Needs vertex coordinates. Call `customize` afterwards.
    pub fn build_structure<G: Graph>(graph: &G) -> Cch {
        let n = graph.num_vertices();
        let t0 = Instant::now();
        let adj = adjacency(graph);
        let coords: Vec<(f64, f64)> = (0..n as u32).map(|v| graph.coord(v).expect("CCH order needs coordinates")).collect();
        let order = nested_dissection(&adj, &coords);
        assert_eq!(order.len(), n);
        let mut rank = vec![0u32; n];
        for (r, &v) in order.iter().enumerate() {
            rank[v as usize] = r as u32;
        }
        let order_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        // upper neighbour lists, sorted by rank; elimination game
        let mut up: Vec<Vec<u32>> = (0..n)
            .map(|v| {
                let mut l: Vec<u32> = adj[v].iter().copied().filter(|&w| rank[w as usize] > rank[v]).collect();
                l.sort_unstable_by_key(|&w| rank[w as usize]);
                l
            })
            .collect();
        let mut merged: Vec<u32> = Vec::new();
        for &v in &order {
            let list = std::mem::take(&mut up[v as usize]);
            if let Some((&u, rest)) = list.split_first() {
                if !rest.is_empty() {
                    // merge `rest` into up[u] (both sorted by rank), dropping duplicates
                    merged.clear();
                    let (a, b) = (&up[u as usize], rest);
                    let (mut i, mut j) = (0, 0);
                    while i < a.len() || j < b.len() {
                        let take_a = j >= b.len() || (i < a.len() && rank[a[i] as usize] <= rank[b[j] as usize]);
                        let x = if take_a { i += 1; a[i - 1] } else { j += 1; b[j - 1] };
                        if merged.last() != Some(&x) {
                            merged.push(x);
                        }
                    }
                    std::mem::swap(&mut up[u as usize], &mut merged);
                }
            }
            up[v as usize] = list;
        }
        let mut up_first = vec![0u32; n + 1];
        for v in 0..n {
            up_first[v + 1] = up_first[v] + up[v].len() as u32;
        }
        let up_to: Vec<u32> = up.iter().flatten().copied().collect();
        drop(up);
        Self::assemble(graph, order, up_first, up_to, order_ms, t1)
    }

    /// Structure for any terrain of a `w x h` grid: built on the open grid with corner cutting, so
    /// it contains every edge that any wall or terrain pattern can leave. Call `customize` with the
    /// real grid afterwards (and after every terrain edit).
    pub fn for_grid_size(w: usize, h: usize) -> Cch {
        let mut open = crate::grid::Grid::new(w, h, 100);
        open.corner_cutting = true;
        Cch::build_structure(&open)
    }

    /// The metric-independent parts, for caching: (order, up_first, up_to).
    pub fn structure_parts(&self) -> (&[u32], &[u32], &[u32]) {
        (&self.order, &self.up_first, &self.up_to)
    }

    /// Rebuild a structure from cached parts (no metric yet: call `customize`).
    pub fn from_structure<G: Graph>(graph: &G, order: Vec<u32>, up_first: Vec<u32>, up_to: Vec<u32>) -> Cch {
        Self::assemble(graph, order, up_first, up_to, 0.0, Instant::now())
    }

    fn assemble<G: Graph>(graph: &G, order: Vec<u32>, up_first: Vec<u32>, up_to: Vec<u32>, order_ms: f64, t1: Instant) -> Cch {
        let n = order.len();
        let mut rank = vec![0u32; n];
        for (r, &v) in order.iter().enumerate() {
            rank[v as usize] = r as u32;
        }
        let m = up_to.len();
        let mut cch = Cch {
            n,
            rank,
            order,
            up_first,
            up_to,
            fwd: vec![INF; m],
            bwd: vec![INF; m],
            fwd_mid: vec![NONE; m],
            bwd_mid: vec![NONE; m],
            tri: None,
            stats: CchStats::default(),
        };
        // lower triangles: for z, every pair of its upper neighbours x < y (rank)
        let triangles: u64 = (0..n).map(|z| { let d = (cch.up_first[z + 1] - cch.up_first[z]) as u64; d * d.saturating_sub(1) / 2 }).sum();
        if triangles as usize <= MAX_STORED_TRIANGLES {
            let mut tri = Vec::with_capacity(triangles as usize);
            for &z in &cch.order {
                let (a, b) = (cch.up_first[z as usize] as usize, cch.up_first[z as usize + 1] as usize);
                for i in a..b {
                    for j in i + 1..b {
                        let e = slot_in(&cch.up_first, &cch.up_to, &cch.rank, cch.up_to[i], cch.up_to[j]).expect("chordal: edge between upper neighbours");
                        tri.push([i as u32, j as u32, e as u32, z]);
                    }
                }
            }
            cch.tri = Some(tri);
        }
        let mut original_edges = 0;
        for u in 0..n as u32 {
            original_edges += graph.out_edges(u).count();
        }
        cch.stats = CchStats {
            vertices: n,
            original_edges,
            edges: m,
            shortcuts: 0,
            triangles,
            order_ms,
            structure_ms: t1.elapsed().as_secs_f64() * 1000.0,
            customize_ms: 0.0,
            customizations: 0,
        };
        cch
    }

    /// Slot of the undirected edge `{a,b}`, stored at the lower-ranked endpoint.
    fn slot(&self, a: u32, b: u32) -> Option<usize> {
        slot_in(&self.up_first, &self.up_to, &self.rank, a, b)
    }

    /// Phase 3: load the current costs of `graph` and run the lower-triangle pass.
    pub fn customize<G: Graph>(&mut self, graph: &G) {
        let t = Instant::now();
        self.fwd.fill(INF);
        self.bwd.fill(INF);
        self.fwd_mid.fill(NONE);
        self.bwd_mid.fill(NONE);
        let mut originals = vec![false; self.up_to.len()];
        for u in 0..self.n as u32 {
            for e in graph.out_edges(u) {
                if e.to == u {
                    continue;
                }
                let s = self.slot(u, e.to).expect("graph edge is in the CCH structure");
                originals[s] = true;
                if self.rank[u as usize] < self.rank[e.to as usize] {
                    self.fwd[s] = self.fwd[s].min(e.cost);
                } else {
                    self.bwd[s] = self.bwd[s].min(e.cost);
                }
            }
        }
        // z below x below y: x->y via z is bwd(z,x) + fwd(z,y); y->x via z is bwd(z,y) + fwd(z,x)
        let relax = |zx: usize, zy: usize, xy: usize, z: u32, fwd: &mut [Cost], bwd: &mut [Cost], fm: &mut [u32], bm: &mut [u32]| {
            let c = bwd[zx] + fwd[zy];
            if c < fwd[xy] {
                fwd[xy] = c;
                fm[xy] = z;
            }
            let c = bwd[zy] + fwd[zx];
            if c < bwd[xy] {
                bwd[xy] = c;
                bm[xy] = z;
            }
        };
        let (fwd, bwd, fm, bm) = (&mut self.fwd, &mut self.bwd, &mut self.fwd_mid, &mut self.bwd_mid);
        if let Some(tri) = &self.tri {
            // ordered by z, so slots (z,x) and (z,y) are final when they are used
            for t in tri {
                relax(t[0] as usize, t[1] as usize, t[2] as usize, t[3], fwd, bwd, fm, bm);
            }
        } else {
            for &z in &self.order {
                let (a, b) = (self.up_first[z as usize] as usize, self.up_first[z as usize + 1] as usize);
                for i in a..b {
                    for j in i + 1..b {
                        let k = slot_in(&self.up_first, &self.up_to, &self.rank, self.up_to[i], self.up_to[j]).unwrap();
                        relax(i, j, k, z, fwd, bwd, fm, bm);
                    }
                }
            }
        }
        let shortcuts = originals.iter().filter(|&&o| !o).count();
        self.stats.shortcuts = shortcuts;
        self.stats.customize_ms = t.elapsed().as_secs_f64() * 1000.0;
        self.stats.customizations += 1;
    }

    pub fn memory_bytes(&self) -> usize {
        self.up_to.len() * (4 + 8 + 8 + 4 + 4) + self.n * 8 + self.tri.as_ref().map_or(0, |t| t.len() * 16)
    }

    /// Cost and middle of the arc `a -> b` (`INF` if absent).
    fn arc(&self, a: u32, b: u32) -> (Cost, u32) {
        match self.slot(a, b) {
            None => (INF, NONE),
            Some(s) => {
                if self.rank[a as usize] < self.rank[b as usize] {
                    (self.fwd[s], self.fwd_mid[s])
                } else {
                    (self.bwd[s], self.bwd_mid[s])
                }
            }
        }
    }

    fn unpack(&self, a: u32, b: u32, mid: u32, out: &mut Vec<u32>) {
        if mid == NONE {
            out.push(b);
            return;
        }
        let (_, m1) = self.arc(a, mid);
        self.unpack(a, mid, m1, out);
        let (_, m2) = self.arc(mid, b);
        self.unpack(mid, b, m2, out);
    }

    /// Bidirectional upward Dijkstra on the customized metric.
    pub fn query(&self, s: u32, t: u32) -> PathResult {
        self.query_opt(s, t, true)
    }

    /// Same, with stall-on-demand switchable: a settled vertex `v` at distance `d` is not expanded
    /// if a higher-ranked neighbour `w` already offers a shorter way to it (`d(w) + c(w, v) < d`
    /// for the forward search, `c(v, w) + d(w) < d` for the backward one). Counted in `stats.relaxed`
    /// only for arcs actually relaxed, in `expanded` for every settled vertex.
    pub fn query_opt(&self, s: u32, t: u32, stall: bool) -> PathResult {
        self.query_traced(s, t, stall, None)
    }

    /// Like `query_opt`, optionally recording every settled vertex as (vertex, forward, stalled).
    pub fn query_traced(&self, s: u32, t: u32, stall: bool, mut trace: Option<&mut Vec<(u32, bool, bool)>>) -> PathResult {
        let n = self.n;
        let mut df = vec![INF; n];
        let mut db = vec![INF; n];
        let mut pf = vec![NONE; n];
        let mut pb = vec![NONE; n];
        let mut cf = vec![false; n];
        let mut cb = vec![false; n];
        let started = Instant::now();
        let mut stats = Stats { path_cost: INF, ..Default::default() };
        let mut hf = BinaryHeap::new();
        let mut hb = BinaryHeap::new();
        df[s as usize] = 0;
        db[t as usize] = 0;
        hf.push(Reverse((0u64, s)));
        hb.push(Reverse((0u64, t)));
        stats.pushed = 2;
        let (mut mu, mut meet) = (INF, NONE);
        if s == t {
            mu = 0;
            meet = s;
        }
        loop {
            let tf = loop {
                match hf.peek() {
                    Some(&Reverse((d, v))) if cf[v as usize] || d > df[v as usize] => {
                        hf.pop();
                    }
                    Some(&Reverse((d, _))) => break Some(d).filter(|&d| d < mu),
                    None => break None,
                }
            };
            let tb = loop {
                match hb.peek() {
                    Some(&Reverse((d, v))) if cb[v as usize] || d > db[v as usize] => {
                        hb.pop();
                    }
                    Some(&Reverse((d, _))) => break Some(d).filter(|&d| d < mu),
                    None => break None,
                }
            };
            let forward = match (tf, tb) {
                (None, None) => break,
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (Some(a), Some(b)) => a <= b,
            };
            let (heap, dist, par, closed, other) = if forward { (&mut hf, &mut df, &mut pf, &mut cf, &db) } else { (&mut hb, &mut db, &mut pb, &mut cb, &df) };
            let Reverse((d, v)) = heap.pop().unwrap();
            closed[v as usize] = true;
            stats.expanded += 1;
            if other[v as usize] < INF && d + other[v as usize] < mu {
                mu = d + other[v as usize];
                meet = v;
            }
            let (a, b) = (self.up_first[v as usize] as usize, self.up_first[v as usize + 1] as usize);
            if stall {
                // the arc v -> w stored here has fwd cost c(v, w) and bwd cost c(w, v)
                let back = if forward { &self.bwd } else { &self.fwd };
                if (a..b).any(|i| back[i] < INF && dist[self.up_to[i] as usize].saturating_add(back[i]) < d) {
                    if let Some(tr) = trace.as_deref_mut() {
                        tr.push((v, forward, true));
                    }
                    continue;
                }
            }
            if let Some(tr) = trace.as_deref_mut() {
                tr.push((v, forward, false));
            }
            for i in a..b {
                let c = if forward { self.fwd[i] } else { self.bwd[i] };
                if c >= INF {
                    continue;
                }
                stats.relaxed += 1;
                let (w, nd) = (self.up_to[i], d + c);
                if nd < dist[w as usize] {
                    dist[w as usize] = nd;
                    par[w as usize] = v;
                    heap.push(Reverse((nd, w)));
                    stats.pushed += 1;
                }
            }
            stats.max_queue = stats.max_queue.max((hf.len() + hb.len()) as u64);
        }
        stats.wall_time_us = started.elapsed().as_micros() as u64;
        if mu >= INF {
            return PathResult { cost: None, path: Vec::new(), stats };
        }
        stats.path_cost = mu;
        // forward half: s ... meet along upward arcs
        let mut chain = vec![meet];
        let mut v = meet;
        while pf[v as usize] != NONE {
            v = pf[v as usize];
            chain.push(v);
        }
        chain.reverse();
        let mut path = vec![chain[0]];
        for w in chain.windows(2) {
            let (_, mid) = self.arc(w[0], w[1]);
            self.unpack(w[0], w[1], mid, &mut path);
        }
        // backward half: meet ... t; the parent of w is the vertex v it was reached from, arc w -> v
        let mut v = meet;
        while pb[v as usize] != NONE {
            let p = pb[v as usize];
            let (_, mid) = self.arc(v, p);
            self.unpack(v, p, mid, &mut path);
            v = p;
        }
        PathResult { cost: Some(mu), path, stats }
    }
}

/// A CCH query replayed one settled vertex per step (the query itself runs up front, so the
/// counters are exact). Forward-settled cells are `Closed`, backward ones `ClosedBack`.
pub struct CchSearch {
    trace: Vec<(u32, bool, bool)>,
    pos: usize,
    n: usize,
    stats: Stats,
    path: Vec<u32>,
    result: Stats,
    cost: Option<Cost>,
    done: bool,
}

impl CchSearch {
    pub fn new(cch: &Cch, s: u32, t: u32, stall: bool) -> Self {
        let mut trace = Vec::new();
        let r = cch.query_traced(s, t, stall, Some(&mut trace));
        CchSearch { trace, pos: 0, n: cch.n, stats: Stats { path_cost: INF, ..Default::default() }, path: r.path, result: r.stats, cost: r.cost, done: false }
    }
    pub fn stalled(&self) -> usize {
        self.trace[..self.pos].iter().filter(|e| e.2).count()
    }
}

impl crate::search::Search for CchSearch {
    fn step(&mut self) -> bool {
        if self.done {
            return false;
        }
        if self.pos < self.trace.len() {
            self.pos += 1;
            self.stats.expanded = self.pos as u64;
            if self.pos < self.trace.len() {
                return true;
            }
        }
        self.done = true;
        self.stats = Stats { expanded: self.trace.len() as u64, path_cost: self.cost.unwrap_or(INF), ..self.result.clone() };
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
    fn marks(&self, out: &mut Vec<crate::search::Mark>) {
        use crate::search::{Mark, MarkKind};
        out.clear();
        out.resize(self.n, Mark::default());
        let total = self.trace.len().max(1) as f32;
        for (i, &(v, fwd, _)) in self.trace[..self.pos].iter().enumerate() {
            out[v as usize] = Mark { kind: if fwd { MarkKind::Closed } else { MarkKind::ClosedBack }, t: i as f32 / total };
        }
    }
    fn info(&self) -> Vec<String> {
        vec![format!("{} settled, {} of them stalled; {} arcs relaxed in the full query", self.pos, self.stalled(), self.result.relaxed)]
    }
}
