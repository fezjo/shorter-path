//! The graph abstraction every algorithm is written against: directed edges with both
//! out- and in-neighbours, optional coordinates, integer costs.

pub type Cost = u64;
/// Infinity. Leaves headroom so that sums of a few costs cannot overflow.
pub const INF: Cost = u64::MAX / 4;

/// An edge as seen from one endpoint: `to` is the *other* endpoint
/// (head for out-edges, tail for in-edges).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Edge {
    pub to: u32,
    pub cost: Cost,
}

/// A directed edge whose cost changed. `INF` means the edge is absent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EdgeChange {
    pub u: u32,
    pub v: u32,
    pub old: Cost,
    pub new: Cost,
}

pub trait Graph {
    type Iter<'a>: Iterator<Item = Edge> + 'a
    where
        Self: 'a;

    fn num_vertices(&self) -> usize;
    /// Edges `u -> e.to` with their current cost. Impassable edges are simply absent.
    fn out_edges(&self, u: u32) -> Self::Iter<'_>;
    /// Edges `e.to -> u` with their current cost.
    fn in_edges(&self, u: u32) -> Self::Iter<'_>;
    /// Position for drawing and geometric heuristics.
    fn coord(&self, _u: u32) -> Option<(f64, f64)> {
        None
    }

    /// Cost of the cheapest direct edge `u -> v`, if any.
    fn edge_cost(&self, u: u32, v: u32) -> Option<Cost> {
        self.out_edges(u).filter(|e| e.to == v).map(|e| e.cost).min()
    }
}

impl<G: Graph> Graph for &G {
    type Iter<'a>
        = G::Iter<'a>
    where
        Self: 'a;
    fn num_vertices(&self) -> usize {
        (**self).num_vertices()
    }
    fn out_edges(&self, u: u32) -> G::Iter<'_> {
        (**self).out_edges(u)
    }
    fn in_edges(&self, u: u32) -> G::Iter<'_> {
        (**self).in_edges(u)
    }
    fn coord(&self, u: u32) -> Option<(f64, f64)> {
        (**self).coord(u)
    }
}

impl<G: Graph> Graph for std::sync::Arc<G> {
    type Iter<'a>
        = G::Iter<'a>
    where
        Self: 'a;
    fn num_vertices(&self) -> usize {
        (**self).num_vertices()
    }
    fn out_edges(&self, u: u32) -> G::Iter<'_> {
        (**self).out_edges(u)
    }
    fn in_edges(&self, u: u32) -> G::Iter<'_> {
        (**self).in_edges(u)
    }
    fn coord(&self, u: u32) -> Option<(f64, f64)> {
        (**self).coord(u)
    }
}

/// Compressed-sparse-row graph with separate base and current edge costs
/// (traffic scales/restores weights; `base` is never modified by `set_cost`).
#[derive(Clone, Debug)]
pub struct CsrGraph {
    n: usize,
    out_first: Vec<u32>,
    out_to: Vec<u32>,
    base: Vec<Cost>,
    cost: Vec<Cost>,
    in_first: Vec<u32>,
    in_from: Vec<u32>,
    /// index into the out-edge arrays, so in-edges see current costs
    in_eidx: Vec<u32>,
    coords: Vec<(f64, f64)>,
}

impl CsrGraph {
    /// Build from `(from, to, cost)` triples. Costs must be >= 1.
    /// Edge ids afterwards are positions in the out-CSR (sorted by tail, stable).
    pub fn from_edges(n: usize, edges: &[(u32, u32, Cost)], coords: Vec<(f64, f64)>) -> Self {
        assert!(coords.is_empty() || coords.len() == n);
        let mut sorted: Vec<(u32, u32, Cost)> = edges.to_vec();
        sorted.sort_by_key(|e| e.0); // stable
        let m = sorted.len();
        let mut out_first = vec![0u32; n + 1];
        for e in &sorted {
            assert!(e.2 >= 1 && e.2 < INF, "edge costs must be positive and finite");
            out_first[e.0 as usize + 1] += 1;
        }
        for i in 0..n {
            out_first[i + 1] += out_first[i];
        }
        let out_to: Vec<u32> = sorted.iter().map(|e| e.1).collect();
        let base: Vec<Cost> = sorted.iter().map(|e| e.2).collect();
        let mut in_first = vec![0u32; n + 1];
        for &t in &out_to {
            in_first[t as usize + 1] += 1;
        }
        for i in 0..n {
            in_first[i + 1] += in_first[i];
        }
        let mut fill = in_first.clone();
        let mut in_from = vec![0u32; m];
        let mut in_eidx = vec![0u32; m];
        for u in 0..n {
            for ei in out_first[u]..out_first[u + 1] {
                let t = out_to[ei as usize] as usize;
                let p = fill[t] as usize;
                fill[t] += 1;
                in_from[p] = u as u32;
                in_eidx[p] = ei;
            }
        }
        CsrGraph {
            n,
            out_first,
            out_to,
            cost: base.clone(),
            base,
            in_first,
            in_from,
            in_eidx,
            coords,
        }
    }

    pub fn num_edges(&self) -> usize {
        self.out_to.len()
    }
    /// Range of edge ids leaving `u`.
    pub fn out_range(&self, u: u32) -> std::ops::Range<usize> {
        self.out_first[u as usize] as usize..self.out_first[u as usize + 1] as usize
    }
    pub fn edge_head(&self, e: usize) -> u32 {
        self.out_to[e]
    }
    pub fn base_cost(&self, e: usize) -> Cost {
        self.base[e]
    }
    pub fn cost(&self, e: usize) -> Cost {
        self.cost[e]
    }
    /// Change the current cost of an edge (`INF` closes it).
    pub fn set_cost(&mut self, e: usize, c: Cost) {
        assert!(c >= 1);
        self.cost[e] = c;
    }
    pub fn reset_costs(&mut self) {
        self.cost.copy_from_slice(&self.base);
    }
    /// Current costs, indexed by edge id (`INF` = closed).
    pub fn costs(&self) -> &[Cost] {
        &self.cost
    }
    /// Tail vertex of every edge id.
    pub fn tails(&self) -> Vec<u32> {
        let mut t = vec![0u32; self.out_to.len()];
        for u in 0..self.n {
            for e in self.out_first[u] as usize..self.out_first[u + 1] as usize {
                t[e] = u as u32;
            }
        }
        t
    }
}

pub struct CsrOut<'a> {
    g: &'a CsrGraph,
    i: usize,
    end: usize,
}
impl Iterator for CsrOut<'_> {
    type Item = Edge;
    fn next(&mut self) -> Option<Edge> {
        while self.i < self.end {
            let i = self.i;
            self.i += 1;
            let c = self.g.cost[i];
            if c < INF {
                return Some(Edge { to: self.g.out_to[i], cost: c });
            }
        }
        None
    }
}

pub struct CsrIn<'a> {
    g: &'a CsrGraph,
    i: usize,
    end: usize,
}
impl Iterator for CsrIn<'_> {
    type Item = Edge;
    fn next(&mut self) -> Option<Edge> {
        while self.i < self.end {
            let i = self.i;
            self.i += 1;
            let c = self.g.cost[self.g.in_eidx[i] as usize];
            if c < INF {
                return Some(Edge { to: self.g.in_from[i], cost: c });
            }
        }
        None
    }
}

impl Graph for CsrGraph {
    type Iter<'a> = CsrOutOrIn<'a>;
    fn num_vertices(&self) -> usize {
        self.n
    }
    fn out_edges(&self, u: u32) -> CsrOutOrIn<'_> {
        CsrOutOrIn::Out(CsrOut {
            g: self,
            i: self.out_first[u as usize] as usize,
            end: self.out_first[u as usize + 1] as usize,
        })
    }
    fn in_edges(&self, u: u32) -> CsrOutOrIn<'_> {
        CsrOutOrIn::In(CsrIn {
            g: self,
            i: self.in_first[u as usize] as usize,
            end: self.in_first[u as usize + 1] as usize,
        })
    }
    fn coord(&self, u: u32) -> Option<(f64, f64)> {
        self.coords.get(u as usize).copied()
    }
}

/// One iterator type for both directions (the trait has a single `Iter`).
pub enum CsrOutOrIn<'a> {
    Out(CsrOut<'a>),
    In(CsrIn<'a>),
}
impl Iterator for CsrOutOrIn<'_> {
    type Item = Edge;
    fn next(&mut self) -> Option<Edge> {
        match self {
            CsrOutOrIn::Out(i) => i.next(),
            CsrOutOrIn::In(i) => i.next(),
        }
    }
}
