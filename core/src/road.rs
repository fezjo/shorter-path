//! Synthetic road-like *directed* graph: a jittered lattice with fast "highway" lines,
//! random one-way streets and missing blocks. Used so every algorithm is exercised on a
//! directed graph from the start. Costs are tenths of a second (>= 1).
use crate::graph::{Cost, CsrGraph};
use crate::rng::Rng;

/// Fastest speed in the generator, in coordinate units per second.
pub const V_MAX: f64 = 30.0;

pub struct RoadParams {
    pub w: usize,
    pub h: usize,
    pub seed: u64,
    pub one_way_frac: f64,
    pub drop_frac: f64,
}

impl Default for RoadParams {
    fn default() -> Self {
        RoadParams { w: 40, h: 40, seed: 1, one_way_frac: 0.2, drop_frac: 0.1 }
    }
}

pub fn synthetic_road(p: &RoadParams) -> CsrGraph {
    let mut rng = Rng::new(p.seed);
    let n = p.w * p.h;
    let id = |x: usize, y: usize| (y * p.w + x) as u32;
    let mut coords = Vec::with_capacity(n);
    for y in 0..p.h {
        for x in 0..p.w {
            coords.push((x as f64 * 100.0 + rng.f64() * 60.0, y as f64 * 100.0 + rng.f64() * 60.0));
        }
    }
    let mut edges: Vec<(u32, u32, Cost)> = Vec::new();
    let mut add = |rng: &mut Rng, a: u32, b: u32, speed: f64| {
        if rng.chance(p.drop_frac) {
            return;
        }
        let (ax, ay) = coords[a as usize];
        let (bx, by) = coords[b as usize];
        let len = ((ax - bx).powi(2) + (ay - by).powi(2)).sqrt();
        // ceil keeps the geometric heuristic admissible and consistent
        let c = ((len * 10.0 / speed).ceil() as Cost).max(1);
        let one_way = rng.chance(p.one_way_frac);
        let reversed = rng.chance(0.5);
        if one_way {
            if reversed {
                edges.push((b, a, c));
            } else {
                edges.push((a, b, c));
            }
        } else {
            edges.push((a, b, c));
            edges.push((b, a, c));
        }
    };
    for y in 0..p.h {
        for x in 0..p.w {
            let fast_row = y % 8 == 0;
            let fast_col = x % 8 == 0;
            if x + 1 < p.w {
                let s = if fast_row { V_MAX } else { 8.0 + rng.f64() * 6.0 };
                add(&mut rng, id(x, y), id(x + 1, y), s);
            }
            if y + 1 < p.h {
                let s = if fast_col { V_MAX } else { 8.0 + rng.f64() * 6.0 };
                add(&mut rng, id(x, y), id(x, y + 1), s);
            }
            if x + 1 < p.w && y + 1 < p.h && rng.chance(0.3) {
                add(&mut rng, id(x, y), id(x + 1, y + 1), 10.0);
            }
        }
    }
    CsrGraph::from_edges(n, &edges, coords)
}

/// Straight-line-distance / `V_MAX`, floor-rounded: admissible and consistent for `synthetic_road`.
pub fn geo_heuristic(g: &CsrGraph, goal: u32) -> impl Fn(u32) -> Cost + '_ {
    use crate::graph::Graph;
    let (gx, gy) = g.coord(goal).unwrap();
    move |u| {
        let (x, y) = g.coord(u).unwrap();
        (((x - gx).powi(2) + (y - gy).powi(2)).sqrt() * 10.0 / V_MAX).floor() as Cost
    }
}

/// `synthetic_road` wrapped as a `RoadGraph` (road class from the edge speed, one geometry slot per
/// road segment, no intermediate points), so traffic and viewer code can be tested without a download.
pub fn synthetic_roadgraph(p: &RoadParams) -> crate::roadnet::RoadGraph {
    use crate::graph::Graph;
    use crate::roadnet::{RoadEdge, RoadGraph};
    let g = synthetic_road(p);
    let n = g.num_vertices();
    let coords: Vec<(f64, f64)> = (0..n as u32).map(|v| g.coord(v).unwrap()).collect();
    let mut geom_of = std::collections::HashMap::new();
    let mut edges = Vec::new();
    for u in 0..n as u32 {
        for e in g.out_range(u) {
            let v = g.edge_head(e);
            let c = g.base_cost(e);
            let (a, b) = (coords[u as usize], coords[v as usize]);
            let len = ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt();
            let speed = len * 10.0 / c as f64;
            let class = if speed >= 25.0 { 2 } else if speed >= 11.0 { 4 } else { 6 };
            let key = (u.min(v), u.max(v));
            let next = geom_of.len() as u32;
            let geom = *geom_of.entry(key).or_insert(next);
            edges.push(RoadEdge { from: u, to: v, cost: c, class, geom, reversed: u > v });
        }
    }
    let geoms = vec![Vec::new(); geom_of.len()];
    RoadGraph::build("synthetic", (0.0, 0.0), coords, edges, geoms, V_MAX)
}
