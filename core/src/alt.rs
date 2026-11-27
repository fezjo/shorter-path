//! ALT: A* with landmarks and the triangle inequality, for directed graphs.
//! Lower bound for target t: max over landmarks l of max(d(u,l) - d(t,l), d(l,t) - d(l,u)).
//! On symmetric graphs (the grid) both distance tables coincide and only one is stored.
use crate::astar::sssp;
use crate::graph::{Cost, Graph, INF};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LandmarkStrategy {
    /// repeatedly add the vertex farthest from the landmarks chosen so far
    Farthest,
    /// cut the map into k pie slices around the centre; farthest-from-centre vertex of each
    Planar,
}

pub struct Alt {
    pub landmarks: Vec<u32>,
    /// `from[i][v]` = d(landmark i, v)
    from: Vec<Vec<Cost>>,
    /// `to[i][v]` = d(v, landmark i); `None` if the graph is symmetric (then equals `from`)
    to: Option<Vec<Vec<Cost>>>,
    pub preprocessing_us: u64,
    pub strategy: LandmarkStrategy,
}

impl Alt {
    /// `symmetric`: promise that d(u,v) = d(v,u) (true for `Grid`).
    pub fn build<G: Graph>(graph: &G, k: usize, strategy: LandmarkStrategy, symmetric: bool) -> Self {
        let t0 = Instant::now();
        let n = graph.num_vertices();
        let mut landmarks: Vec<u32> = Vec::new();
        let mut from: Vec<Vec<Cost>> = Vec::new();
        let mut to: Vec<Vec<Cost>> = Vec::new();
        let add = |lm: u32, landmarks: &mut Vec<u32>, from: &mut Vec<Vec<Cost>>, to: &mut Vec<Vec<Cost>>| {
            landmarks.push(lm);
            from.push(sssp(graph, lm, false));
            if !symmetric {
                to.push(sssp(graph, lm, true));
            }
        };
        // a vertex with at least one edge, to start from
        let first = (0..n as u32).find(|&v| graph.out_edges(v).next().is_some());
        if let (Some(first), true) = (first, k > 0) {
            match strategy {
                LandmarkStrategy::Farthest => {
                    // seed: farthest reachable vertex from `first`
                    let d0 = sssp(graph, first, false);
                    let seed = (0..n).filter(|&v| d0[v] < INF).max_by_key(|&v| d0[v]).unwrap() as u32;
                    add(seed, &mut landmarks, &mut from, &mut to);
                    // min distance (either direction) to the chosen set
                    let mut mind: Vec<Cost> = from[0].clone();
                    while landmarks.len() < k {
                        let next = (0..n).filter(|&v| mind[v] < INF && mind[v] > 0).max_by_key(|&v| mind[v]);
                        let Some(next) = next else { break };
                        add(next as u32, &mut landmarks, &mut from, &mut to);
                        let last = from.last().unwrap();
                        for v in 0..n {
                            mind[v] = mind[v].min(last[v]);
                        }
                    }
                }
                LandmarkStrategy::Planar => {
                    let coords: Vec<Option<(f64, f64)>> = (0..n as u32).map(|v| graph.coord(v)).collect();
                    let pts: Vec<(usize, (f64, f64))> = coords.iter().enumerate().filter_map(|(v, c)| c.map(|c| (v, c))).collect();
                    let cx = pts.iter().map(|p| p.1 .0).sum::<f64>() / pts.len() as f64;
                    let cy = pts.iter().map(|p| p.1 .1).sum::<f64>() / pts.len() as f64;
                    // centre vertex: nearest connected vertex to the centroid
                    let centre = pts
                        .iter()
                        .filter(|(v, _)| graph.out_edges(*v as u32).next().is_some())
                        .min_by(|a, b| {
                            let da = (a.1 .0 - cx).powi(2) + (a.1 .1 - cy).powi(2);
                            let db = (b.1 .0 - cx).powi(2) + (b.1 .1 - cy).powi(2);
                            da.partial_cmp(&db).unwrap()
                        })
                        .map(|p| p.0 as u32)
                        .unwrap();
                    let dc = sssp(graph, centre, false);
                    let mut best: Vec<Option<(Cost, u32)>> = vec![None; k];
                    for &(v, (x, y)) in &pts {
                        if dc[v] >= INF {
                            continue;
                        }
                        let ang = (y - cy).atan2(x - cx); // -pi..pi
                        let sector = (((ang + std::f64::consts::PI) / (2.0 * std::f64::consts::PI)) * k as f64) as usize;
                        let sector = sector.min(k - 1);
                        if best[sector].is_none_or(|b| dc[v] > b.0) {
                            best[sector] = Some((dc[v], v as u32));
                        }
                    }
                    for b in best.into_iter().flatten() {
                        add(b.1, &mut landmarks, &mut from, &mut to);
                    }
                }
            }
        }
        Alt {
            landmarks,
            from,
            to: if symmetric { None } else { Some(to) },
            preprocessing_us: t0.elapsed().as_micros() as u64,
            strategy,
        }
    }

    /// Raw tables for persistence: (`from`, `to`), `to` is `None` on symmetric graphs.
    pub fn tables(&self) -> (&[Vec<Cost>], Option<&[Vec<Cost>]>) {
        (&self.from, self.to.as_deref())
    }

    pub fn from_parts(landmarks: Vec<u32>, from: Vec<Vec<Cost>>, to: Option<Vec<Vec<Cost>>>, preprocessing_us: u64, strategy: LandmarkStrategy) -> Self {
        Alt { landmarks, from, to, preprocessing_us, strategy }
    }

    fn d_to(&self, i: usize, v: usize) -> Cost {
        match &self.to {
            Some(t) => t[i][v],
            None => self.from[i][v],
        }
    }

    /// Lower bound on d(u, t); `INF` if the landmarks prove `t` unreachable from `u`.
    pub fn lower_bound(&self, u: u32, t: u32) -> Cost {
        let (u, t) = (u as usize, t as usize);
        let mut best = 0;
        for i in 0..self.landmarks.len() {
            // d(u,l) - d(t,l) <= d(u,t). If t reaches l but u does not, u cannot reach t.
            let (dul, dtl) = (self.d_to(i, u), self.d_to(i, t));
            if dtl < INF {
                if dul >= INF {
                    return INF;
                }
                if dul > dtl + best {
                    best = dul - dtl;
                }
            }
            // d(l,t) - d(l,u) <= d(u,t). If l reaches u but not t, u cannot reach t.
            let (dlt, dlu) = (self.from[i][t], self.from[i][u]);
            if dlu < INF {
                if dlt >= INF {
                    return INF;
                }
                if dlt > dlu + best {
                    best = dlt - dlu;
                }
            }
        }
        best
    }

    /// Potential towards `t`, combined (max) with a base heuristic. Max of consistent
    /// potentials is consistent.
    pub fn heuristic(self: &Arc<Self>, t: u32, base: impl Fn(u32) -> Cost + 'static) -> impl Fn(u32) -> Cost {
        let me = Arc::clone(self);
        move |u| me.lower_bound(u, t).max(base(u))
    }

    /// Approximate memory in bytes.
    pub fn memory_bytes(&self) -> usize {
        let one = self.from.iter().map(|v| v.len() * 8).sum::<usize>();
        one + self.to.as_ref().map_or(0, |t| t.iter().map(|v| v.len() * 8).sum())
    }
}
