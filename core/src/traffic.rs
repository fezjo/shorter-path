//! Simulated traffic for the city demo. Everything here is synthetic and deterministic given a seed
//! (the UI says so): there is no real-time traffic data behind it.
//!
//! * Congestion `c` in 0..=1 multiplies the travel time of an edge by up to 3 on arterial classes
//!   (trunk, primary, secondary), up to 2 on motorways and up to 1.5 on everything else. The effect is
//!   strongest near the city centre and decays outwards; every road segment also has a fixed random
//!   strength in 0.7..=1 so the picture is not a perfect disc.
//! * Incidents close a road segment (both directions, cost `INF`) or slow it down (x5).
//! * Costs never drop below the base cost, so "ALT built on the free-flow map" stays valid; ALT
//!   built while traffic was heavy goes stale when traffic eases (`costs_decreased`).
use crate::graph::{Cost, CsrGraph, EdgeChange, INF};
use crate::rng::Rng;
use crate::roadnet::RoadGraph;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Incident {
    Closed,
    Slowed,
}

pub const SLOWED_FACTOR: f64 = 5.0;

#[derive(Clone)]
pub struct TrafficModel {
    tails: Vec<u32>,
    /// road segment (geometry id) per edge; both directions share it
    geom: Vec<u32>,
    class: Vec<u8>,
    /// 0..=1, how strongly this edge feels congestion (centre proximity)
    strength: Vec<f32>,
    /// fixed per-segment random factor 0.7..=1
    jitter: Vec<f32>,
    by_geom: HashMap<u32, Vec<u32>>,
    pub incidents: HashMap<u32, Incident>,
    pub centre: (f64, f64),
}

fn max_factor(class: u8) -> f64 {
    match class {
        0 => 2.0,
        1..=3 => 3.0,
        _ => 1.5,
    }
}

/// Congestion over a simulated day, `t` in 0..=1: a morning and a (stronger) evening peak.
pub fn rush_hour(t: f64) -> f64 {
    let bump = |c: f64, w: f64| (-((t - c) / w).powi(2)).exp();
    (0.8 * bump(0.28, 0.07) + 1.0 * bump(0.72, 0.09)).min(1.0)
}

impl TrafficModel {
    pub fn new(rg: &RoadGraph, seed: u64) -> Self {
        let b = rg.bounds();
        Self::with_centre(rg, seed, ((b.0 + b.2) / 2.0, (b.1 + b.3) / 2.0))
    }

    pub fn with_centre(rg: &RoadGraph, seed: u64, centre: (f64, f64)) -> Self {
        use crate::graph::Graph;
        let g = &rg.graph;
        let m = g.num_edges();
        let tails = g.tails();
        let b = rg.bounds();
        let half_diag = (((b.2 - b.0).powi(2) + (b.3 - b.1).powi(2)).sqrt() / 2.0).max(1.0);
        let r0 = 0.35 * half_diag;
        let mut strength = Vec::with_capacity(m);
        let mut jitter = Vec::with_capacity(m);
        let mut geom = Vec::with_capacity(m);
        let mut by_geom: HashMap<u32, Vec<u32>> = HashMap::new();
        for (e, &tail) in tails.iter().enumerate() {
            let (a, c) = (g.coord(tail).unwrap(), g.coord(g.edge_head(e)).unwrap());
            let mid = ((a.0 + c.0) / 2.0, (a.1 + c.1) / 2.0);
            let r = ((mid.0 - centre.0).powi(2) + (mid.1 - centre.1).powi(2)).sqrt();
            strength.push((0.2 + 0.8 / (1.0 + (r / r0).powi(2))) as f32);
            let gid = rg.edge_geom[e] / 2;
            geom.push(gid);
            by_geom.entry(gid).or_default().push(e as u32);
            // keyed by segment, so both directions agree
            let mut rng = Rng::new(seed ^ (gid as u64).wrapping_mul(0x2545_F491_4F6C_DD1D));
            jitter.push((0.7 + 0.3 * rng.f64()) as f32);
        }
        TrafficModel { tails, geom, class: rg.edge_class.clone(), strength, jitter, by_geom, incidents: HashMap::new(), centre }
    }

    /// Travel-time multiplier of edge `e` at congestion level `c` (without incidents).
    pub fn factor(&self, e: usize, c: f64) -> f64 {
        1.0 + (max_factor(self.class[e]) - 1.0) * c.clamp(0.0, 1.0) * self.strength[e] as f64 * self.jitter[e] as f64
    }

    /// Cost of edge `e` under congestion `c` and the current incidents.
    pub fn cost(&self, g: &CsrGraph, e: usize, c: f64) -> Cost {
        let base = g.base_cost(e) as f64;
        match self.incidents.get(&self.geom[e]) {
            Some(Incident::Closed) => INF,
            Some(Incident::Slowed) => ((base * self.factor(e, c) * SLOWED_FACTOR).ceil() as Cost).max(1),
            None => ((base * self.factor(e, c)).ceil() as Cost).max(1),
        }
    }

    /// Set every edge of `g` to its traffic cost; returns the directed edges whose cost changed.
    pub fn apply(&self, g: &mut CsrGraph, c: f64) -> Vec<EdgeChange> {
        let mut changes = Vec::new();
        for e in 0..g.num_edges() {
            let new = self.cost(g, e, c);
            let old = g.cost(e);
            if new != old {
                g.set_cost(e, new);
                changes.push(EdgeChange { u: self.tails[e], v: g.edge_head(e), old, new });
            }
        }
        changes
    }

    /// Closed or slowed road segments, as edge ids (both directions).
    pub fn incident_edges(&self) -> Vec<usize> {
        self.incidents.keys().flat_map(|gid| self.by_geom[gid].iter().map(|&e| e as usize)).collect()
    }

    /// Add `k` random incidents (a fraction `closed_frac` are closures, the rest slowdowns), skipping
    /// minor roads. Returns the segments chosen.
    pub fn random_incidents(&mut self, rng: &mut Rng, k: usize, closed_frac: f64) -> Vec<u32> {
        let m = self.tails.len();
        let mut chosen = Vec::new();
        let mut tries = 0;
        while chosen.len() < k && tries < 10_000 && m > 0 {
            tries += 1;
            let e = rng.below(m);
            // bias towards roads that matter: primary and below only when nothing else is found
            if self.class[e] > 4 && tries < 5_000 {
                continue;
            }
            let gid = self.geom[e];
            if self.incidents.contains_key(&gid) {
                continue;
            }
            self.incidents.insert(gid, if rng.chance(closed_frac) { Incident::Closed } else { Incident::Slowed });
            chosen.push(gid);
        }
        chosen
    }

    /// Close the road segment of edge `e` (both directions).
    pub fn close_edge(&mut self, e: usize) {
        self.incidents.insert(self.geom[e], Incident::Closed);
    }

    pub fn clear_incidents(&mut self) {
        self.incidents.clear();
    }
}

/// Copy of the current edge costs, taken when a preprocessing structure (ALT) is built.
pub fn snapshot(g: &CsrGraph) -> Vec<Cost> {
    g.costs().to_vec()
}

/// True if any edge is now cheaper than it was in `snapshot`: landmark distances may then be too
/// large, i.e. the ALT potential can overestimate and is no longer admissible.
pub fn costs_decreased(snapshot: &[Cost], g: &CsrGraph) -> bool {
    snapshot.iter().zip(g.costs()).any(|(&old, &now)| now < old)
}
