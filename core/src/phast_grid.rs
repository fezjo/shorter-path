//! Step-by-step PHAST / RPHAST for the grid visualizer (the algorithms themselves are in
//! `phast.rs`; this module animates them and reports the shared counters).
//!
//! Phase 1: the upward CH search from the source (one settled vertex per step).
//! Phase 2: the linear sweep in descending rank order, `d[v] = min(d[v], d[u] + w(u,v))` over the
//! incoming downward edges. For RPHAST the sweep covers only the restricted vertex set selected from
//! the targets. One sweep step finalizes one vertex.
use crate::astar::Stats;
use crate::ch::Ch;
use crate::graph::{Cost, INF};
use crate::grid::{Grid, WALL};
use crate::phast::{Phast, RphastTargets};
use crate::rng::Rng;
use crate::search::{Mark, MarkKind, Search};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;
use std::time::Instant;

/// Target set for RPHAST on a grid: `k` passable cells including `goal`; either random cells over
/// the whole map or (cluster) the cells nearest to the goal.
pub fn pick_targets(grid: &Grid, goal: u32, k: usize, cluster: bool, seed: u64) -> Vec<u32> {
    let passable: Vec<u32> = (0..grid.cells.len() as u32).filter(|&v| grid.cells[v as usize] != WALL).collect();
    let mut out = vec![goal];
    if cluster {
        let (gx, gy) = grid.xy(goal);
        let mut near: Vec<(i64, u32)> = passable
            .iter()
            .filter(|&&v| v != goal)
            .map(|&v| {
                let (x, y) = grid.xy(v);
                let (dx, dy) = (x as i64 - gx as i64, y as i64 - gy as i64);
                (dx * dx + dy * dy, v)
            })
            .collect();
        near.sort_unstable();
        out.extend(near.iter().take(k.saturating_sub(1)).map(|p| p.1));
    } else {
        let mut rng = Rng::new(seed);
        while out.len() < k.min(passable.len()) {
            let v = passable[rng.below(passable.len())];
            if !out.contains(&v) {
                out.push(v);
            }
        }
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    Upward,
    Sweep,
    Done,
}

pub struct PhastSearch {
    ch: Arc<Ch>,
    pub source: u32,
    /// `Some` = RPHAST
    pub sel: Option<RphastTargets>,
    /// the pane's goal; its distance is reported as `path_cost`
    goal: u32,
    phase: Phase,
    /// upward-settled vertices in settle order, and their upward distances
    settled: Vec<u32>,
    up_d: Vec<Cost>,
    up_pos: usize,
    up_pushed: u64,
    up_max_queue: u64,
    /// vertices to sweep, descending rank
    sweep: Vec<u32>,
    sweep_pos: usize,
    /// distances revealed so far
    pub d: Vec<Cost>,
    /// settle / sweep order index + 1 (0 = not yet)
    up_order: Vec<u32>,
    sweep_order: Vec<u32>,
    in_set: Vec<bool>,
    stats: Stats,
    started: Instant,
}

impl PhastSearch {
    /// `phast` must have been built from `ch`. `targets`: `None` = one-to-all.
    pub fn new(ch: Arc<Ch>, phast: &Phast, source: u32, goal: u32, targets: Option<&[u32]>) -> Self {
        let n = ch.n;
        let sel = targets.map(|t| phast.select(&ch, t));
        let sweep = match &sel {
            Some(s) => s.set.clone(),
            None => phast.order.clone(),
        };
        let mut in_set = vec![false; n];
        if sel.is_some() {
            for &v in &sweep {
                in_set[v as usize] = true;
            }
        }
        // phase 1 is a plain upward Dijkstra, run up front; the steps replay it
        let mut up_d = vec![INF; n];
        let mut heap = BinaryHeap::new();
        let mut settled = Vec::new();
        let mut done = vec![false; n];
        let (mut pushed, mut max_queue) = (1u64, 1u64);
        up_d[source as usize] = 0;
        heap.push(Reverse((0, source)));
        while let Some(Reverse((dv, v))) = heap.pop() {
            if done[v as usize] || dv > up_d[v as usize] {
                continue;
            }
            done[v as usize] = true;
            settled.push(v);
            for e in &ch.up_out[v as usize] {
                let nd = dv + e.cost;
                if nd < up_d[e.to as usize] {
                    up_d[e.to as usize] = nd;
                    heap.push(Reverse((nd, e.to)));
                    pushed += 1;
                    max_queue = max_queue.max(heap.len() as u64);
                }
            }
        }
        PhastSearch {
            ch,
            source,
            sel,
            goal,
            phase: Phase::Upward,
            settled,
            up_d,
            up_pos: 0,
            up_pushed: pushed,
            up_max_queue: max_queue,
            sweep,
            sweep_pos: 0,
            d: vec![INF; n],
            up_order: vec![0; n],
            sweep_order: vec![0; n],
            in_set,
            stats: Stats { path_cost: INF, ..Default::default() },
            started: Instant::now(),
        }
    }

    pub fn upward_settled(&self) -> usize {
        self.settled.len()
    }
    /// Number of vertices the sweep covers (all reachable-by-order vertices, or the RPHAST set).
    pub fn sweep_len(&self) -> usize {
        self.sweep.len()
    }
}

impl Search for PhastSearch {
    fn step(&mut self) -> bool {
        match self.phase {
            Phase::Upward => {
                if self.up_pos < self.settled.len() {
                    let v = self.settled[self.up_pos] as usize;
                    self.up_pos += 1;
                    self.d[v] = self.up_d[v];
                    self.up_order[v] = self.up_pos as u32;
                    self.stats.expanded += 1;
                    self.stats.relaxed += self.ch.up_out[v].len() as u64;
                }
                if self.up_pos >= self.settled.len() {
                    self.stats.pushed += self.up_pushed;
                    self.stats.max_queue = self.up_max_queue;
                    self.phase = Phase::Sweep;
                }
                true
            }
            Phase::Sweep => {
                if self.sweep_pos < self.sweep.len() {
                    let v = self.sweep[self.sweep_pos] as usize;
                    self.sweep_pos += 1;
                    let mut best = self.d[v];
                    for e in &self.ch.up_in[v] {
                        self.stats.relaxed += 1;
                        let c = self.d[e.to as usize].saturating_add(e.cost);
                        if c < best {
                            best = c;
                        }
                    }
                    self.d[v] = best;
                    self.sweep_order[v] = self.sweep_pos as u32;
                    self.stats.expanded += 1;
                }
                if self.sweep_pos >= self.sweep.len() {
                    self.phase = Phase::Done;
                    self.stats.path_cost = self.d[self.goal as usize];
                    self.stats.wall_time_us = self.started.elapsed().as_micros() as u64;
                    return false;
                }
                true
            }
            Phase::Done => false,
        }
    }
    fn finished(&self) -> bool {
        self.phase == Phase::Done
    }
    fn stats(&self) -> &Stats {
        &self.stats
    }
    /// A one-to-all search has no single path; the route to the goal is not reconstructed.
    fn path(&self) -> Vec<u32> {
        Vec::new()
    }
    fn marks(&self, out: &mut Vec<Mark>) {
        out.clear();
        out.resize(self.d.len(), Mark::default());
        let (nu, ns) = (self.settled.len().max(1) as f32, self.sweep.len().max(1) as f32);
        for (v, m) in out.iter_mut().enumerate() {
            if self.sweep_order[v] > 0 {
                *m = Mark { kind: MarkKind::ClosedBack, t: self.sweep_order[v] as f32 / ns };
            } else if self.up_order[v] > 0 {
                *m = Mark { kind: MarkKind::Closed, t: self.up_order[v] as f32 / nu };
            } else if self.in_set[v] {
                *m = Mark { kind: MarkKind::Open, t: 0.0 };
            }
        }
    }
    fn field(&self) -> Option<Vec<f32>> {
        Some(self.d.iter().map(|&d| if d < INF { d as f32 / 100_000.0 } else { f32::NAN }).collect())
    }
    fn info(&self) -> Vec<String> {
        let mut v = vec![format!(
            "{}: upward search {}/{} settled, sweep {}/{} vertices",
            if self.sel.is_some() { "RPHAST" } else { "PHAST" },
            self.up_pos,
            self.settled.len(),
            self.sweep_pos,
            self.sweep.len()
        )];
        if let Some(s) = &self.sel {
            v.push(format!("{} targets; restricted set {} of {} vertices (selection {} us)", s.targets.len(), s.set.len(), self.ch.n, s.selection_us));
        }
        v
    }
}
