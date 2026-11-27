//! Pruned landmark labeling / hub labels (Akiba, Iwata, Yoshida 2013), directed version.
//!
//! Vertices are processed in importance order. From the k-th vertex `r` (the *hub*) a pruned
//! Dijkstra runs forward (labelling `in`-labels: `r -> u`) and one backward (labelling `out`-labels:
//! `u -> r`). When the search reaches `u` at distance `d`, it is pruned if the labels built so far
//! already prove `dist(r, u) <= d` (resp. `dist(u, r) <= d`); otherwise `(k, d)` joins `u`'s label and
//! the search continues. Labels are therefore sorted by hub rank, and a query is a merge of the
//! sorted `out(s)` and `in(t)`: `min over common hubs h of d(s,h) + d(h,t)`.
//!
//! Every label entry also stores the neighbour towards the hub, so paths can be unpacked: the
//! parent of a labelled vertex was expanded in the same pruned search and therefore carries the
//! same hub.
use crate::astar::Stats;
use crate::ch::Ch;
use crate::graph::{Cost, Graph, INF};
use crate::rng::Rng;
use crate::search::{Mark, MarkKind, Search};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;
use std::time::Instant;

const NONE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    /// rank of the hub (0 = processed first = most important)
    pub hub: u32,
    pub dist: Cost,
    /// next vertex towards the hub (out-label) / previous vertex from the hub (in-label);
    /// `NONE` for the hub itself
    pub via: u32,
}

#[derive(Clone, Debug, Default)]
pub struct HlStats {
    pub build_us: u64,
    /// vertices reached by the pruned searches (including the pruned ones)
    pub visited: u64,
    pub pruned: u64,
    pub out_entries: u64,
    pub in_entries: u64,
}

#[derive(Clone)]
pub struct HubLabels {
    pub n: usize,
    /// rank -> vertex
    pub order: Vec<u32>,
    /// vertex -> rank
    pub rank: Vec<u32>,
    /// `out[v]`: hubs reachable from v, with d(v, hub)
    pub out: Vec<Vec<Entry>>,
    /// `inn[v]`: hubs that reach v, with d(hub, v)
    pub inn: Vec<Vec<Entry>>,
    pub stats: HlStats,
}

/// Importance by degree (in + out edges), ties broken pseudo-randomly with `seed`.
pub fn order_by_degree<G: Graph>(g: &G, seed: u64) -> Vec<u32> {
    let n = g.num_vertices();
    let mut rng = Rng::new(seed);
    let mut key: Vec<(Reverse<usize>, u64, u32)> = (0..n as u32).map(|v| (Reverse(g.out_edges(v).count() + g.in_edges(v).count()), rng.next_u64(), v)).collect();
    key.sort_unstable();
    key.into_iter().map(|k| k.2).collect()
}

/// Importance from a contraction hierarchy: highest rank first.
pub fn order_by_ch(ch: &Ch) -> Vec<u32> {
    let mut o: Vec<u32> = (0..ch.n as u32).collect();
    o.sort_unstable_by_key(|&v| Reverse(ch.rank[v as usize]));
    o
}

impl HubLabels {
    /// `order`: every vertex once, most important first.
    pub fn build<G: Graph>(g: &G, order: &[u32]) -> HubLabels {
        Self::build_with_progress(g, order, |_| {})
    }

    pub fn build_with_progress<G: Graph>(g: &G, order: &[u32], mut progress: impl FnMut(usize)) -> HubLabels {
        let n = g.num_vertices();
        assert_eq!(order.len(), n, "order must list every vertex");
        let t0 = Instant::now();
        let mut rank = vec![0u32; n];
        for (k, &v) in order.iter().enumerate() {
            rank[v as usize] = k as u32;
        }
        let mut out: Vec<Vec<Entry>> = vec![Vec::new(); n];
        let mut inn: Vec<Vec<Entry>> = vec![Vec::new(); n];
        let mut stats = HlStats::default();
        let mut tmp = vec![INF; n]; // hub rank -> distance, for the root's own label
        let mut dist = vec![INF; n];
        let mut parent = vec![NONE; n];
        for (k, &r) in order.iter().enumerate() {
            for backward in [false, true] {
                // root label values by hub rank: out[r] for the forward search (query r -> u), inn[r] for the backward one
                {
                    let own = if backward { &inn[r as usize] } else { &out[r as usize] };
                    for e in own {
                        tmp[e.hub as usize] = e.dist;
                    }
                }
                let mut touched: Vec<u32> = vec![r];
                dist[r as usize] = 0;
                parent[r as usize] = NONE;
                let mut heap = BinaryHeap::new();
                heap.push(Reverse((0u64, r)));
                while let Some(Reverse((d, u))) = heap.pop() {
                    if d > dist[u as usize] {
                        continue;
                    }
                    stats.visited += 1;
                    // pruning query over the labels of earlier hubs
                    let other = if backward { &out[u as usize] } else { &inn[u as usize] };
                    let mut best = INF;
                    for e in other {
                        let t = tmp[e.hub as usize];
                        if t < INF {
                            best = best.min(t + e.dist);
                        }
                    }
                    if best <= d {
                        stats.pruned += 1;
                        continue;
                    }
                    let entry = Entry { hub: k as u32, dist: d, via: parent[u as usize] };
                    if backward {
                        out[u as usize].push(entry);
                        stats.out_entries += 1;
                    } else {
                        inn[u as usize].push(entry);
                        stats.in_entries += 1;
                    }
                    let mut relax = |e: crate::graph::Edge| {
                        let nd = d + e.cost;
                        if nd < dist[e.to as usize] {
                            if dist[e.to as usize] >= INF {
                                touched.push(e.to);
                            }
                            dist[e.to as usize] = nd;
                            parent[e.to as usize] = u;
                            heap.push(Reverse((nd, e.to)));
                        }
                    };
                    if backward {
                        g.in_edges(u).for_each(&mut relax);
                    } else {
                        g.out_edges(u).for_each(&mut relax);
                    }
                }
                for v in touched {
                    dist[v as usize] = INF;
                    parent[v as usize] = NONE;
                }
                let own = if backward { &inn[r as usize] } else { &out[r as usize] };
                for e in own {
                    tmp[e.hub as usize] = INF;
                }
            }
            progress(k + 1);
        }
        stats.build_us = t0.elapsed().as_micros() as u64;
        HubLabels { n, order: order.to_vec(), rank, out, inn, stats }
    }

    /// `d(s, t)` as a merge of `out(s)` and `in(t)`: (distance, best hub rank, entries scanned).
    pub fn query(&self, s: u32, t: u32) -> (Cost, Option<u32>, u64) {
        let (a, b) = (&self.out[s as usize], &self.inn[t as usize]);
        let (mut i, mut j, mut scanned) = (0, 0, 0);
        let (mut best, mut hub) = (INF, None);
        while i < a.len() && j < b.len() {
            scanned += 1;
            match a[i].hub.cmp(&b[j].hub) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    let d = a[i].dist + b[j].dist;
                    if d < best {
                        best = d;
                        hub = Some(a[i].hub);
                    }
                    i += 1;
                    j += 1;
                }
            }
        }
        (best, hub, scanned)
    }

    fn find(list: &[Entry], hub: u32) -> Option<&Entry> {
        list.binary_search_by_key(&hub, |e| e.hub).ok().map(|i| &list[i])
    }

    /// Shortest path s -> t through hub rank `hub`, unpacked with the stored parents.
    pub fn path_via(&self, s: u32, t: u32, hub: u32) -> Vec<u32> {
        let mut p = vec![s];
        let mut v = s;
        while let Some(e) = Self::find(&self.out[v as usize], hub) {
            if e.via == NONE {
                break;
            }
            v = e.via;
            p.push(v);
        }
        let mut tail = Vec::new();
        let mut v = t;
        while v != self.order[hub as usize] {
            tail.push(v);
            match Self::find(&self.inn[v as usize], hub) {
                Some(e) if e.via != NONE => v = e.via,
                _ => break,
            }
        }
        tail.reverse();
        p.extend(tail);
        p
    }

    pub fn path(&self, s: u32, t: u32) -> Vec<u32> {
        match self.query(s, t) {
            (d, Some(h), _) if d < INF => self.path_via(s, t, h),
            _ => Vec::new(),
        }
    }

    pub fn avg_label_size(&self) -> f64 {
        (self.stats.out_entries + self.stats.in_entries) as f64 / (2 * self.n.max(1)) as f64
    }
    pub fn max_label_size(&self) -> usize {
        self.out.iter().chain(&self.inn).map(|l| l.len()).max().unwrap_or(0)
    }
    pub fn memory_bytes(&self) -> usize {
        (self.stats.out_entries + self.stats.in_entries) as usize * std::mem::size_of::<Entry>()
    }
}

/// A hub-label query as a stepping search: one step advances the merge of `out(s)` and `in(t)`
/// by one entry. `expanded` counts entries scanned, `relaxed` the sums `d(s,h) + d(h,t)` formed.
pub struct HubQuery {
    hl: Arc<HubLabels>,
    pub s: u32,
    pub t: u32,
    i: usize,
    j: usize,
    best: Cost,
    best_hub: Option<u32>,
    stats: Stats,
    done: bool,
    started: Instant,
    path: Vec<u32>,
}

impl HubQuery {
    pub fn new(hl: Arc<HubLabels>, s: u32, t: u32) -> Self {
        HubQuery { hl, s, t, i: 0, j: 0, best: INF, best_hub: None, stats: Stats { path_cost: INF, ..Default::default() }, done: false, started: Instant::now(), path: Vec::new() }
    }
}

impl Search for HubQuery {
    fn step(&mut self) -> bool {
        if self.done {
            return false;
        }
        let (a, b) = (&self.hl.out[self.s as usize], &self.hl.inn[self.t as usize]);
        if self.i < a.len() && self.j < b.len() {
            self.stats.expanded += 1;
            match a[self.i].hub.cmp(&b[self.j].hub) {
                std::cmp::Ordering::Less => self.i += 1,
                std::cmp::Ordering::Greater => self.j += 1,
                std::cmp::Ordering::Equal => {
                    self.stats.relaxed += 1;
                    let d = a[self.i].dist + b[self.j].dist;
                    if d < self.best {
                        self.best = d;
                        self.best_hub = Some(a[self.i].hub);
                    }
                    self.i += 1;
                    self.j += 1;
                }
            }
        }
        if self.i >= a.len() || self.j >= b.len() {
            self.done = true;
            self.stats.path_cost = self.best;
            if let Some(h) = self.best_hub {
                self.path = self.hl.path_via(self.s, self.t, h);
            }
            self.stats.wall_time_us = self.started.elapsed().as_micros() as u64;
            return false;
        }
        true
    }
    fn finished(&self) -> bool {
        self.done
    }
    fn stats(&self) -> &Stats {
        &self.stats
    }
    fn path(&self) -> Vec<u32> {
        self.path.clone()
    }
    /// Hubs of `out(s)` scanned so far = Closed, hubs of `in(t)` scanned = ClosedBack, the best hub so far = Open.
    fn marks(&self, out: &mut Vec<Mark>) {
        out.clear();
        out.resize(self.hl.n, Mark::default());
        let (a, b) = (&self.hl.out[self.s as usize], &self.hl.inn[self.t as usize]);
        for (k, e) in a.iter().take(self.i).enumerate() {
            out[self.hl.order[e.hub as usize] as usize] = Mark { kind: MarkKind::Closed, t: k as f32 / a.len().max(1) as f32 };
        }
        for (k, e) in b.iter().take(self.j).enumerate() {
            out[self.hl.order[e.hub as usize] as usize] = Mark { kind: MarkKind::ClosedBack, t: k as f32 / b.len().max(1) as f32 };
        }
        if let Some(h) = self.best_hub {
            out[self.hl.order[h as usize] as usize] = Mark { kind: MarkKind::Open, t: 0.0 };
        }
    }
    fn info(&self) -> Vec<String> {
        let a = &self.hl.out[self.s as usize];
        let b = &self.hl.inn[self.t as usize];
        let mut v = vec![format!("merge: |out(s)| = {}, |in(t)| = {}, positions {} / {}", a.len(), b.len(), self.i, self.j)];
        v.push(format!(
            "labels: avg {:.1} entries/vertex, max {}, {:.2} MB, built in {:.0} ms ({} visited, {} pruned)",
            self.hl.avg_label_size(),
            self.hl.max_label_size(),
            self.hl.memory_bytes() as f64 / 1e6,
            self.hl.stats.build_us as f64 / 1000.0,
            self.hl.stats.visited,
            self.hl.stats.pruned
        ));
        v
    }
}
