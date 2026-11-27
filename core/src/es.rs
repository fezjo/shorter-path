//! Even-Shiloach tree (1981): BFS levels from a fixed source of an *unweighted* graph under
//! deletions. A vertex whose last neighbour on the level above disappears drops a level (its level
//! number goes up by one), which may cascade to its neighbours. Total work over any sequence of
//! deletions is O(m * depth), against O(m) for every recomputation from scratch.
//!
//! On the grid: the graph is the passable cells with the usual 8-way edges (corner rule from the
//! grid), every edge counts 1 whatever the terrain; "level" is the number of steps from the source.
//! Deleting a cell (painting a wall) removes its edges and every diagonal for which it was a side
//! cell. Insertions (removing a wall) are not supported by the algorithm: `update` returns `None`
//! and the caller rebuilds.
use crate::astar::Stats;
use crate::graph::{Graph, INF};
use crate::grid::{diff_edges, Grid, WALL};
use crate::search::{Mark, MarkKind, Search};
use std::collections::VecDeque;
use std::time::Instant;

pub const UNREACHED: u32 = u32::MAX;

/// A vertex whose level changed, with the work counters at the moment it got its final level.
#[derive(Clone, Copy, Debug)]
pub struct LevelChange {
    pub cell: u32,
    pub old: u32,
    pub new: u32,
    /// vertices re-examined so far / edges scanned so far in this update
    pub reexamined: u64,
    pub scanned: u64,
}

#[derive(Clone, Debug, Default)]
pub struct EsWork {
    /// vertices taken from the queue and checked
    pub reexamined: u64,
    /// grid edges scanned while checking
    pub scanned: u64,
    pub pushed: u64,
    pub max_queue: u64,
    /// level increments (a vertex can drop several levels)
    pub increments: u64,
    pub us: u64,
}

pub struct EsTree {
    pub grid: Grid,
    pub source: u32,
    pub level: Vec<u32>,
}

impl EsTree {
    /// BFS from the source. Changes are listed in BFS order (old = `UNREACHED`).
    pub fn build(grid: &Grid, source: u32) -> (EsTree, Vec<LevelChange>, EsWork) {
        let t0 = Instant::now();
        let n = grid.cells.len();
        let mut level = vec![UNREACHED; n];
        let mut changes = Vec::new();
        let mut work = EsWork::default();
        let mut q = VecDeque::new();
        level[source as usize] = 0;
        q.push_back(source);
        while let Some(u) = q.pop_front() {
            work.reexamined += 1;
            changes.push(LevelChange { cell: u, old: UNREACHED, new: level[u as usize], reexamined: work.reexamined, scanned: work.scanned });
            for e in grid.out_edges(u) {
                work.scanned += 1;
                if level[e.to as usize] == UNREACHED {
                    level[e.to as usize] = level[u as usize] + 1;
                    q.push_back(e.to);
                    work.pushed += 1;
                }
            }
            work.max_queue = work.max_queue.max(q.len() as u64);
        }
        work.us = t0.elapsed().as_micros() as u64;
        (EsTree { grid: grid.clone(), source, level }, changes, work)
    }

    pub fn reachable(&self) -> usize {
        self.level.iter().filter(|&&l| l != UNREACHED).count()
    }

    /// True if `new` differs from the current grid only by deleted cells / more expensive edges
    /// (no wall removed, corner cutting not switched on).
    pub fn only_deletions(&self, new: &Grid) -> bool {
        new.w == self.grid.w
            && new.h == self.grid.h
            && (self.grid.corner_cutting || !new.corner_cutting)
            && self.grid.cells.iter().zip(&new.cells).all(|(&o, &n)| o == n || o != WALL)
    }

    /// Adopt `new` (see `only_deletions`), repairing the levels. Returns the cells whose level
    /// changed (final values) in the order they settled, and the work done.
    pub fn update(&mut self, new: &Grid) -> Option<(Vec<LevelChange>, EsWork)> {
        if !self.only_deletions(new) {
            return None;
        }
        let t0 = Instant::now();
        let changed: Vec<u32> = (0..new.cells.len() as u32).filter(|&v| new.cells[v as usize] != self.grid.cells[v as usize]).collect();
        if new.cells[self.source as usize] == WALL {
            return None;
        }
        let diff = diff_edges(&self.grid, new, &changed);
        if diff.iter().any(|e| e.old >= INF && e.new < INF) {
            return None; // an edge appeared: not a deletion (costs do not matter here, only existence)
        }
        self.grid = new.clone();
        let max_level = self.reachable() as u32; // no vertex can end deeper than the old reachable count
        let mut work = EsWork::default();
        let before = self.level.clone();
        let mut queue: VecDeque<u32> = VecDeque::new();
        let mut queued = vec![false; self.level.len()];
        let push = |v: u32, q: &mut VecDeque<u32>, queued: &mut Vec<bool>, work: &mut EsWork| {
            if !queued[v as usize] {
                queued[v as usize] = true;
                q.push_back(v);
                work.pushed += 1;
            }
        };
        // removed cells are gone
        for &c in &changed {
            if new.terrain(c) == WALL {
                self.level[c as usize] = UNREACHED;
            }
        }
        // heads of removed edges lose a possible parent
        for e in &diff {
            if e.new >= INF && new.terrain(e.v) != WALL {
                push(e.v, &mut queue, &mut queued, &mut work);
            }
        }
        let mut order: Vec<LevelChange> = Vec::new();
        let mut seen_change = vec![false; self.level.len()];
        while let Some(v) = queue.pop_front() {
            queued[v as usize] = false;
            work.max_queue = work.max_queue.max(queue.len() as u64 + 1);
            work.reexamined += 1;
            let lv = self.level[v as usize];
            if v == self.source || lv == UNREACHED {
                continue;
            }
            // does v still have a neighbour one level above?
            let mut has_parent = false;
            let mut any_finite = false;
            for e in self.grid.out_edges(v) {
                work.scanned += 1;
                let lu = self.level[e.to as usize];
                if lu != UNREACHED {
                    any_finite = true;
                    if lu + 1 == lv {
                        has_parent = true;
                        break;
                    }
                }
            }
            if has_parent {
                continue;
            }
            // lose a level: level goes up by one (unreachable if no neighbour is reachable or past the bound)
            work.increments += 1;
            let new_level = if any_finite && lv < max_level { lv + 1 } else { UNREACHED };
            self.level[v as usize] = new_level;
            if !seen_change[v as usize] {
                seen_change[v as usize] = true;
                order.push(LevelChange { cell: v, old: before[v as usize], new: new_level, reexamined: work.reexamined, scanned: work.scanned });
            }
            // v itself may need another increment, and the vertices below it lose a parent
            push(v, &mut queue, &mut queued, &mut work);
            for e in self.grid.out_edges(v) {
                if self.level[e.to as usize] != UNREACHED {
                    push(e.to, &mut queue, &mut queued, &mut work);
                }
            }
        }
        // report final values; vertices that were removed outright count as changed too
        for &c in &changed {
            if before[c as usize] != UNREACHED && !seen_change[c as usize] {
                seen_change[c as usize] = true;
                order.insert(0, LevelChange { cell: c, old: before[c as usize], new: UNREACHED, reexamined: 0, scanned: 0 });
            }
        }
        for ch in order.iter_mut() {
            ch.new = self.level[ch.cell as usize];
        }
        order.retain(|c| c.old != c.new);
        work.us = t0.elapsed().as_micros() as u64;
        Some((order, work))
    }

    /// A shortest (fewest steps) path from the source to `v` along level-1 neighbours.
    pub fn path_to(&self, v: u32) -> Vec<u32> {
        if self.level[v as usize] == UNREACHED {
            return Vec::new();
        }
        let mut p = vec![v];
        let mut x = v;
        while x != self.source {
            let l = self.level[x as usize];
            x = self.grid.out_edges(x).map(|e| e.to).find(|&u| self.level[u as usize] + 1 == l).expect("level invariant");
            p.push(x);
        }
        p.reverse();
        p
    }
}

/// Replays one build or one update as a stepping search: one step reveals one changed vertex.
/// `expanded` is the number of vertices re-examined, `relaxed` the edges scanned, as recorded
/// when each vertex got its final level.
pub struct EsSearch {
    /// levels before the update (all `UNREACHED` for a build)
    base: Vec<u32>,
    shown: Vec<u32>,
    changes: Vec<LevelChange>,
    pos: usize,
    total: EsWork,
    stats: Stats,
    /// level of the goal in the final tree
    goal: u32,
    goal_level: u32,
    path: Vec<u32>,
    pub kind: &'static str,
    pub reachable: usize,
    /// vertices a BFS from scratch would visit (for comparison)
    pub rebuild_cost: u64,
    started: Instant,
}

impl EsSearch {
    pub fn new(base: Vec<u32>, tree: &EsTree, changes: Vec<LevelChange>, work: EsWork, kind: &'static str, goal: u32) -> Self {
        let rebuild_cost = tree.reachable() as u64;
        let goal_level = tree.level[goal as usize];
        let path = tree.path_to(goal);
        EsSearch {
            shown: base.clone(),
            base,
            changes,
            pos: 0,
            total: work,
            stats: Stats { path_cost: INF, ..Default::default() },
            goal,
            goal_level,
            path,
            kind,
            reachable: tree.reachable(),
            rebuild_cost,
            started: Instant::now(),
        }
    }
    pub fn goal_level(&self) -> Option<u32> {
        (self.goal_level != UNREACHED).then_some(self.goal_level)
    }
    pub fn changed_count(&self) -> usize {
        self.changes.len()
    }
}

impl Search for EsSearch {
    fn step(&mut self) -> bool {
        if self.pos < self.changes.len() {
            let c = self.changes[self.pos];
            self.pos += 1;
            self.shown[c.cell as usize] = c.new;
            self.stats.expanded = c.reexamined.max(self.pos as u64);
            self.stats.relaxed = c.scanned;
        }
        if self.pos >= self.changes.len() {
            self.stats.expanded = self.total.reexamined;
            self.stats.relaxed = self.total.scanned;
            self.stats.pushed = self.total.pushed;
            self.stats.max_queue = self.total.max_queue;
            self.stats.wall_time_us = self.total.us.max(self.started.elapsed().as_micros() as u64);
            return false;
        }
        true
    }
    fn finished(&self) -> bool {
        self.pos >= self.changes.len()
    }
    fn stats(&self) -> &Stats {
        &self.stats
    }
    /// fewest-steps path to the goal (the metric is steps, not terrain cost)
    fn path(&self) -> Vec<u32> {
        if self.finished() {
            self.path.clone()
        } else {
            Vec::new()
        }
    }
    /// vertices whose level changed in this update (the cascade), in the order they settled
    fn marks(&self, out: &mut Vec<Mark>) {
        out.clear();
        out.resize(self.base.len(), Mark::default());
        let n = self.changes.len().max(1) as f32;
        for (i, c) in self.changes.iter().take(self.pos).enumerate() {
            out[c.cell as usize] = Mark { kind: MarkKind::Closed, t: i as f32 / n };
        }
    }
    fn field(&self) -> Option<Vec<f32>> {
        Some(self.shown.iter().map(|&l| if l == UNREACHED { f32::NAN } else { l as f32 }).collect())
    }
    fn info(&self) -> Vec<String> {
        let mut v = vec![format!(
            "{}: {} vertices changed level; re-examined {}, scanned {} edges, {} level increments (a BFS from scratch visits {} vertices)",
            self.kind,
            self.changes.len(),
            self.total.reexamined,
            self.total.scanned,
            self.total.increments,
            self.rebuild_cost
        )];
        v.push(match self.goal_level() {
            Some(l) => format!("level of the goal: {l} steps ({} cells reachable)", self.reachable),
            None => format!("goal unreachable ({} cells reachable)", self.reachable),
        });
        let _ = self.goal;
        v
    }
}
