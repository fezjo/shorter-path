//! Jump Point Search (Harabor and Grastien 2011) on a uniform-cost 8-way grid.
//!
//! JPS only works when every passable cell costs the same: it prunes neighbours that an equal-cost
//! path reaches anyway and jumps in straight and diagonal lines to the next cell with a forced
//! neighbour. With varied terrain those symmetric equal-cost paths do not exist and the pruning
//! is unsound, which is why the visualizer only offers it in "uniform terrain" mode.
//!
//! Grid model: this crate's default rule, a diagonal step needs both orthogonal cells passable (no
//! corner cutting, no squeezing). The paper's pruning rules are written for a model that allows
//! cutting a corner next to one obstacle; with the stricter rule used here a *forced neighbour*
//! only arises on straight moves (an obstacle diagonally behind and a free cell beside the
//! current cell), and a diagonal move has none; diagonal jump points come from the third condition
//! of Definition 2 (a straight jump from the cell finds a jump point). The tests check optimality
//! against Dijkstra on thousands of random queries.
use crate::astar::Stats;
use crate::graph::{Cost, INF};
use crate::grid::{Grid, WALL};
use crate::search::{Mark, MarkKind, Search};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;
use std::time::Instant;

const NONE: u32 = u32::MAX;

/// The common cost of passable cells if the grid is uniform (all passable cells equal), else `None`.
pub fn uniform_cost(grid: &Grid) -> Option<u16> {
    let mut it = grid.cells.iter().copied().filter(|&t| t != WALL);
    let first = it.next()?;
    it.all(|t| t == first).then_some(first)
}

/// Why JPS cannot run on this grid, if it cannot.
pub fn applicable(grid: &Grid) -> Result<(), String> {
    if grid.corner_cutting {
        return Err("JPS here needs corner cutting off (diagonal steps need both side cells free)".into());
    }
    if uniform_cost(grid).is_none() {
        return Err("JPS needs uniform terrain: every passable cell must cost the same (switch on \"uniform terrain\" in Map & edit)".into());
    }
    Ok(())
}

pub struct Jps {
    grid: Arc<Grid>,
    pub source: u32,
    pub target: u32,
    step_cost: Cost,
    diag_cost: Cost,
    t_unit: u64,
    pub g: Vec<Cost>,
    parent: Vec<u32>,
    /// direction of the jump that reached the vertex
    dir: Vec<(i8, i8)>,
    pub closed: Vec<bool>,
    order: Vec<u32>,
    /// cells passed over by jump scans
    pub scanned: Vec<bool>,
    /// total cells stepped over by all jump scans (with repeats)
    pub scan_steps: u64,
    heap: BinaryHeap<Reverse<(Cost, Cost, u32)>>,
    stats: Stats,
    done: bool,
    started: Instant,
}

impl Jps {
    /// Panics if `applicable` fails; check first.
    pub fn new(grid: Arc<Grid>, source: u32, target: u32) -> Self {
        applicable(&grid).expect("JPS needs a uniform grid without corner cutting");
        let t = uniform_cost(&grid).unwrap() as u64;
        let n = grid.cells.len();
        let mut s = Jps {
            grid,
            source,
            target,
            step_cost: t * 1000,
            diag_cost: t * 1414,
            t_unit: t,
            g: vec![INF; n],
            parent: vec![NONE; n],
            dir: vec![(0, 0); n],
            closed: vec![false; n],
            order: vec![0; n],
            scanned: vec![false; n],
            scan_steps: 0,
            heap: BinaryHeap::new(),
            stats: Stats { path_cost: INF, ..Default::default() },
            done: false,
            started: Instant::now(),
        };
        s.g[source as usize] = 0;
        s.push(source);
        s
    }

    fn h(&self, v: u32) -> Cost {
        let (ax, ay) = self.grid.xy(v);
        let (bx, by) = self.grid.xy(self.target);
        let (dx, dy) = (ax.abs_diff(bx) as u64, ay.abs_diff(by) as u64);
        self.t_unit * (1000 * (dx.max(dy) - dx.min(dy)) + 1414 * dx.min(dy))
    }

    fn push(&mut self, v: u32) {
        let g = self.g[v as usize];
        self.heap.push(Reverse((g + self.h(v), INF - g, v)));
        self.stats.pushed += 1;
        self.stats.max_queue = self.stats.max_queue.max(self.heap.len() as u64);
    }

    fn free(&self, x: i32, y: i32) -> bool {
        self.grid.passable(x, y)
    }

    /// Jump from (x,y) in direction (dx,dy); returns the jump point or `None`.
    fn jump(&mut self, mut x: i32, mut y: i32, dx: i32, dy: i32) -> Option<(i32, i32)> {
        loop {
            let (nx, ny) = (x + dx, y + dy);
            if !self.free(nx, ny) || (dx != 0 && dy != 0 && !(self.free(x + dx, y) && self.free(x, y + dy))) {
                return None;
            }
            self.scanned[self.grid.id(nx as usize, ny as usize) as usize] = true;
            self.scan_steps += 1;
            if self.grid.id(nx as usize, ny as usize) == self.target {
                return Some((nx, ny));
            }
            if dy == 0 {
                // straight move along x: forced neighbour = free cell beside n with an obstacle diagonally behind
                for sy in [-1, 1] {
                    if self.free(nx, ny + sy) && !self.free(nx - dx, ny + sy) {
                        return Some((nx, ny));
                    }
                }
            } else if dx == 0 {
                for sx in [-1, 1] {
                    if self.free(nx + sx, ny) && !self.free(nx + sx, ny - dy) {
                        return Some((nx, ny));
                    }
                }
            } else if self.jump(nx, ny, dx, 0).is_some() || self.jump(nx, ny, 0, dy).is_some() {
                return Some((nx, ny));
            }
            x = nx;
            y = ny;
        }
    }

    /// Directions worth trying from `u` given the direction it was reached in.
    fn directions(&self, u: u32) -> Vec<(i32, i32)> {
        let (x, y) = self.grid.xy(u);
        let (x, y) = (x as i32, y as i32);
        let (pdx, pdy) = (self.dir[u as usize].0 as i32, self.dir[u as usize].1 as i32);
        if u == self.source || (pdx == 0 && pdy == 0) {
            return crate::grid::DIRS.to_vec();
        }
        if pdy == 0 {
            let mut d = vec![(pdx, 0)];
            for sy in [-1, 1] {
                if self.free(x, y + sy) && !self.free(x - pdx, y + sy) {
                    d.push((0, sy));
                    d.push((pdx, sy));
                }
            }
            d
        } else if pdx == 0 {
            let mut d = vec![(0, pdy)];
            for sx in [-1, 1] {
                if self.free(x + sx, y) && !self.free(x + sx, y - pdy) {
                    d.push((sx, 0));
                    d.push((sx, pdy));
                }
            }
            d
        } else {
            vec![(pdx, 0), (0, pdy), (pdx, pdy)]
        }
    }

    pub fn finished(&self) -> bool {
        self.done
    }

    pub fn step(&mut self) -> bool {
        if self.done {
            return false;
        }
        loop {
            let Some(Reverse((f, _, u))) = self.heap.pop() else {
                self.finish();
                return false;
            };
            if self.closed[u as usize] || f != self.g[u as usize] + self.h(u) {
                continue;
            }
            self.closed[u as usize] = true;
            self.order[u as usize] = self.stats.expanded as u32;
            self.stats.expanded += 1;
            if u == self.target {
                self.stats.path_cost = self.g[u as usize];
                self.finish();
                return false;
            }
            let (ux, uy) = self.grid.xy(u);
            let gu = self.g[u as usize];
            for (dx, dy) in self.directions(u) {
                let Some((jx, jy)) = self.jump(ux as i32, uy as i32, dx, dy) else { continue };
                self.stats.relaxed += 1;
                let v = self.grid.id(jx as usize, jy as usize);
                let k = (jx - ux as i32).unsigned_abs().max((jy - uy as i32).unsigned_abs()) as u64;
                let nd = gu + k * if dx != 0 && dy != 0 { self.diag_cost } else { self.step_cost };
                if nd < self.g[v as usize] {
                    self.g[v as usize] = nd;
                    self.parent[v as usize] = u;
                    self.dir[v as usize] = (dx as i8, dy as i8);
                    self.closed[v as usize] = false;
                    self.push(v);
                }
            }
            return true;
        }
    }

    fn finish(&mut self) {
        self.done = true;
        self.stats.wall_time_us = self.started.elapsed().as_micros() as u64;
    }

    pub fn run(&mut self) {
        while self.step() {}
    }

    /// Path in cells (the jumps filled in).
    pub fn path(&self) -> Vec<u32> {
        if self.stats.path_cost >= INF {
            return Vec::new();
        }
        let mut chain = vec![self.target];
        let mut v = self.target;
        while v != self.source {
            v = self.parent[v as usize];
            chain.push(v);
        }
        chain.reverse();
        let mut out = vec![self.source];
        for w in chain.windows(2) {
            let (a, b) = (self.grid.xy(w[0]), self.grid.xy(w[1]));
            let (sx, sy) = ((b.0 as i32 - a.0 as i32).signum(), (b.1 as i32 - a.1 as i32).signum());
            let (mut x, mut y) = (a.0 as i32, a.1 as i32);
            while (x as usize, y as usize) != b {
                x += sx;
                y += sy;
                out.push(self.grid.id(x as usize, y as usize));
            }
        }
        out
    }
}

impl Search for Jps {
    fn step(&mut self) -> bool {
        Jps::step(self)
    }
    fn finished(&self) -> bool {
        self.done
    }
    fn stats(&self) -> &Stats {
        &self.stats
    }
    fn path(&self) -> Vec<u32> {
        Jps::path(self)
    }
    fn marks(&self, out: &mut Vec<Mark>) {
        out.clear();
        out.resize(self.g.len(), Mark::default());
        let total = self.stats.expanded.max(1) as f32;
        for (v, m) in out.iter_mut().enumerate() {
            if self.closed[v] {
                *m = Mark { kind: MarkKind::Closed, t: self.order[v] as f32 / total };
            } else if self.g[v] < INF {
                *m = Mark { kind: MarkKind::Open, t: 0.0 };
            } else if self.scanned[v] {
                *m = Mark { kind: MarkKind::ClosedBack, t: 0.3 };
            }
        }
    }
    fn info(&self) -> Vec<String> {
        let scanned = self.scanned.iter().filter(|&&b| b).count();
        vec![format!(
            "expanded = jump points popped; the jumps also scanned {} distinct cells ({} cell steps). Cell steps are the work JPS saves in queue operations but not in memory reads.",
            scanned, self.scan_steps
        )]
    }
}
