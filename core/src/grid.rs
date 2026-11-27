//! The terrain grid: 8-way movement, per-cell terrain cost, fixed-point integer edge costs.
use crate::graph::{Cost, Edge, EdgeChange, Graph, INF};

// ---- Palette: the one place to edit terrain costs (hundredths of a cost unit) ----
pub const WALL: u16 = 0;
pub const ROAD: u16 = 50;
pub const GRASS: u16 = 100;
pub const FOREST: u16 = 200;
pub const SWAMP: u16 = 400;
/// (name, cost, rgb) for every paintable terrain, in UI order.
pub const PALETTE: [(&str, u16, [u8; 3]); 5] = [
    ("road", ROAD, [190, 170, 120]),
    ("grass", GRASS, [120, 190, 100]),
    ("forest", FOREST, [40, 120, 60]),
    ("swamp", SWAMP, [110, 120, 150]),
    ("wall", WALL, [40, 40, 45]),
];
/// Smallest terrain cost the editor can ever produce; fixed for the whole session
/// so heuristics stay valid under edits.
pub const T_MIN: u64 = ROAD as u64;

/// Half step lengths: orthogonal 1.0 -> 500, diagonal sqrt(2) -> 707 (so a diagonal step is 1414).
pub const L_ORTH: u64 = 500;
pub const L_DIAG: u64 = 707;

pub const DIRS: [(i32, i32); 8] = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Grid {
    pub w: usize,
    pub h: usize,
    /// terrain cost per cell in hundredths; `WALL` (0) = impassable
    pub cells: Vec<u16>,
    /// If false (default), a diagonal step needs both orthogonal cells it passes to be passable.
    pub corner_cutting: bool,
}

impl Grid {
    pub fn new(w: usize, h: usize, fill: u16) -> Self {
        Grid { w, h, cells: vec![fill; w * h], corner_cutting: false }
    }
    pub fn id(&self, x: usize, y: usize) -> u32 {
        (y * self.w + x) as u32
    }
    pub fn xy(&self, id: u32) -> (usize, usize) {
        (id as usize % self.w, id as usize / self.w)
    }
    pub fn passable(&self, x: i32, y: i32) -> bool {
        x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h && self.cells[y as usize * self.w + x as usize] != WALL
    }
    pub fn terrain(&self, id: u32) -> u16 {
        self.cells[id as usize]
    }
    pub fn set(&mut self, x: usize, y: usize, t: u16) {
        self.cells[y * self.w + x] = t;
    }

    /// Cost of the step from (x,y) in direction `d`, or `None` if illegal.
    fn step_cost(&self, x: usize, y: usize, d: (i32, i32)) -> Option<Cost> {
        let (nx, ny) = (x as i32 + d.0, y as i32 + d.1);
        if !self.passable(nx, ny) {
            return None;
        }
        let ta = self.cells[y * self.w + x];
        if ta == WALL {
            return None;
        }
        let tb = self.cells[ny as usize * self.w + nx as usize];
        let diag = d.0 != 0 && d.1 != 0;
        if diag && !self.corner_cutting && !(self.passable(x as i32 + d.0, y as i32) && self.passable(x as i32, y as i32 + d.1)) {
            return None;
        }
        Some((ta as u64 + tb as u64) * if diag { L_DIAG } else { L_ORTH })
    }

    /// Cost of the edge between two vertices if they are legal neighbours.
    pub fn edge_between(&self, a: u32, b: u32) -> Option<Cost> {
        let (ax, ay) = self.xy(a);
        let (bx, by) = self.xy(b);
        let d = (bx as i32 - ax as i32, by as i32 - ay as i32);
        if d == (0, 0) || d.0.abs() > 1 || d.1.abs() > 1 {
            return None;
        }
        self.step_cost(ax, ay, d)
    }

    /// Octile distance times `T_MIN`, in edge-cost units. Admissible and consistent.
    pub fn octile(&self, a: u32, b: u32) -> Cost {
        let (ax, ay) = self.xy(a);
        let (bx, by) = self.xy(b);
        let dx = ax.abs_diff(bx) as u64;
        let dy = ay.abs_diff(by) as u64;
        T_MIN * (1000 * (dx.max(dy) - dx.min(dy)) + 1414 * dx.min(dy))
    }

    /// Heuristic towards `goal` that owns its data (usable with an owned graph).
    pub fn heuristic_owned(&self, goal: u32) -> impl Fn(u32) -> Cost + 'static {
        let w = self.w;
        move |u| {
            let (ax, ay) = (u as usize % w, u as usize / w);
            let (bx, by) = (goal as usize % w, goal as usize / w);
            let dx = ax.abs_diff(bx) as u64;
            let dy = ay.abs_diff(by) as u64;
            T_MIN * (1000 * (dx.max(dy) - dx.min(dy)) + 1414 * dx.min(dy))
        }
    }

    /// Heuristic closure towards `goal`.
    pub fn heuristic_to(&self, goal: u32) -> impl Fn(u32) -> Cost + '_ {
        move |u| self.octile(u, goal)
    }
}

pub struct GridEdges<'a> {
    grid: &'a Grid,
    x: usize,
    y: usize,
    i: usize,
}

impl Iterator for GridEdges<'_> {
    type Item = Edge;
    fn next(&mut self) -> Option<Edge> {
        while self.i < 8 {
            let d = DIRS[self.i];
            self.i += 1;
            if let Some(c) = self.grid.step_cost(self.x, self.y, d) {
                let to = ((self.y as i32 + d.1) as usize * self.grid.w + (self.x as i32 + d.0) as usize) as u32;
                return Some(Edge { to, cost: c });
            }
        }
        None
    }
}

impl Graph for Grid {
    type Iter<'a> = GridEdges<'a>;
    fn num_vertices(&self) -> usize {
        self.w * self.h
    }
    fn out_edges(&self, u: u32) -> GridEdges<'_> {
        let (x, y) = self.xy(u);
        GridEdges { grid: self, x, y, i: 0 }
    }
    /// Costs are symmetric, so in-edges equal out-edges.
    fn in_edges(&self, u: u32) -> GridEdges<'_> {
        self.out_edges(u)
    }
    fn coord(&self, u: u32) -> Option<(f64, f64)> {
        let (x, y) = self.xy(u);
        Some((x as f64, y as f64))
    }
}

/// True if any edge of `new` is cheaper than in `old` (cell cost lowered, wall removed, or
/// corner cutting switched on). Landmark tables built on `old` may then be inadmissible.
pub fn costs_decreased(old: &Grid, new: &Grid) -> bool {
    if new.corner_cutting && !old.corner_cutting {
        return true;
    }
    old.cells.iter().zip(&new.cells).any(|(&o, &n)| n != WALL && (o == WALL || n < o))
}

/// Directed edges whose cost differs between `old` and `new`, given the cells that were edited.
/// Looks at every edge touching the 3x3 block around each edited cell (this includes diagonals
/// whose corner-cutting status changed). If corner cutting itself was toggled, pass all cells.
pub fn diff_edges(old: &Grid, new: &Grid, changed: &[u32]) -> Vec<EdgeChange> {
    use std::collections::HashSet;
    assert_eq!((old.w, old.h), (new.w, new.h));
    let mut block: HashSet<u32> = HashSet::new();
    for &c in changed {
        let (x, y) = new.xy(c);
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                if nx >= 0 && ny >= 0 && (nx as usize) < new.w && (ny as usize) < new.h {
                    block.insert(new.id(nx as usize, ny as usize));
                }
            }
        }
    }
    let mut pairs: HashSet<(u32, u32)> = HashSet::new();
    for &u in &block {
        let (x, y) = new.xy(u);
        for d in DIRS {
            let (nx, ny) = (x as i32 + d.0, y as i32 + d.1);
            if nx >= 0 && ny >= 0 && (nx as usize) < new.w && (ny as usize) < new.h {
                let v = new.id(nx as usize, ny as usize);
                pairs.insert((u, v));
                pairs.insert((v, u));
            }
        }
    }
    let mut out: Vec<EdgeChange> = pairs
        .into_iter()
        .filter_map(|(u, v)| {
            let (o, n) = (old.edge_between(u, v).unwrap_or(INF), new.edge_between(u, v).unwrap_or(INF));
            (o != n).then_some(EdgeChange { u, v, old: o, new: n })
        })
        .collect();
    out.sort_by_key(|e| (e.u, e.v));
    out
}

impl Grid {
    /// Pairwise octile heuristic h(a, b) (times `T_MIN`) that owns its data.
    pub fn octile_fn(&self) -> impl Fn(u32, u32) -> Cost + 'static {
        let w = self.w;
        move |a, b| {
            let (ax, ay) = (a as usize % w, a as usize / w);
            let (bx, by) = (b as usize % w, b as usize / w);
            let dx = ax.abs_diff(bx) as u64;
            let dy = ay.abs_diff(by) as u64;
            T_MIN * (1000 * (dx.max(dy) - dx.min(dy)) + 1414 * dx.min(dy))
        }
    }
}
