//! D* Lite scenario: a robot walks toward the goal while the user edits terrain. After each edit
//! batch D* Lite repairs its search and, in parallel, A* is run from scratch from the robot's
//! cell, so the two can be compared.
use spcore::astar::astar;
use spcore::dstar::DStarLite;
use spcore::graph::{Cost, Graph, INF};
use spcore::grid::*;

pub struct Batch {
    pub dstar: u64,
    pub astar: u64,
    pub cells: usize,
}

pub struct Scenario {
    pub dstar: DStarLite<Grid>,
    pub robot: u32,
    pub trail: Vec<u32>,
    pub init_dstar: u64,
    pub init_astar: u64,
    pub log: Vec<Batch>,
    pub d_total: u64,
    pub a_total: u64,
    pub walked: Cost,
    pub running: bool,
    pub rate: f32,
    pub accum: f32,
}

impl Scenario {
    pub fn new(grid: &Grid, start: u32, goal: u32) -> Self {
        let mut dstar = DStarLite::new(grid.clone(), start, goal, grid.octile_fn());
        dstar.compute_shortest_path();
        let init_astar = astar(grid, start, goal, grid.heuristic_to(goal)).stats.expanded;
        Scenario {
            init_dstar: dstar.stats.expanded,
            init_astar,
            dstar,
            robot: start,
            trail: vec![start],
            log: Vec::new(),
            d_total: 0,
            a_total: 0,
            walked: 0,
            running: false,
            rate: 8.0,
            accum: 0.0,
        }
    }

    pub fn compatible(&self, grid: &Grid) -> bool {
        let g = self.dstar.graph();
        g.w == grid.w && g.h == grid.h
    }

    pub fn arrived(&self) -> bool {
        self.robot == self.dstar.goal
    }

    pub fn no_path(&self) -> bool {
        self.dstar.start_distance() >= INF
    }

    /// Cells that differ between the user's map and what D* Lite last saw.
    fn changed_cells(&self, grid: &Grid) -> Vec<u32> {
        let g = self.dstar.graph();
        if g.corner_cutting != grid.corner_cutting {
            return (0..grid.cells.len() as u32).collect();
        }
        g.cells.iter().zip(&grid.cells).enumerate().filter(|(_, (a, b))| a != b).map(|(i, _)| i as u32).collect()
    }

    pub fn pending(&self, grid: &Grid) -> usize {
        self.changed_cells(grid).len()
    }

    /// One robot step, then the "scan": apply pending edits to D* Lite and compare with A*.
    pub fn tick(&mut self, grid: &Grid) {
        if self.arrived() {
            self.running = false;
            return;
        }
        if let Some(nx) = self.dstar.next_step() {
            self.walked += self.dstar.graph().edge_cost(self.robot, nx).unwrap_or(0);
            self.dstar.move_to(nx);
            self.robot = nx;
            self.trail.push(nx);
        }
        let cells = self.changed_cells(grid);
        if cells.is_empty() {
            return;
        }
        let old = std::mem::replace(self.dstar.graph_mut(), grid.clone());
        let changes = diff_edges(&old, grid, &cells);
        self.dstar.update_edges(&changes);
        let before = self.dstar.stats.expanded;
        self.dstar.compute_shortest_path();
        let d = self.dstar.stats.expanded - before;
        let a = astar(grid, self.robot, self.dstar.goal, grid.heuristic_to(self.dstar.goal)).stats.expanded;
        self.d_total += d;
        self.a_total += a;
        self.log.push(Batch { dstar: d, astar: a, cells: cells.len() });
        if self.arrived() {
            self.running = false;
        }
    }
}
