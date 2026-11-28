//! D* Lite scenario: a robot walks toward the goal while the user edits terrain. After each edit
//! batch D* Lite repairs its search and, in parallel, A* is run from scratch from the robot's
//! cell, so the two can be compared.
use spcore::astar::astar;
use spcore::dstar::DStarLite;
use spcore::fog::{blank_known, Fog};
use spcore::graph::{Cost, Graph, INF};
use spcore::grid::*;

pub struct Batch {
    pub dstar: u64,
    pub astar: u64,
    pub cells: usize,
}

pub struct Scenario {
    pub dstar: DStarLite<Grid>,
    /// fog of war: the robot plans on a belief map and senses the true one (`grid`) within a radius
    pub fog: Option<Fog>,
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
    /// `fog_radius`: `None` = the robot knows the whole map; `Some(r)` = it knows only what its
    /// sensor has covered (unknown cells are assumed to be grass).
    pub fn new(grid: &Grid, start: u32, goal: u32, fog_radius: Option<u32>) -> Self {
        let mut fog = fog_radius.map(|r| Fog::new(grid.w, grid.h, r));
        let known = match &mut fog {
            Some(f) => {
                let (k, _) = f.sense(grid, &blank_known(grid), start);
                k
            }
            None => grid.clone(),
        };
        let mut dstar = DStarLite::new(known.clone(), start, goal, grid.octile_fn());
        dstar.compute_shortest_path();
        let init_astar = astar(&known, start, goal, known.heuristic_to(goal)).stats.expanded;
        Scenario {
            init_dstar: dstar.stats.expanded,
            init_astar,
            dstar,
            fog,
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

    /// What the robot would learn right now: the new belief and the cells that changed in it.
    fn observe(&mut self, truth: &Grid) -> (Grid, Vec<u32>) {
        let known = self.dstar.graph();
        match &mut self.fog {
            None => {
                let changed = if known.corner_cutting != truth.corner_cutting {
                    (0..truth.cells.len() as u32).collect()
                } else {
                    known.cells.iter().zip(&truth.cells).enumerate().filter(|(_, (a, b))| a != b).map(|(i, _)| i as u32).collect()
                };
                (truth.clone(), changed)
            }
            Some(f) => f.sense(truth, known, self.robot),
        }
    }

    /// Edits (or newly visible cells) the robot has not taken into account yet.
    pub fn pending(&self, grid: &Grid) -> usize {
        let known = self.dstar.graph();
        match &self.fog {
            None => known.cells.iter().zip(&grid.cells).filter(|(a, b)| a != b).count() + (known.corner_cutting != grid.corner_cutting) as usize,
            Some(f) => f.disc(grid, self.robot).iter().filter(|&&c| known.cells[c as usize] != grid.cells[c as usize]).count(),
        }
    }

    /// Apply what the robot senses to D* Lite and compare with A* on the same belief.
    fn scan(&mut self, truth: &Grid) {
        let (next, cells) = self.observe(truth);
        if cells.is_empty() {
            return;
        }
        let old = std::mem::replace(self.dstar.graph_mut(), next.clone());
        let changes = diff_edges(&old, &next, &cells);
        self.dstar.update_edges(&changes);
        let before = self.dstar.stats.expanded;
        self.dstar.compute_shortest_path();
        let d = self.dstar.stats.expanded - before;
        let a = astar(&next, self.robot, self.dstar.goal, next.heuristic_to(self.dstar.goal)).stats.expanded;
        self.d_total += d;
        self.a_total += a;
        self.log.push(Batch { dstar: d, astar: a, cells: cells.len() });
    }

    /// One robot step. The robot first looks around (edits within sensor range become known before
    /// it commits to a step), moves, then looks again.
    pub fn tick(&mut self, grid: &Grid) {
        if self.arrived() {
            self.running = false;
            return;
        }
        self.scan(grid);
        if let Some(nx) = self.dstar.next_step() {
            self.walked += self.dstar.graph().edge_cost(self.robot, nx).unwrap_or(0);
            self.dstar.move_to(nx);
            self.robot = nx;
            self.trail.push(nx);
        }
        self.scan(grid);
        if self.arrived() {
            self.running = false;
        }
    }
}
