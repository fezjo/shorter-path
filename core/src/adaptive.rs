//! Adaptive A* (Koenig and Likhachev 2005): repeated searches to the *same goal*. After a search
//! that ends with cost `g*`, every expanded (closed) state gets the learned value
//! `h(s) = g* - g(s)`; unexpanded states keep their old h. The next search (any start) uses these
//! larger, still consistent, values.
//!
//! The guarantee holds while edge costs only *increase* (or stay). If any cost decreases below what
//! it was when some h was learned, the learned values can overestimate: the state is then *stale*
//! and we fall back to resetting h to the octile heuristic. (Generalized Adaptive A* repairs the
//! decrease case without throwing the values away; it is not implemented here.)
//!
//! Staleness is tracked per cell against the *envelope*: the cell-wise maximum cost over every map
//! on which something was learned (wall = infinite). h is sound iff the current map is cell-wise at
//! least the envelope, and corner cutting was not switched on since a learning run without it.
use crate::astar::{AStar, Stats};
use crate::graph::{Cost, INF};
use crate::grid::{Grid, WALL};
use crate::search::{Mark, Search};
use std::sync::{Arc, Mutex};

fn key(t: u16) -> u16 {
    if t == WALL {
        u16::MAX
    } else {
        t
    }
}

#[derive(Clone, Debug)]
pub struct AdaptRun {
    pub expanded: u64,
    pub path_cost: Cost,
    /// h was reset to octile right before this run
    pub reset_before: bool,
}

/// What persists between the searches of one goal.
pub struct AdaptiveState {
    pub w: usize,
    pub h_cells: usize,
    pub goal: u32,
    /// learned heuristic towards `goal`
    pub h: Vec<Cost>,
    env: Vec<u16>,
    env_cut_forbidden: bool,
    pub runs: Vec<AdaptRun>,
    pub resets: u32,
}

impl AdaptiveState {
    pub fn new(grid: &Grid, goal: u32) -> Self {
        let f = grid.heuristic_owned(goal);
        AdaptiveState {
            w: grid.w,
            h_cells: grid.h,
            goal,
            h: (0..(grid.w * grid.h) as u32).map(&f).collect(),
            env: vec![0; grid.w * grid.h],
            env_cut_forbidden: false,
            runs: Vec::new(),
            resets: 0,
        }
    }

    /// Same map size and goal, so h is meaningful at all.
    pub fn compatible(&self, grid: &Grid, goal: u32) -> bool {
        self.w == grid.w && self.h_cells == grid.h && self.goal == goal
    }

    /// A cost has decreased since something was learned: the learned h may be inadmissible.
    pub fn is_stale(&self, grid: &Grid) -> bool {
        (grid.corner_cutting && self.env_cut_forbidden) || grid.cells.iter().zip(&self.env).any(|(&t, &e)| key(t) < e)
    }

    /// Throw the learned values away (back to the octile heuristic); keeps the run history.
    pub fn reset(&mut self, grid: &Grid, goal: u32) {
        let runs = std::mem::take(&mut self.runs);
        let resets = self.resets + 1;
        *self = AdaptiveState::new(grid, goal);
        self.runs = runs;
        self.resets = resets;
    }

    /// Number of cells whose h is above the octile value.
    pub fn learned_cells(&self) -> usize {
        (0..self.h.len() as u32).filter(|&u| self.h[u as usize] > self.octile(u)).count()
    }

    fn octile(&self, u: u32) -> Cost {
        let (ax, ay) = (u as usize % self.w, u as usize / self.w);
        let (bx, by) = (self.goal as usize % self.w, self.goal as usize / self.w);
        let (dx, dy) = (ax.abs_diff(bx) as u64, ay.abs_diff(by) as u64);
        crate::grid::T_MIN * (1000 * (dx.max(dy) - dx.min(dy)) + 1414 * dx.min(dy))
    }
}

type Heur = Box<dyn Fn(u32) -> Cost>;

/// One search of the series. Learns into the shared state when it finishes.
pub struct AdaptiveAStar {
    inner: AStar<Arc<Grid>, Heur>,
    grid: Arc<Grid>,
    state: Arc<Mutex<AdaptiveState>>,
    learned: bool,
    reset_before: bool,
}

impl AdaptiveAStar {
    /// Starts the next search of the series. If the state is stale (a cost dropped) or belongs to
    /// another goal or map size, h is reset first.
    pub fn new(grid: Arc<Grid>, start: u32, goal: u32, state: Arc<Mutex<AdaptiveState>>) -> Self {
        let (hv, reset_before) = {
            let mut st = state.lock().unwrap();
            let reset = !st.compatible(&grid, goal) || st.is_stale(&grid);
            if reset {
                st.reset(&grid, goal);
            }
            (Arc::new(st.h.clone()), reset)
        };
        let h: Heur = Box::new(move |u| hv[u as usize]);
        AdaptiveAStar { inner: AStar::new(grid.clone(), start, goal, h), grid, state, learned: false, reset_before }
    }

    /// Whether h was reset right before this search (for tests and the UI).
    pub fn was_reset(&self) -> bool {
        self.reset_before
    }

    fn learn(&mut self) {
        self.learned = true;
        let st = &self.inner.stats;
        let mut s = self.state.lock().unwrap();
        s.runs.push(AdaptRun { expanded: st.expanded, path_cost: st.path_cost, reset_before: self.reset_before });
        if st.path_cost >= INF {
            return;
        }
        let gd = st.path_cost;
        for v in 0..self.inner.g.len() {
            if self.inner.closed[v] {
                let hn = gd - self.inner.g[v];
                if hn > s.h[v] {
                    s.h[v] = hn;
                }
            }
        }
        for (e, &t) in s.env.iter_mut().zip(&self.grid.cells) {
            *e = (*e).max(key(t));
        }
        s.env_cut_forbidden |= !self.grid.corner_cutting;
    }
}

impl Search for AdaptiveAStar {
    fn step(&mut self) -> bool {
        let r = self.inner.step();
        if !r && !self.learned {
            self.learn();
        }
        r
    }
    fn finished(&self) -> bool {
        self.inner.finished()
    }
    fn stats(&self) -> &Stats {
        &self.inner.stats
    }
    fn path(&self) -> Vec<u32> {
        self.inner.path()
    }
    fn marks(&self, out: &mut Vec<Mark>) {
        Search::marks(&self.inner, out)
    }
    /// Learned gain over the octile heuristic, in cost units; `NAN` where nothing was learned.
    fn field(&self) -> Option<Vec<f32>> {
        let s = self.state.lock().unwrap();
        Some(
            (0..s.h.len() as u32)
                .map(|u| {
                    let g = s.h[u as usize] - s.octile(u).min(s.h[u as usize]);
                    if g == 0 {
                        f32::NAN
                    } else {
                        g as f32 / 100_000.0
                    }
                })
                .collect(),
        )
    }
    fn info(&self) -> Vec<String> {
        let s = self.state.lock().unwrap();
        let mut v = vec![format!("learned h on {} cells; {} earlier search(es), {} reset(s)", s.learned_cells(), s.runs.len().saturating_sub(self.learned as usize), s.resets)];
        if self.reset_before {
            v.push("h was reset to octile before this search".into());
        }
        let from = s.runs.len().saturating_sub(8);
        for (i, r) in s.runs.iter().enumerate().skip(from) {
            v.push(format!("search {}: {} expanded{}", i + 1, r.expanded, if r.reset_before { " (h reset before)" } else { "" }));
        }
        v
    }
}
