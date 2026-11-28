//! Fog of war for the D* Lite scenario. The robot plans on a *known* map that starts as an
//! all-grass free-space assumption (unknown cells are taken to be passable) and learns the true
//! terrain only inside a sensor disc around itself. Terrain edits made by the user change the true
//! map; the robot notices them when they come within sensor range.
use crate::grid::{Grid, GRASS};

pub struct Fog {
    pub radius: u32,
    /// cells the sensor has covered at least once
    pub seen: Vec<bool>,
}

/// The initial belief: everything is grass, corner-cutting rule as in the true map.
pub fn blank_known(truth: &Grid) -> Grid {
    let mut k = Grid::new(truth.w, truth.h, GRASS);
    k.corner_cutting = truth.corner_cutting;
    k
}

impl Fog {
    pub fn new(w: usize, h: usize, radius: u32) -> Self {
        Fog { radius, seen: vec![false; w * h] }
    }

    /// Cells within the sensor disc around `at` (Euclidean, radius inclusive).
    pub fn disc(&self, truth: &Grid, at: u32) -> Vec<u32> {
        let (cx, cy) = truth.xy(at);
        let r = self.radius as i64;
        let mut out = Vec::new();
        for y in (cy as i64 - r).max(0)..=(cy as i64 + r).min(truth.h as i64 - 1) {
            for x in (cx as i64 - r).max(0)..=(cx as i64 + r).min(truth.w as i64 - 1) {
                let (dx, dy) = (x - cx as i64, y - cy as i64);
                if dx * dx + dy * dy <= r * r {
                    out.push(truth.id(x as usize, y as usize));
                }
            }
        }
        out
    }

    /// Look around from `at`: returns the updated belief and the cells whose belief changed
    /// (all cells if the corner-cutting rule changed). `known` itself is not modified.
    pub fn sense(&mut self, truth: &Grid, known: &Grid, at: u32) -> (Grid, Vec<u32>) {
        let mut next = known.clone();
        let toggled = next.corner_cutting != truth.corner_cutting;
        next.corner_cutting = truth.corner_cutting;
        let mut changed = Vec::new();
        for c in self.disc(truth, at) {
            self.seen[c as usize] = true;
            if next.cells[c as usize] != truth.cells[c as usize] {
                next.cells[c as usize] = truth.cells[c as usize];
                changed.push(c);
            }
        }
        if toggled {
            changed = (0..next.cells.len() as u32).collect();
        }
        (next, changed)
    }
}
