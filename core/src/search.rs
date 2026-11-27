//! Common stepping interface so the GUI can animate any algorithm.
use crate::astar::Stats;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MarkKind {
    #[default]
    None,
    /// settled by the (forward) search
    Closed,
    /// in the (forward) queue
    Open,
    /// settled / queued by the backward search
    ClosedBack,
    OpenBack,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Mark {
    pub kind: MarkKind,
    /// 0..1, position in settle order (for gradients)
    pub t: f32,
}

pub trait Search {
    /// One unit of work (one expansion). Returns `false` when finished.
    fn step(&mut self) -> bool;
    fn finished(&self) -> bool;
    fn stats(&self) -> &Stats;
    /// Vertices of the path found so far (empty if none).
    fn path(&self) -> Vec<u32>;
    /// Fill `out` (resized to the vertex count) with per-vertex drawing marks.
    fn marks(&self, out: &mut Vec<Mark>);
    fn run(&mut self) {
        while self.step() {}
    }
}
