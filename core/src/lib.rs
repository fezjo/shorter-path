//! Shortest-path algorithms behind a `Graph` abstraction. No GUI dependencies.
pub mod alt;
pub mod astar;
pub mod bidir;
pub mod cch;
pub mod ch;
pub mod dstar;
pub mod gen;
pub mod graph;
pub mod mapfile;
pub mod persist;
pub mod phast;
pub mod grid;
pub mod rng;
pub mod roadnet;
pub mod search;
pub mod road;
pub mod rr;
pub mod scaling;
pub mod traffic;

pub use search::{Mark, MarkKind, Search};
pub use graph::{Cost, Edge, EdgeChange, Graph, INF};
