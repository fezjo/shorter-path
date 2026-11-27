//! Shortest-path algorithms behind a `Graph` abstraction. No GUI dependencies.
pub mod adaptive;
pub mod alt;
pub mod ara;
pub mod astar;
pub mod bidir;
pub mod cch;
pub mod ch;
pub mod dstar;
pub mod es;
pub mod gen;
pub mod graph;
pub mod mapfile;
pub mod phast;
pub mod phast_grid;
pub mod grid;
pub mod hpa;
pub mod hublabel;
pub mod jps;
pub mod rng;
pub mod roadnet;
pub mod search;
pub mod road;
pub mod rr;
pub mod traffic;

pub use search::{Mark, MarkKind, Search};
pub use graph::{Cost, Edge, EdgeChange, Graph, INF};
