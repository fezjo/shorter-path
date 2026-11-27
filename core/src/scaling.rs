//! Cross-city scaling measurement (demo 2): the same random queries with Dijkstra, bidirectional
//! Dijkstra, A* (geographic), ALT16 and CH on one graph, plus preprocessing time and memory.
//! Results are cached as a small TSV file so the GUI can show them without recomputing.
use crate::alt::{Alt, LandmarkStrategy};
use crate::astar::{astar, dijkstra};
use crate::bidir::bidirectional;
use crate::ch::{ch_query, Ch, ChParams};
use crate::graph::Graph;
use crate::rng::Rng;
use crate::roadnet::{cache_dir, RoadGraph};
use std::sync::Arc;
use std::time::Instant;

/// CH is skipped above this many vertices.
pub const MAX_CH_VERTICES: usize = 1_500_000;
pub const ALGO_NAMES: [&str; 5] = ["Dijkstra", "bidirectional", "A* (geographic)", "ALT16", "CH"];

#[derive(Clone, Debug, PartialEq)]
pub struct ScalingRow {
    pub name: String,
    pub vertices: usize,
    pub edges: usize,
    pub queries: usize,
    /// average per query; `NaN` if the algorithm was skipped
    pub expanded: [f64; 5],
    pub us: [f64; 5],
    pub alt_ms: f64,
    pub alt_mb: f64,
    pub ch_ms: f64,
    pub ch_mb: f64,
}

/// `progress(done_queries)` after every query. All five answers must agree (asserted).
pub fn measure(name: &str, rg: &RoadGraph, queries: usize, seed: u64, mut progress: impl FnMut(usize)) -> ScalingRow {
    let g = &rg.graph;
    let n = g.num_vertices();
    let t = Instant::now();
    let alt = Arc::new(Alt::build(g, 16, LandmarkStrategy::Farthest, false));
    let alt_ms = t.elapsed().as_secs_f64() * 1e3;
    let alt_mb = alt.memory_bytes() as f64 / 1e6;
    let t = Instant::now();
    let ch = (n <= MAX_CH_VERTICES).then(|| Arc::new(Ch::build(g, ChParams::default())));
    let ch_ms = if ch.is_some() { t.elapsed().as_secs_f64() * 1e3 } else { f64::NAN };
    let ch_mb = ch.as_ref().map_or(f64::NAN, |c| c.memory_bytes() as f64 / 1e6);
    let mut rng = Rng::new(seed);
    let (mut exp, mut us) = ([0f64; 5], [0f64; 5]);
    for q in 0..queries {
        let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
        let base = dijkstra(g, s, t);
        let mut rs = vec![base.clone(), bidirectional(g, s, t), astar(g, s, t, rg.geo_heuristic(t)), astar(g, s, t, alt.heuristic(t, |_| 0))];
        if let Some(c) = &ch {
            rs.push(ch_query(c, s, t, true));
        }
        for (i, r) in rs.iter().enumerate() {
            assert_eq!(r.cost, base.cost, "{} disagrees on {s}->{t}", ALGO_NAMES[i]);
            exp[i] += r.stats.expanded as f64;
            us[i] += r.stats.wall_time_us as f64;
        }
        progress(q + 1);
    }
    let k = queries.max(1) as f64;
    let mut row = ScalingRow { name: name.into(), vertices: n, edges: g.num_edges(), queries, expanded: exp.map(|x| x / k), us: us.map(|x| x / k), alt_ms, alt_mb, ch_ms, ch_mb };
    if ch.is_none() {
        row.expanded[4] = f64::NAN;
        row.us[4] = f64::NAN;
    }
    row
}

pub fn cache_path() -> std::path::PathBuf {
    cache_dir().join("scaling.tsv")
}

pub fn save(rows: &[ScalingRow]) -> std::io::Result<()> {
    let mut s = String::new();
    for r in rows {
        let mut f = vec![r.name.clone(), r.vertices.to_string(), r.edges.to_string(), r.queries.to_string()];
        f.extend(r.expanded.iter().chain(r.us.iter()).map(|x| x.to_string()));
        f.extend([r.alt_ms, r.alt_mb, r.ch_ms, r.ch_mb].iter().map(|x| x.to_string()));
        s.push_str(&f.join("\t"));
        s.push('\n');
    }
    std::fs::create_dir_all(cache_dir())?;
    std::fs::write(cache_path(), s)
}

pub fn load() -> Vec<ScalingRow> {
    let Ok(text) = std::fs::read_to_string(cache_path()) else { return Vec::new() };
    text.lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            if f.len() != 4 + 10 + 4 {
                return None;
            }
            let num = |i: usize| f[i].parse::<f64>().ok();
            let mut expanded = [0.0; 5];
            let mut us = [0.0; 5];
            for i in 0..5 {
                expanded[i] = num(4 + i)?;
                us[i] = num(9 + i)?;
            }
            Some(ScalingRow {
                name: f[0].to_string(),
                vertices: f[1].parse().ok()?,
                edges: f[2].parse().ok()?,
                queries: f[3].parse().ok()?,
                expanded,
                us,
                alt_ms: num(14)?,
                alt_mb: num(15)?,
                ch_ms: num(16)?,
                ch_mb: num(17)?,
            })
        })
        .collect()
}
