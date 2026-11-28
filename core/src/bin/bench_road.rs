//! Road-network bench: `bench_road <graph name> [queries]` (graphs come from `osm-import`).
//! Runs the same random queries with every algorithm and prints averages.
use spcore::alt::{Alt, LandmarkStrategy};
use spcore::astar::{astar, dijkstra};
use spcore::bidir::bidirectional;
use spcore::ch::{ch_query, Ch, ChParams};
use spcore::astar::sssp;
use spcore::graph::Graph;
use spcore::phast::{table_buckets, Phast, RphastScratch};
use spcore::rng::Rng;
use spcore::roadnet::{available_graphs, load_graph};
use std::sync::Arc;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let Some(name) = args.get(1) else {
        eprintln!("usage: bench_road <graph> [queries]; available: {:?}", available_graphs());
        std::process::exit(2);
    };
    let queries: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(200);
    let rg = load_graph(name).unwrap_or_else(|e| {
        eprintln!("cannot load {name}: {e}");
        std::process::exit(1);
    });
    let g = &rg.graph;
    let n = g.num_vertices();
    println!("{name}: {n} vertices, {} edges", g.num_edges());
    let t = Instant::now();
    let alt = Arc::new(Alt::build(g, 16, LandmarkStrategy::Farthest, false));
    println!("ALT16 (farthest): {:.0} ms, {:.1} MB", t.elapsed().as_secs_f64() * 1e3, alt.memory_bytes() as f64 / 1e6);
    let t = Instant::now();
    let ch = Arc::new(Ch::build(g, ChParams::default()));
    println!(
        "CH: {:.0} ms, {} shortcuts, edges {} -> {} upward, max up-degree {}, {:.1} MB",
        t.elapsed().as_secs_f64() * 1e3,
        ch.build.shortcuts,
        ch.build.original_edges,
        ch.build.upward_edges,
        ch.build.max_up_degree,
        ch.memory_bytes() as f64 / 1e6
    );
    let mut rng = Rng::new(1);
    let names = ["dijkstra", "bidirectional", "A* geographic", "ALT16", "CH"];
    let (mut exp, mut us, mut rel) = ([0u64; 5], [0u64; 5], [0u64; 5]);
    for _ in 0..queries {
        let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
        let rs = [
            dijkstra(g, s, t),
            bidirectional(g, s, t),
            astar(g, s, t, rg.geo_heuristic(t)),
            astar(g, s, t, alt.heuristic(t, |_| 0)),
            ch_query(&ch, s, t, true),
        ];
        for (i, r) in rs.iter().enumerate() {
            assert_eq!(r.cost, rs[0].cost, "{} disagrees on {s}->{t}", names[i]);
            exp[i] += r.stats.expanded;
            rel[i] += r.stats.relaxed;
            us[i] += r.stats.wall_time_us;
        }
    }
    println!("\naverage over {queries} random queries (all costs agree):");
    println!("{:>14} {:>10} {:>10} {:>10}", "", "expanded", "relaxed", "us");
    for i in 0..5 {
        println!("{:>14} {:>10} {:>10} {:>10}", names[i], exp[i] / queries as u64, rel[i] / queries as u64, us[i] / queries as u64);
    }

    // one-to-all: PHAST vs Dijkstra
    let ph = Phast::new(&ch);
    let reps = 10;
    let (mut dij_us, mut ph_us) = (0u128, 0u128);
    for _ in 0..reps {
        let s = rng.below(n) as u32;
        let t = Instant::now();
        let a = sssp(g, s, false);
        dij_us += t.elapsed().as_micros();
        let t = Instant::now();
        let (b, _) = ph.one_to_all(&ch, s);
        ph_us += t.elapsed().as_micros();
        assert_eq!(a, b);
    }
    println!("\none-to-all (average of {reps}): Dijkstra {} us, PHAST {} us ({:.1}x), PHAST structure {:.1} MB", dij_us / reps, ph_us / reps, dij_us as f64 / ph_us.max(1) as f64, ph.memory_bytes() as f64 / 1e6);

    // distance table k x k
    for k in [20usize, 50] {
        let pts: Vec<u32> = (0..k).map(|_| rng.below(n) as u32).collect();
        let t = Instant::now();
        let truth: Vec<Vec<u64>> = pts.iter().map(|&s| sssp(g, s, false)).collect();
        let dij = t.elapsed().as_micros();
        // search time only: the reported per-query time excludes the O(n) array setup of this simple implementation
        let mut p2p_us = 0u128;
        let wall = Instant::now();
        let mut p2p = vec![0u64; k * k];
        for (i, &s) in pts.iter().enumerate() {
            for (j, &d) in pts.iter().enumerate() {
                let r = ch_query(&ch, s, d, true);
                p2p_us += r.stats.wall_time_us as u128;
                p2p[i * k + j] = r.cost.unwrap();
            }
        }
        let p2p_wall = wall.elapsed().as_micros();
        let t = Instant::now();
        let buckets = table_buckets(&ch, &pts, &pts);
        let b_us = t.elapsed().as_micros();
        let t = Instant::now();
        let sel = ph.select(&ch, &pts);
        let mut sc = RphastScratch::new(n);
        let mut rp = Vec::new();
        for &s in &pts {
            rp.extend(ph.rphast_query(&ch, &sel, s, &mut sc));
        }
        let rp_us = t.elapsed().as_micros();
        for i in 0..k {
            for j in 0..k {
                let want = truth[i][pts[j] as usize];
                assert!(p2p[i * k + j] == want && buckets[i * k + j] == want && rp[i * k + j] == want);
            }
        }
        println!(
            "{k}x{k} table: Dijkstra x{k} {dij} us, {} CH queries {p2p_wall} us wall incl. setup ({p2p_us} us in the search), CH buckets {b_us} us, RPHAST {rp_us} us (restricted set {} of {n})",
            k * k,
            sel.set.len()
        );
    }
}
