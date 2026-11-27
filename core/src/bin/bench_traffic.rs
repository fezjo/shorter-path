//! Demo 3 on the command line: `bench_traffic <graph> [queries] [congestion]`.
//! Builds ALT, CH and Customizable CH on the free-flow map, applies *simulated* traffic and prints
//! what every method costs to keep correct, then the query work of each.
use spcore::alt::{Alt, LandmarkStrategy};
use spcore::astar::{astar, dijkstra, sssp};
use spcore::cch::Cch;
use spcore::ch::{ch_query, Ch, ChParams};
use spcore::dstar::DStarLite;
use spcore::graph::{Graph, INF};
use spcore::rng::Rng;
use spcore::roadnet::{available_graphs, load_graph};
use spcore::rr::DynSssp;
use spcore::traffic::*;
use std::sync::Arc;
use std::time::Instant;

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let Some(name) = args.get(1) else {
        eprintln!("usage: bench_traffic <graph> [queries] [congestion]; available: {:?}", available_graphs());
        std::process::exit(2);
    };
    let queries: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(100);
    let congestion: f64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.8);
    let rg = load_graph(name).unwrap_or_else(|e| {
        eprintln!("cannot load {name}: {e}");
        std::process::exit(1);
    });
    let n = rg.graph.num_vertices();
    println!("{name}: {n} vertices, {} edges (traffic is SIMULATED, congestion {congestion})", rg.graph.num_edges());
    let mut g = rg.graph.clone();

    let t = Instant::now();
    let alt = Arc::new(Alt::build(&g, 16, LandmarkStrategy::Farthest, false));
    let alt_snap = snapshot(&g);
    println!("preprocess free flow: ALT16 {:.0} ms", ms(t));
    let t = Instant::now();
    let ch_old = Arc::new(Ch::build(&g, ChParams::default()));
    println!("                      CH {:.0} ms ({} shortcuts)", ms(t), ch_old.build.shortcuts);
    let t = Instant::now();
    let mut cch = Cch::build_structure(&g);
    let structure_ms = ms(t);
    cch.customize(&g);
    println!(
        "                      CCH order {:.0} ms + structure {:.0} ms + first customization {:.0} ms; {} edges ({} shortcuts, {} triangles), {:.1} MB",
        cch.stats.order_ms, cch.stats.structure_ms, cch.stats.customize_ms, cch.stats.edges, cch.stats.shortcuts, cch.stats.triangles, cch.memory_bytes() as f64 / 1e6
    );
    let _ = structure_ms;

    // traffic update
    let mut model = TrafficModel::new(&rg, 1);
    let mut rng = Rng::new(7);
    model.random_incidents(&mut rng, 20, 0.5);
    let changes = model.apply(&mut g, congestion);
    println!("\ntraffic update: {} directed edges changed, ALT stale: {}", changes.len(), costs_decreased(&alt_snap, &g));

    let t = Instant::now();
    cch.customize(&g);
    let cust_ms = ms(t);
    let t = Instant::now();
    let ch_new = Arc::new(Ch::build(&g, ChParams::default()));
    let rebuild_ms = ms(t);
    let t = Instant::now();
    let alt_new = Arc::new(Alt::build(&g, 16, LandmarkStrategy::Farthest, false));
    let alt_ms = ms(t);
    println!("CCH re-customization {cust_ms:.0} ms   CH rebuild {rebuild_ms:.0} ms ({:.0}x slower)   ALT recompute {alt_ms:.0} ms", rebuild_ms / cust_ms.max(0.001));

    // queries on the updated weights
    let names = ["Dijkstra", "A* geographic", "ALT (old landmarks)", "ALT (recomputed)", "CH (old, stale)", "CH (rebuilt)", "CCH (customized)"];
    let (mut exp, mut us, mut wrong) = ([0u64; 7], [0u64; 7], [0u32; 7]);
    for _ in 0..queries {
        let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
        let want = dijkstra(&g, s, t);
        let rs = [
            want.clone(),
            astar(&g, s, t, rg.geo_heuristic(t)),
            astar(&g, s, t, alt.heuristic(t, |_| 0)),
            astar(&g, s, t, alt_new.heuristic(t, |_| 0)),
            ch_query(&ch_old, s, t, true),
            ch_query(&ch_new, s, t, true),
            cch.query(s, t),
        ];
        for (i, r) in rs.iter().enumerate() {
            exp[i] += r.stats.expanded;
            us[i] += r.stats.wall_time_us;
            wrong[i] += (r.cost != want.cost) as u32;
        }
    }
    println!("\n{:<22} {:>10} {:>12} {:>8}", "method", "expanded", "query us", "wrong");
    for i in 0..7 {
        println!("{:<22} {:>10} {:>12} {:>5}/{}", names[i], exp[i] / queries as u64, us[i] / queries as u64, wrong[i], queries);
    }

    // repair: D* Lite and Ramalingam-Reps against recomputation after one more incident batch
    let mut model2 = model.clone();
    let (s, t) = loop {
        let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
        if dijkstra(&g, s, t).cost.is_some() {
            break (s, t);
        }
    };
    let mut d = DStarLite::new(g.clone(), s, t, rg.geo_pair_owned());
    d.compute_shortest_path();
    let first = d.stats.expanded;
    let mut rr = DynSssp::new(g.clone(), s);
    let plan = d.plan(1_000_000);
    println!("\ndriver {s} -> {t}: route of {} vertices; initial D* Lite expansions {first}", plan.len());
    println!("{:>5} {:>8} {:>12} {:>12} {:>14} {:>14}", "edit", "closed", "D* Lite exp", "A* exp", "RR exp (all)", "Dijkstra full");
    let mut cum = (0u64, 0u64);
    for round in 0..5 {
        // close a road ahead of the driver, on the current plan
        let plan = d.plan(1_000_000);
        if plan.len() < 6 {
            break;
        }
        let k = (plan.len() / 3).min(plan.len() - 2);
        let e = rg.graph.out_range(plan[k]).find(|&e| rg.graph.edge_head(e) == plan[k + 1]).unwrap();
        model2.close_edge(e);
        let ch = model2.apply(d.graph_mut(), congestion);
        d.update_edges(&ch);
        d.compute_shortest_path();
        let a = astar(d.graph(), d.start, t, rg.geo_heuristic(t));
        rr.graph_mut().clone_from(d.graph());
        rr.update_edges(&ch);
        let full = Instant::now();
        let truth = sssp(d.graph(), s, false);
        let _ = full;
        assert_eq!(rr.g, truth);
        assert_eq!(Some(d.start_distance()).filter(|&x| x < INF), a.cost);
        cum.0 += d.batch_expanded;
        cum.1 += a.stats.expanded;
        println!("{:>5} {:>8} {:>12} {:>12} {:>14} {:>14}", round + 1, ch.len(), d.batch_expanded, a.stats.expanded, rr.last_expanded, n);
        if let Some(nx) = d.next_step() {
            d.move_to(nx);
        }
    }
    println!("cumulative: D* Lite {} vs A* from scratch {}", cum.0, cum.1);
}
