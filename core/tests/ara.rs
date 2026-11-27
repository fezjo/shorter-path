use spcore::ara::*;
use spcore::astar::*;
use spcore::gen::random_map;
use spcore::graph::*;
use spcore::grid::*;
use spcore::rng::Rng;
use spcore::road::*;

fn grids() -> Vec<Grid> {
    (0..24)
        .map(|seed| {
            let mut g = random_map(18 + seed as usize % 6, 14 + seed as usize % 5, seed, [0, 15, 30, 42][seed as usize % 4]);
            g.corner_cutting = seed % 2 == 1;
            g
        })
        .collect()
}

/// Run all iterations step by step and check the guarantees of every published solution.
fn check<G: Graph + Clone>(g: &G, s: u32, t: u32, h: impl Fn(u32) -> Cost, sched: &[u32], what: &str) {
    let opt = dijkstra(g, s, t);
    let mut a = AraStar::new(g.clone(), s, t, h, sched.to_vec());
    let mut seen = 0;
    while !a.finished() {
        a.step();
        while seen < a.iters.len() {
            let it = a.iters[seen].clone();
            seen += 1;
            match opt.cost {
                None => assert!(it.bound_pct.is_none(), "{what}: unreachable but solution"),
                Some(o) => {
                    let bound = it.bound_pct.expect("solution exists");
                    assert!(bound <= it.eps_pct, "{what}: bound above eps");
                    assert!(it.path_cost >= o, "{what}: below optimal");
                    // cost within eps of optimal and within the published (tighter) bound
                    assert!(it.path_cost * 100 <= o * it.eps_pct as u64, "{what}: eps {} violated: {} vs opt {o}", it.eps_pct, it.path_cost);
                    assert!(it.path_cost * 100 <= o * bound as u64, "{what}: published bound {bound} violated: {} vs opt {o}", it.path_cost);
                }
            }
        }
    }
    if let Some(o) = opt.cost {
        let p = a.path();
        validate_path(g, &p, s, t, a.stats.path_cost).unwrap();
        if *sched.last().unwrap() == 100 {
            assert_eq!(a.stats.path_cost, o, "{what}: final iteration not optimal");
        }
    }
}

#[test]
fn ara_within_eps_and_published_bound_on_grids() {
    let mut rng = Rng::new(21);
    let mut unreachable = 0;
    for g in grids() {
        let n = g.num_vertices();
        for _ in 0..8 {
            let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
            if dijkstra(&g, s, t).cost.is_none() {
                unreachable += 1;
            }
            check(&g, s, t, g.heuristic_owned(t), &DEFAULT_SCHEDULE, "grid");
            check(&g, s, t, g.heuristic_owned(t), &[500, 130, 100], "grid2");
        }
    }
    assert!(unreachable > 0);
}

#[test]
fn ara_within_eps_on_directed_road_graphs() {
    let mut rng = Rng::new(22);
    for seed in 0..6 {
        let g = synthetic_road(&RoadParams { w: 14, h: 12, seed, ..Default::default() });
        for _ in 0..10 {
            let (s, t) = (rng.below(168) as u32, rng.below(168) as u32);
            let h = geo_heuristic(&g, t);
            check(&g, s, t, h, &DEFAULT_SCHEDULE, "road");
        }
    }
}

#[test]
fn eps_one_equals_dijkstra_and_expands_once_per_state() {
    let mut rng = Rng::new(23);
    for g in grids() {
        let n = g.num_vertices();
        for _ in 0..6 {
            let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
            let d = dijkstra(&g, s, t);
            let mut a = AraStar::new(&g, s, t, |_| 0, vec![100]);
            a.run();
            assert_eq!(d.cost.unwrap_or(INF), a.stats.path_cost, "{s}->{t}");
            // with h = 0 and eps = 1 this is Dijkstra: same expansion count up to tie handling at the goal
            assert!(a.stats.expanded <= d.stats.expanded + 1);
            // one-shot A* with the octile heuristic
            let mut a = AraStar::new(&g, s, t, g.heuristic_owned(t), vec![100]);
            a.run();
            assert_eq!(d.cost.unwrap_or(INF), a.stats.path_cost);
        }
    }
}

#[test]
fn later_iterations_reuse_work() {
    // 3.0 -> 2.0 -> 1.5 -> 1.0 together should not expand wildly more than the iterations from scratch
    let g = random_map(60, 40, 3, 15);
    let (s, t) = (g.id(3, 20), g.id(56, 20));
    let mut a = AraStar::new(&g, s, t, g.heuristic_owned(t), DEFAULT_SCHEDULE.to_vec());
    a.run();
    let scratch: u64 = DEFAULT_SCHEDULE
        .iter()
        .map(|&e| {
            let mut b = AraStar::new(&g, s, t, g.heuristic_owned(t), vec![e]);
            b.run();
            b.stats.expanded
        })
        .sum();
    assert!(a.stats.expanded <= scratch, "ARA* {} vs from scratch {}", a.stats.expanded, scratch);
    // the loop stops as soon as the published bound reaches 1 (the paper's `while eps' > 1`)
    assert!(!a.iters.is_empty() && a.iters.len() <= 4);
}

#[test]
fn ara_with_alt_heuristic_keeps_its_bounds() {
    use spcore::alt::{Alt, LandmarkStrategy};
    use std::sync::Arc;
    let mut rng = Rng::new(77);
    for g in grids() {
        let n = g.num_vertices();
        let alt = Arc::new(Alt::build(&g, 6, LandmarkStrategy::Farthest, true));
        for _ in 0..6 {
            let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
            let base = g.heuristic_owned(t);
            let h = alt.heuristic(t, base);
            check(&g, s, t, h, &[300, 200, 150, 100], "ara+alt grid");
        }
    }
}
