use spcore::astar::*;
use spcore::ch::*;
use spcore::gen::random_map;
use spcore::graph::*;
use spcore::grid::*;
use spcore::rng::Rng;
use spcore::road::*;
use std::sync::Arc;

fn check_pairs<G: Graph>(g: &G, ch: &Arc<Ch>, rng: &mut Rng, pairs: usize, what: &str) -> usize {
    let n = g.num_vertices();
    let mut unreachable = 0;
    for _ in 0..pairs {
        let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
        let want = dijkstra(g, s, t).cost;
        for stall in [false, true] {
            let r = ch_query(ch, s, t, stall);
            assert_eq!(r.cost, want, "{what} {s}->{t} stall={stall}");
            if let Some(c) = r.cost {
                validate_path(g, &r.path, s, t, c).unwrap_or_else(|e| panic!("{what} {s}->{t} stall={stall}: {e}"));
            } else {
                assert!(r.path.is_empty());
            }
        }
        if want.is_none() {
            unreachable += 1;
        }
    }
    unreachable
}

fn check_up_invariant(ch: &Ch) {
    for v in 0..ch.n {
        for e in ch.up_out[v].iter().chain(ch.up_in[v].iter()) {
            assert!(ch.rank[e.to as usize] > ch.rank[v], "edge goes to a lower rank");
        }
    }
    let mut r = ch.rank.clone();
    r.sort_unstable();
    assert!(r.iter().enumerate().all(|(i, &x)| x as usize == i), "ranks are a permutation");
}

#[test]
fn ch_matches_dijkstra_on_random_grids() {
    let mut rng = Rng::new(3);
    let mut unreachable = 0;
    for seed in 0..16u64 {
        let mut g = random_map(18 + seed as usize % 5, 15 + seed as usize % 4, seed, [0, 15, 30, 42][seed as usize % 4]);
        g.corner_cutting = seed % 2 == 1;
        let ch = Arc::new(Ch::build(&g, ChParams::default()));
        check_up_invariant(&ch);
        unreachable += check_pairs(&g, &ch, &mut rng, 30, "grid");
    }
    assert!(unreachable > 0, "corpus should contain unreachable pairs");
}

#[test]
fn ch_matches_dijkstra_on_directed_road_graphs() {
    let mut rng = Rng::new(4);
    for seed in 0..8u64 {
        let g = synthetic_road(&RoadParams { w: 15, h: 14, seed, ..Default::default() });
        let ch = Arc::new(Ch::build(&g, ChParams::default()));
        check_up_invariant(&ch);
        check_pairs(&g, &ch, &mut rng, 40, "road");
    }
}

#[test]
fn ch_correct_with_tight_witness_limits_and_other_priorities() {
    // limited witness searches only add shortcuts; they must never change answers
    let mut rng = Rng::new(5);
    let g = random_map(20, 18, 2, 20);
    let road = synthetic_road(&RoadParams { w: 12, h: 12, seed: 3, ..Default::default() });
    for params in [
        ChParams { settle_limit: 1, hop_limit: 1, ..Default::default() },
        ChParams { settle_limit: 5, hop_limit: 2, ..Default::default() },
        ChParams { edge_diff_weight: 0.0, contracted_neighbors_weight: 1.0, ..Default::default() },
        ChParams { edge_diff_weight: 1.0, contracted_neighbors_weight: 0.0, ..Default::default() },
    ] {
        let ch = Arc::new(Ch::build(&g, params.clone()));
        check_pairs(&g, &ch, &mut rng, 25, "grid-params");
        let ch = Arc::new(Ch::build(&road, params));
        check_pairs(&road, &ch, &mut rng, 25, "road-params");
    }
}

#[test]
fn stall_on_demand_never_expands_more_and_stalls_something() {
    let g = random_map(40, 40, 9, 15);
    let ch = Arc::new(Ch::build(&g, ChParams::default()));
    let mut rng = Rng::new(1);
    let (mut a, mut b, mut stalled) = (0, 0, 0);
    for _ in 0..60 {
        let (s, t) = (rng.below(1600) as u32, rng.below(1600) as u32);
        let off = ch_query(&ch, s, t, false);
        let mut q = ChSearch::new(ch.clone(), s, t, true);
        while q.step() {}
        a += off.stats.relaxed;
        b += q.stats.relaxed;
        stalled += q.stalled;
        assert_eq!(off.cost, (q.stats.path_cost < INF).then_some(q.stats.path_cost));
    }
    assert!(b <= a, "stalling should not relax more edges ({b} vs {a})");
    assert!(stalled > 0);
}

#[test]
fn ch_trivial_queries_and_shortcut_accounting() {
    let g = Grid::new(10, 10, GRASS);
    let ch = Arc::new(Ch::build(&g, ChParams::default()));
    assert_eq!(ch_query(&ch, 5, 5, true).cost, Some(0));
    assert!(ch.build.shortcuts > 0);
    assert!(ch.build.upward_edges >= ch.build.shortcuts);
    // a plain path graph needs no shortcuts when contracted from the ends
    let line = CsrGraph::from_edges(4, &[(0, 1, 1), (1, 0, 1), (1, 2, 1), (2, 1, 1), (2, 3, 1), (3, 2, 1)], vec![]);
    let ch = Arc::new(Ch::build(&line, ChParams::default()));
    assert_eq!(ch_query(&ch, 0, 3, true).cost, Some(3));
    assert_eq!(ch_query(&ch, 0, 3, true).path, vec![0, 1, 2, 3]);
}
