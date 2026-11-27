use spcore::alt::*;
use spcore::astar::*;
use spcore::bidir::*;
use spcore::gen::random_map;
use spcore::graph::*;
use spcore::grid::*;
use spcore::rng::Rng;
use spcore::road::*;
use std::sync::Arc;

fn grids() -> Vec<Grid> {
    (0..24)
        .map(|seed| {
            let mut g = random_map(15 + seed as usize % 6, 12 + seed as usize % 5, seed, [0, 15, 30, 42][seed as usize % 4]);
            g.corner_cutting = seed % 2 == 1;
            g
        })
        .collect()
}

#[test]
fn bidirectional_matches_dijkstra_grid_and_directed_road() {
    let mut rng = Rng::new(5);
    let mut unreachable = 0;
    for g in grids() {
        let n = g.num_vertices();
        for _ in 0..15 {
            let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
            let d = dijkstra(&g, s, t);
            let b = bidirectional(&g, s, t);
            assert_eq!(d.cost, b.cost, "grid {s}->{t}");
            match b.cost {
                Some(c) => validate_path(&g, &b.path, s, t, c).unwrap(),
                None => unreachable += 1,
            }
        }
    }
    assert!(unreachable > 0);
    for seed in 0..8 {
        let g = synthetic_road(&RoadParams { w: 13, h: 12, seed, ..Default::default() });
        for _ in 0..25 {
            let (s, t) = (rng.below(156) as u32, rng.below(156) as u32);
            let d = dijkstra(&g, s, t);
            let b = bidirectional(&g, s, t);
            assert_eq!(d.cost, b.cost, "road {s}->{t}");
            if let Some(c) = b.cost {
                validate_path(&g, &b.path, s, t, c).unwrap();
            }
        }
    }
}

/// The classic bug is stopping at the first meeting vertex. This checks that the random corpus
/// contains many queries where the first finite mu is *not* the final answer, and the answers
/// above still match Dijkstra on exactly those queries.
#[test]
fn first_meeting_is_often_not_optimal_and_we_do_not_stop_there() {
    let mut rng = Rng::new(9);
    let mut first_not_final = 0;
    for g in grids() {
        let n = g.num_vertices();
        for _ in 0..20 {
            let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
            let mut b = BiDijkstra::new(&g, s, t);
            let mut first = None;
            while b.step() {
                if first.is_none() && b.mu < INF {
                    first = Some(b.mu);
                }
            }
            if let (Some(f), Some(c)) = (first, dijkstra(&g, s, t).cost) {
                assert_eq!(b.mu, c);
                if f > c {
                    first_not_final += 1;
                }
            }
        }
    }
    assert!(first_not_final > 5, "corpus too weak: {first_not_final}");
}

#[test]
fn bidirectional_handles_trivial_and_hand_built_cases() {
    // s-a-t costs 11 and s-b-t costs 8; the shorter route is discovered second.
    let e = |a, b, c| [(a, b, c), (b, a, c)];
    let edges: Vec<_> = [e(0, 1, 1), e(1, 3, 10), e(0, 2, 4), e(2, 3, 4)].concat();
    let g = CsrGraph::from_edges(4, &edges, vec![]);
    let r = bidirectional(&g, 0, 3);
    assert_eq!(r.cost, Some(8));
    assert_eq!(r.path, vec![0, 2, 3]);
    assert_eq!(bidirectional(&g, 2, 2).cost, Some(0));
    // one-way: no path back
    let g = CsrGraph::from_edges(2, &[(0, 1, 3)], vec![]);
    assert_eq!(bidirectional(&g, 0, 1).cost, Some(3));
    assert_eq!(bidirectional(&g, 1, 0).cost, None);
}

#[test]
fn bidirectional_expands_less_than_dijkstra_on_open_map() {
    let g = Grid::new(80, 80, GRASS);
    let (s, t) = (g.id(5, 40), g.id(75, 40));
    let d = dijkstra(&g, s, t);
    let b = bidirectional(&g, s, t);
    assert_eq!(d.cost, b.cost);
    assert!(b.stats.expanded < d.stats.expanded);
}

#[test]
fn alt_grid_correct_and_consistent_both_strategies() {
    let mut rng = Rng::new(21);
    for g in grids() {
        let n = g.num_vertices();
        for strat in [LandmarkStrategy::Farthest, LandmarkStrategy::Planar] {
            let alt = Arc::new(Alt::build(&g, 6, strat, true));
            assert!(!alt.landmarks.is_empty());
            for _ in 0..8 {
                let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
                let h = alt.heuristic(t, g.heuristic_owned(t));
                let r = astar(&g, s, t, &h);
                assert_eq!(r.cost, dijkstra(&g, s, t).cost);
                if let Some(c) = r.cost {
                    validate_path(&g, &r.path, s, t, c).unwrap();
                }
                check_consistency(&g, t, &h).unwrap();
            }
        }
    }
}

#[test]
fn alt_directed_road_uses_both_tables_and_is_correct() {
    let mut rng = Rng::new(33);
    for seed in 0..6 {
        let g = synthetic_road(&RoadParams { w: 14, h: 13, seed, ..Default::default() });
        let n = g.num_vertices();
        for strat in [LandmarkStrategy::Farthest, LandmarkStrategy::Planar] {
            let alt = Arc::new(Alt::build(&g, 8, strat, false));
            for _ in 0..15 {
                let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
                let h = alt.heuristic(t, |_| 0);
                let r = astar(&g, s, t, &h);
                assert_eq!(r.cost, dijkstra(&g, s, t).cost, "road seed {seed} {s}->{t}");
                check_consistency(&g, t, &h).unwrap();
                // lower bound really is a lower bound
                let d = sssp(&g, s, false)[t as usize];
                if d < INF {
                    assert!(alt.lower_bound(s, t) <= d);
                }
            }
        }
    }
}

#[test]
fn alt_beats_astar_on_open_terrain_with_walls() {
    let g = random_map(64, 64, 3, 25);
    let alt = Arc::new(Alt::build(&g, 16, LandmarkStrategy::Farthest, true));
    let mut rng = Rng::new(2);
    let (mut a_exp, mut l_exp) = (0, 0);
    for _ in 0..30 {
        let (s, t) = (rng.below(4096) as u32, rng.below(4096) as u32);
        let a = astar(&g, s, t, g.heuristic_to(t));
        if a.cost.is_none() {
            continue;
        }
        let l = astar(&g, s, t, alt.heuristic(t, g.heuristic_owned(t)));
        assert_eq!(a.cost, l.cost);
        a_exp += a.stats.expanded;
        l_exp += l.stats.expanded;
    }
    assert!(l_exp < a_exp, "ALT {l_exp} vs A* {a_exp}");
}

fn raise_costs(g: &Grid, rng: &mut Rng) -> Grid {
    let mut h = g.clone();
    for c in h.cells.iter_mut() {
        if *c != WALL && rng.chance(0.25) {
            *c = match *c {
                ROAD => GRASS,
                GRASS => FOREST,
                FOREST => SWAMP,
                x => x,
            };
            if rng.chance(0.1) {
                *c = WALL;
            }
        }
    }
    h
}

#[test]
fn alt_stays_admissible_after_cost_increases() {
    let mut rng = Rng::new(77);
    for g in grids() {
        let alt = Arc::new(Alt::build(&g, 6, LandmarkStrategy::Farthest, true));
        let g2 = raise_costs(&g, &mut rng);
        assert!(!costs_decreased(&g, &g2));
        let n = g2.num_vertices();
        for _ in 0..10 {
            let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
            let r = astar(&g2, s, t, alt.heuristic(t, g2.heuristic_owned(t)));
            assert_eq!(r.cost, dijkstra(&g2, s, t).cost);
        }
    }
}

#[test]
fn alt_staleness_is_detected_after_decreases_and_can_give_wrong_answers() {
    let mut rng = Rng::new(88);
    let mut wrong = 0;
    for seed in 0..10 {
        let mut g = random_map(40, 40, seed, 10);
        for c in g.cells.iter_mut() {
            if *c == ROAD {
                *c = SWAMP; // expensive map, landmarks learn big distances
            }
        }
        let alt = Arc::new(Alt::build(&g, 4, LandmarkStrategy::Farthest, true));
        let mut g2 = g.clone();
        for c in g2.cells.iter_mut() {
            if *c == SWAMP {
                *c = ROAD; // big decrease
            }
        }
        assert!(costs_decreased(&g, &g2), "decrease must be flagged");
        for _ in 0..30 {
            let (s, t) = (rng.below(1600) as u32, rng.below(1600) as u32);
            let exact = dijkstra(&g2, s, t).cost;
            let r = astar(&g2, s, t, alt.heuristic(t, |_| 0));
            if exact != r.cost {
                wrong += 1;
            }
        }
    }
    assert!(wrong > 0, "expected stale landmarks to mislead at least once, so the badge matters");
}
