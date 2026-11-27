use spcore::astar::*;
use spcore::gen::random_map;
use spcore::graph::*;
use spcore::grid::*;
use spcore::rng::Rng;
use spcore::road::*;

/// Independent oracle: Bellman-Ford over out-edges.
fn bellman_ford<G: Graph>(g: &G, s: u32) -> Vec<Cost> {
    let n = g.num_vertices();
    let mut d = vec![INF; n];
    d[s as usize] = 0;
    for _ in 0..n {
        let mut changed = false;
        for u in 0..n as u32 {
            if d[u as usize] >= INF {
                continue;
            }
            for e in g.out_edges(u) {
                if d[u as usize] + e.cost < d[e.to as usize] {
                    d[e.to as usize] = d[u as usize] + e.cost;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    d
}

fn maps() -> Vec<Grid> {
    let mut v = Vec::new();
    for seed in 0..30 {
        let mut g = random_map(14 + (seed as usize % 5), 11 + (seed as usize % 4), seed, [0, 15, 30, 45][seed as usize % 4]);
        g.corner_cutting = seed % 2 == 1;
        v.push(g);
    }
    v
}

#[test]
fn dijkstra_matches_bellman_ford_grid_and_road() {
    for g in maps() {
        let n = g.num_vertices();
        for s in [0u32, (n / 2) as u32] {
            assert_eq!(sssp(&g, s, false), bellman_ford(&g, s));
        }
    }
    for seed in 0..5 {
        let g = synthetic_road(&RoadParams { w: 12, h: 10, seed, ..Default::default() });
        for s in [0u32, 17, 60] {
            assert_eq!(sssp(&g, s, false), bellman_ford(&g, s));
        }
    }
}

#[test]
fn reverse_sssp_is_distance_to_vertex() {
    let g = synthetic_road(&RoadParams { w: 10, h: 10, seed: 3, ..Default::default() });
    let t = 42;
    let to_t = sssp(&g, t, true);
    for s in 0..g.num_vertices() as u32 {
        assert_eq!(sssp(&g, s, false)[t as usize], to_t[s as usize]);
    }
}

#[test]
fn astar_matches_dijkstra_on_grids_with_valid_paths() {
    let mut rng = Rng::new(7);
    let mut unreachable = 0;
    for g in maps() {
        let n = g.num_vertices();
        for _ in 0..15 {
            let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
            if g.terrain(s) == WALL || g.terrain(t) == WALL {
                continue;
            }
            let d = dijkstra(&g, s, t);
            let a = astar(&g, s, t, g.heuristic_to(t));
            assert_eq!(d.cost, a.cost);
            assert_eq!(d.cost, (sssp(&g, s, false)[t as usize] < INF).then(|| sssp(&g, s, false)[t as usize]));
            match d.cost {
                Some(c) => {
                    validate_path(&g, &d.path, s, t, c).unwrap();
                    validate_path(&g, &a.path, s, t, c).unwrap();
                }
                None => {
                    unreachable += 1;
                    assert!(a.path.is_empty());
                }
            }
        }
    }
    assert!(unreachable > 0, "test set should include unreachable goals");
}

#[test]
fn octile_heuristic_is_consistent_on_grids() {
    for g in maps() {
        for goal in [0u32, (g.num_vertices() - 1) as u32, (g.num_vertices() / 3) as u32] {
            check_consistency(&g, goal, g.heuristic_to(goal)).unwrap();
        }
    }
}

#[test]
fn geo_heuristic_is_consistent_and_astar_correct_on_directed_road() {
    for seed in 0..6 {
        let g = synthetic_road(&RoadParams { w: 14, h: 14, seed, ..Default::default() });
        let mut rng = Rng::new(seed);
        for _ in 0..20 {
            let (s, t) = (rng.below(196) as u32, rng.below(196) as u32);
            check_consistency(&g, t, geo_heuristic(&g, t)).unwrap();
            let d = dijkstra(&g, s, t);
            let a = astar(&g, s, t, geo_heuristic(&g, t));
            assert_eq!(d.cost, a.cost);
            if let Some(c) = d.cost {
                validate_path(&g, &a.path, s, t, c).unwrap();
            }
        }
    }
}

#[test]
fn astar_never_expands_more_than_dijkstra_modulo_ties() {
    let mut rng = Rng::new(11);
    for g in maps() {
        let n = g.num_vertices();
        for _ in 0..10 {
            let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
            if g.terrain(s) == WALL {
                continue;
            }
            let d = dijkstra(&g, s, t);
            let Some(c) = d.cost else { continue };
            let a = astar(&g, s, t, g.heuristic_to(t));
            let dist = sssp(&g, s, false);
            let ties = dist.iter().filter(|&&x| x == c).count() as u64;
            assert!(a.stats.expanded <= d.stats.expanded + ties, "{} > {}", a.stats.expanded, d.stats.expanded);
        }
    }
}

#[test]
fn stepping_interface_matches_run() {
    let g = random_map(20, 20, 4, 10);
    let (s, t) = (0, 399);
    let mut a = AStar::new(&g, s, t, g.heuristic_to(t));
    let mut steps = 0;
    while a.step() {
        steps += 1;
    }
    assert!(!a.step());
    assert_eq!(a.stats.expanded, steps + 1); // final call expands the target
    let r = astar(&g, s, t, g.heuristic_to(t));
    assert_eq!(a.stats.path_cost, r.cost.unwrap_or(INF));
}

#[test]
fn corner_cutting_toggle_changes_legal_edges() {
    let mut g = Grid::new(3, 3, GRASS);
    g.set(1, 0, WALL);
    // (0,0) -> (1,1) diagonal passes (1,0)=wall and (0,1)
    assert!(g.edge_between(0, 4).is_none());
    g.corner_cutting = true;
    assert_eq!(g.edge_between(0, 4), Some(200 * L_DIAG));
}

#[test]
fn csr_in_edges_follow_current_costs() {
    let mut g = CsrGraph::from_edges(3, &[(0, 1, 5), (1, 2, 7), (0, 2, 20)], vec![]);
    assert_eq!(g.in_edges(2).map(|e| (e.to, e.cost)).collect::<Vec<_>>().len(), 2);
    let e = g.out_range(1).start;
    g.set_cost(e, 3);
    assert!(g.in_edges(2).any(|x| x.to == 1 && x.cost == 3));
    g.set_cost(e, INF);
    assert!(g.in_edges(2).all(|x| x.to != 1));
    g.reset_costs();
    assert!(g.in_edges(2).any(|x| x.to == 1 && x.cost == 7));
}
