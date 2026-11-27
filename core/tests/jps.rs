use spcore::astar::*;
use spcore::gen::random_map;
use spcore::graph::*;
use spcore::grid::*;
use spcore::jps::*;
use spcore::rng::Rng;
use spcore::search::Search;
use std::sync::Arc;

fn uniform(seed: u64, w: usize, h: usize, walls: usize) -> Grid {
    let mut g = random_map(w, h, seed, walls);
    for c in g.cells.iter_mut() {
        if *c != WALL {
            *c = GRASS;
        }
    }
    g.corner_cutting = false;
    g
}

#[test]
fn jps_finds_optimal_paths_on_uniform_grids() {
    let mut rng = Rng::new(71);
    let (mut queries, mut unreachable) = (0, 0);
    for seed in 0..120u64 {
        let g = uniform(seed, 20 + seed as usize % 17, 15 + seed as usize % 11, [0, 8, 18, 28, 38][seed as usize % 5]);
        let n = g.num_vertices();
        let ga = Arc::new(g.clone());
        for _ in 0..25 {
            let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
            if g.terrain(s) == WALL || g.terrain(t) == WALL {
                continue;
            }
            let d = dijkstra(&g, s, t);
            let mut j = Jps::new(ga.clone(), s, t);
            j.run();
            queries += 1;
            match d.cost {
                None => {
                    unreachable += 1;
                    assert_eq!(j.stats().path_cost, INF, "seed {seed}: {s}->{t}");
                }
                Some(c) => {
                    assert_eq!(j.stats().path_cost, c, "seed {seed}: {s}->{t}");
                    validate_path(&g, &j.path(), s, t, c).unwrap();
                }
            }
        }
    }
    assert!(queries > 1000 && unreachable > 10, "{queries} queries, {unreachable} unreachable");
}

#[test]
fn jps_refuses_varied_terrain_and_corner_cutting() {
    let mut g = uniform(1, 20, 20, 10);
    assert!(applicable(&g).is_ok());
    g.set(3, 3, FOREST);
    assert!(applicable(&g).is_err());
    let mut g = uniform(1, 20, 20, 10);
    g.corner_cutting = true;
    assert!(applicable(&g).is_err());
}

/// The point of the exercise: JPS pops far fewer vertices than A* on open uniform maps, and on
/// the same map with varied terrain the equal-cost pruning has nothing to work with (not applicable).
#[test]
fn jps_expands_fewer_vertices_than_astar_on_open_uniform_maps() {
    let g = uniform(5, 96, 64, 12);
    let (s, t) = (g.id(5, 30), g.id(90, 33));
    if dijkstra(&g, s, t).cost.is_none() {
        return;
    }
    let mut j = Jps::new(Arc::new(g.clone()), s, t);
    j.run();
    let tt = uniform_cost(&g).unwrap() as u64;
    let a = astar(&g, s, t, |u| {
        let (ax, ay) = g.xy(u);
        let (bx, by) = g.xy(t);
        let (dx, dy) = (ax.abs_diff(bx) as u64, ay.abs_diff(by) as u64);
        tt * (1000 * (dx.max(dy) - dx.min(dy)) + 1414 * dx.min(dy))
    });
    assert_eq!(j.stats().path_cost, a.cost.unwrap());
    assert!(j.stats().expanded < a.stats.expanded, "jps {} vs a* {}", j.stats().expanded, a.stats.expanded);
}
