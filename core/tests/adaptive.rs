use spcore::adaptive::*;
use spcore::astar::*;
use spcore::gen::random_map;
use spcore::graph::*;
use spcore::grid::*;
use spcore::rng::Rng;
use spcore::search::Search;
use std::sync::{Arc, Mutex};

fn run(g: &Grid, s: u32, t: u32, st: &Arc<Mutex<AdaptiveState>>) -> AdaptiveAStar {
    let mut a = AdaptiveAStar::new(Arc::new(g.clone()), s, t, st.clone());
    a.run();
    a
}

/// Random cost *increases* only: walls and slower terrain.
fn increase(g: &mut Grid, rng: &mut Rng, k: usize) {
    for _ in 0..k {
        let id = rng.below(g.w * g.h);
        let (x, y) = g.xy(id as u32);
        let old = g.terrain(id as u32);
        let new = match rng.below(3) {
            0 => WALL,
            1 => FOREST,
            _ => SWAMP,
        };
        if old != WALL && (new == WALL || new > old) {
            g.set(x, y, new);
        }
    }
}

#[test]
fn learned_h_stays_exact_and_consistent_under_cost_increases() {
    let mut rng = Rng::new(31);
    let (mut adaptive_total, mut astar_total) = (0u64, 0u64);
    for seed in 0..10u64 {
        let mut g = random_map(40, 30, seed, [0, 10, 20][seed as usize % 3]);
        g.corner_cutting = seed % 2 == 1;
        let t = g.id(35, 15);
        let st = Arc::new(Mutex::new(AdaptiveState::new(&g, t)));
        for round in 0..8 {
            let s = if round % 2 == 0 { g.id(3, 15) } else { g.id(rng.below(10), rng.below(30)) };
            if g.terrain(s) == WALL || g.terrain(t) == WALL {
                continue;
            }
            let a = run(&g, s, t, &st);
            let d = dijkstra(&g, s, t);
            assert_eq!(a.stats().path_cost, d.cost.unwrap_or(INF), "seed {seed} round {round}");
            let plain = astar(&g, s, t, g.heuristic_to(t));
            adaptive_total += a.stats().expanded;
            astar_total += plain.stats.expanded;
            if let Some(c) = d.cost {
                validate_path(&g, &a.path(), s, t, c).unwrap();
            }
            // the learned heuristic is consistent and admissible on the current map
            let hv = st.lock().unwrap().h.clone();
            assert!(check_consistency(&g, t, |u| hv[u as usize]).is_ok(), "seed {seed} round {round}: inconsistent");
            let to_goal = sssp(&g, t, true);
            for v in 0..g.num_vertices() {
                assert!(hv[v] <= to_goal[v], "inadmissible");
            }
            assert!(!st.lock().unwrap().is_stale(&g));
            increase(&mut g, &mut rng, 12);
            // keep the endpoints open
            for id in [s, t] {
                let (x, y) = g.xy(id);
                if g.terrain(id) == WALL {
                    g.set(x, y, GRASS);
                    // a wall turned back into grass is a decrease: the state notices
                }
            }
        }
    }
    assert!(adaptive_total < astar_total, "adaptive {adaptive_total} vs A* {astar_total}");
}

#[test]
fn a_cost_decrease_is_detected_and_h_is_reset() {
    let mut g = random_map(40, 30, 3, 15);
    let (s, t) = (g.id(3, 15), g.id(35, 15));
    let st = Arc::new(Mutex::new(AdaptiveState::new(&g, t)));
    let first = run(&g, s, t, &st);
    assert!(st.lock().unwrap().learned_cells() > 0);
    assert!(!st.lock().unwrap().is_stale(&g));
    // a shortcut appears: a long road across the map
    let before = g.clone();
    for x in 2..37 {
        g.set(x, 15, ROAD);
    }
    assert!(costs_decreased(&before, &g));
    assert!(st.lock().unwrap().is_stale(&g), "decrease must mark h stale");
    // using the stale values without a reset would be wrong; the constructor resets
    let second = run(&g, s, t, &st);
    assert!(second.was_reset());
    assert_eq!(st.lock().unwrap().resets, 1);
    assert_eq!(second.stats().path_cost, dijkstra(&g, s, t).cost.unwrap());
    assert!(second.stats().path_cost < first.stats().path_cost);
    // wall removal and switching corner cutting on count as decreases too
    let mut g2 = g.clone();
    g2.corner_cutting = !g.corner_cutting;
    assert_eq!(st.lock().unwrap().is_stale(&g2), g2.corner_cutting);
}

#[test]
fn stale_h_without_reset_would_overestimate() {
    // documents why the badge matters: after a decrease the learned values are not admissible
    let mut g = Grid::new(30, 5, GRASS);
    let (s, t) = (g.id(0, 2), g.id(29, 2));
    for x in 5..25 {
        g.set(x, 2, WALL);
        g.set(x, 1, WALL);
        g.set(x, 3, WALL); // a corridor row 0 and 4 only: detour
    }
    let st = Arc::new(Mutex::new(AdaptiveState::new(&g, t)));
    run(&g, s, t, &st);
    for x in 5..25 {
        g.set(x, 2, ROAD);
    }
    let hv = st.lock().unwrap().h.clone();
    let to_goal = sssp(&g, t, true);
    assert!((0..g.num_vertices()).any(|v| hv[v] > to_goal[v]), "expected an overestimate after the shortcut opened");
}
