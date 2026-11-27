use spcore::astar::*;
use spcore::dstar::*;
use spcore::gen::random_map;
use spcore::graph::*;
use spcore::grid::*;
use spcore::rng::Rng;

fn truth(g: &Grid, from: u32, goal: u32) -> Cost {
    sssp(g, goal, true)[from as usize].min(INF) // symmetric, so reverse == forward
        .min(sssp(g, from, false)[goal as usize])
}

fn new_dstar(g: &Grid, s: u32, t: u32) -> DStarLite<Grid> {
    DStarLite::new(g.clone(), s, t, g.octile_fn())
}

/// Apply `n` random edits to `d`'s graph (block, unblock, slower, faster), never touching the
/// robot or goal cell. Returns the edited cells.
fn random_edits(d: &mut DStarLite<Grid>, rng: &mut Rng, n: usize) -> Vec<u32> {
    let mut cells = Vec::new();
    for _ in 0..n {
        let g = d.graph();
        let id = rng.below(g.w * g.h) as u32;
        if id == d.start || id == d.goal {
            continue;
        }
        let t = [WALL, WALL, ROAD, GRASS, FOREST, SWAMP][rng.below(6)];
        let (x, y) = g.xy(id);
        d.graph_mut().set(x, y, t);
        cells.push(id);
    }
    cells
}

fn apply(d: &mut DStarLite<Grid>, old: &Grid, cells: &[u32]) {
    let ch = diff_edges(old, d.graph(), cells);
    d.update_edges(&ch);
    d.compute_shortest_path();
}

#[test]
fn initial_result_matches_dijkstra() {
    let mut rng = Rng::new(1);
    for seed in 0..30 {
        let mut g = random_map(16 + seed as usize % 5, 13 + seed as usize % 4, seed, [0, 20, 35][seed as usize % 3]);
        g.corner_cutting = seed % 2 == 0;
        let n = g.num_vertices();
        let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
        let mut d = new_dstar(&g, s, t);
        d.compute_shortest_path();
        let want = dijkstra(&g, s, t).cost.unwrap_or(INF);
        let got = d.start_distance();
        if g.terrain(s) == WALL || g.terrain(t) == WALL {
            continue;
        }
        assert_eq!(got, want, "seed {seed}");
    }
}

#[test]
fn g_of_start_equals_fresh_dijkstra_after_random_edit_batches_with_moves() {
    for seed in 0..25u64 {
        let mut rng = Rng::new(seed + 100);
        let mut g = random_map(24, 20, seed, 15);
        g.corner_cutting = seed % 3 == 0;
        let n = g.num_vertices();
        // pick passable endpoints
        let pick = |rng: &mut Rng, g: &mut Grid| loop {
            let id = rng.below(n) as u32;
            if g.terrain(id) != WALL {
                break id;
            }
        };
        let s = pick(&mut rng, &mut g);
        let t = pick(&mut rng, &mut g);
        let mut d = new_dstar(&g, s, t);
        d.compute_shortest_path();
        for round in 0..30 {
            // robot walks 0-3 steps
            for _ in 0..rng.below(4) {
                if let Some(nx) = d.next_step() {
                    d.move_to(nx);
                }
            }
            let old = d.graph().clone();
            let k = 1 + rng.below(6);
            let cells = random_edits(&mut d, &mut rng, k);
            // occasionally toggle corner cutting (affects every cell)
            let all: Vec<u32>;
            let cells = if round % 11 == 5 {
                let flag = d.graph().corner_cutting;
                d.graph_mut().corner_cutting = !flag;
                all = (0..n as u32).collect();
                &all[..]
            } else {
                &cells[..]
            };
            apply(&mut d, &old, cells);
            let want = truth(d.graph(), d.start, d.goal);
            assert_eq!(d.start_distance(), want, "seed {seed} round {round}");
        }
    }
}

#[test]
fn robot_walk_cost_equals_g_start_once_map_stops_changing() {
    let mut checked = 0;
    for seed in 0..20u64 {
        let mut rng = Rng::new(seed + 7);
        let g = random_map(30, 24, seed, 12);
        let n = g.num_vertices();
        let (s, t) = (g.id(1, 1), g.id(28, 22));
        if g.terrain(s) == WALL || g.terrain(t) == WALL {
            continue;
        }
        let mut d = new_dstar(&g, s, t);
        d.compute_shortest_path();
        for _ in 0..15 {
            if let Some(nx) = d.next_step() {
                d.move_to(nx);
            }
            let old = d.graph().clone();
            let cells = random_edits(&mut d, &mut rng, 4);
            apply(&mut d, &old, &cells);
        }
        let _ = n;
        let promised = d.start_distance();
        if promised >= INF {
            continue;
        }
        // map is frozen now: walk and add up real edge costs
        let mut walked = 0;
        let mut steps = 0;
        while d.start != d.goal {
            let nx = d.next_step().expect("path promised");
            walked += d.graph().edge_cost(d.start, nx).unwrap();
            d.move_to(nx);
            steps += 1;
            assert!(steps < 10_000);
        }
        assert_eq!(walked, promised, "seed {seed}");
        checked += 1;
    }
    assert!(checked >= 5);
}

#[test]
fn dstar_beats_rerunning_astar_on_local_edits() {
    // open-ish terrain, robot walks across while single cells near its path change
    let (mut d_total, mut a_total) = (0u64, 0u64);
    for seed in 0..6u64 {
        let mut rng = Rng::new(seed + 50);
        let g = random_map(80, 60, seed, 8);
        let (s, t) = (g.id(3, 30), g.id(76, 30));
        let mut d = new_dstar(&g, s, t);
        d.compute_shortest_path();
        if d.start_distance() >= INF {
            continue;
        }
        for _ in 0..40 {
            if let Some(nx) = d.next_step() {
                d.move_to(nx);
            } else {
                break;
            }
            let old = d.graph().clone();
            // edit a cell near the planned path ahead of the robot
            let plan = d.plan(200);
            let cells: Vec<u32> = (0..2)
                .filter_map(|_| {
                    let c = plan.get(3 + rng.below(25))?;
                    if *c == d.goal || *c == d.start {
                        return None;
                    }
                    let (x, y) = d.graph().xy(*c);
                    let t = [WALL, SWAMP, FOREST][rng.below(3)];
                    d.graph_mut().set(x, y, t);
                    Some(*c)
                })
                .collect();
            let before = d.stats.expanded;
            apply(&mut d, &old, &cells);
            d_total += d.stats.expanded - before;
            let a = astar(d.graph(), d.start, d.goal, d.graph().heuristic_to(d.goal));
            a_total += a.stats.expanded;
            assert_eq!(a.cost.unwrap_or(INF), d.start_distance());
        }
    }
    assert!(d_total * 2 < a_total, "D* Lite {d_total} vs repeated A* {a_total}");
}

#[test]
fn diff_edges_covers_diagonals_through_the_edited_cell() {
    let old = Grid::new(5, 5, GRASS);
    let mut new = old.clone();
    new.set(2, 2, WALL);
    let ch = diff_edges(&old, &new, &[new.id(2, 2)]);
    // a diagonal passing beside the wall changed: (1,2) -> (2,3) needs (2,2) passable
    assert!(ch.iter().any(|c| c.u == new.id(1, 2) && c.v == new.id(2, 3) && c.new == INF));
    // and every reported change really differs, in both grids' own terms
    for c in &ch {
        assert_eq!(c.old, old.edge_between(c.u, c.v).unwrap_or(INF));
        assert_eq!(c.new, new.edge_between(c.u, c.v).unwrap_or(INF));
    }
}
