use spcore::astar::dijkstra;
use spcore::dstar::DStarLite;
use spcore::fog::*;
use spcore::gen::random_map;
use spcore::graph::*;
use spcore::grid::*;
use spcore::rng::Rng;

/// The scenario loop of the GUI, headless: move on the belief, sense, repair.
fn walk(truth: &mut Grid, s: u32, t: u32, radius: u32, edits: &mut impl FnMut(&mut Grid, u32, usize)) -> (bool, u32, usize) {
    let mut fog = Fog::new(truth.w, truth.h, radius);
    let known0 = blank_known(truth);
    let (known, _) = fog.sense(truth, &known0, s);
    let mut d = DStarLite::new(known.clone(), s, t, truth.octile_fn());
    d.compute_shortest_path();
    let mut robot = s;
    let mut steps = 0;
    while robot != t && steps < 4 * truth.cells.len() {
        let Some(nx) = d.next_step() else { return (false, robot, steps) };
        assert_ne!(truth.terrain(nx), WALL, "the robot stepped into a wall at step {steps}");
        assert!(truth.edge_cost(robot, nx).is_some(), "illegal move");
        d.move_to(nx);
        robot = nx;
        steps += 1;
        edits(truth, robot, steps);
        let (next, changed) = fog.sense(truth, d.graph(), robot);
        if !changed.is_empty() {
            let old = std::mem::replace(d.graph_mut(), next.clone());
            let ch = diff_edges(&old, &next, &changed);
            d.update_edges(&ch);
        }
        d.compute_shortest_path();
    }
    (robot == t, robot, steps)
}

#[test]
fn robot_in_fog_reaches_any_reachable_goal_without_hitting_walls() {
    let mut rng = Rng::new(4);
    let mut reached = 0;
    for seed in 0..30u64 {
        let mut truth = random_map(30, 22, seed, 28);
        truth.corner_cutting = seed % 2 == 1;
        let n = truth.cells.len();
        let (mut s, mut t) = (rng.below(n) as u32, rng.below(n) as u32);
        while truth.terrain(s) == WALL {
            s = rng.below(n) as u32;
        }
        while truth.terrain(t) == WALL {
            t = rng.below(n) as u32;
        }
        let reachable = dijkstra(&truth, s, t).cost.is_some();
        let (ok, _, _) = walk(&mut truth, s, t, 2 + (seed % 5) as u32, &mut |_, _, _| {});
        if reachable {
            assert!(ok, "seed {seed}: reachable goal not reached");
            reached += 1;
        } else {
            assert!(!ok);
        }
    }
    assert!(reached > 15);
}

#[test]
fn robot_copes_with_edits_made_while_it_walks() {
    let mut rng = Rng::new(9);
    for seed in 0..15u64 {
        let mut truth = random_map(30, 22, seed, 15);
        let n = truth.cells.len();
        let (s, t) = (0u32, (n - 1) as u32);
        truth.cells[0] = GRASS;
        truth.cells[n - 1] = GRASS;
        let mut r2 = Rng::new(seed + 100);
        let mut edit = |g: &mut Grid, robot: u32, step: usize| {
            if step.is_multiple_of(3) {
                let c = r2.below(g.cells.len());
                if c as u32 != robot && c != 0 && c != g.cells.len() - 1 {
                    g.cells[c] = [WALL, GRASS, 50, 400][r2.below(4)];
                }
            }
        };
        let _ = rng.below(2);
        // the goal may become unreachable: only demand legal moves (asserted inside `walk`)
        let (_ok, _, steps) = walk(&mut truth, s, t, 4, &mut edit);
        assert!(steps < 4 * n);
    }
}

#[test]
fn sensor_disc_and_belief() {
    let truth = random_map(20, 20, 1, 30);
    let mut fog = Fog::new(20, 20, 3);
    let known = blank_known(&truth);
    let at = truth.id(10, 10);
    let (k2, changed) = fog.sense(&truth, &known, at);
    assert!(changed.iter().all(|&c| truth.cells[c as usize] != GRASS));
    for c in fog.disc(&truth, at) {
        assert_eq!(k2.cells[c as usize], truth.cells[c as usize]);
        assert!(fog.seen[c as usize]);
    }
    assert_eq!(fog.seen.iter().filter(|&&s| s).count(), fog.disc(&truth, at).len());
    assert_eq!(k2.cells[truth.id(0, 0) as usize], GRASS);
}
