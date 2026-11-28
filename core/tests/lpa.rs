use spcore::astar::{dijkstra, validate_path};
use spcore::gen::random_map;
use spcore::graph::*;
use spcore::grid::*;
use spcore::lpa::*;
use spcore::rng::Rng;
use spcore::search::Search;

#[test]
fn lpa_matches_dijkstra_after_random_edit_batches() {
    let mut rng = Rng::new(17);
    for seed in 0..14u64 {
        let mut grid = random_map(28, 20, seed, 22);
        grid.corner_cutting = seed % 2 == 0;
        let n = grid.num_vertices();
        let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
        let mut l = GridLpa::new(&grid, s, t);
        assert_eq!(l.lpa.distance(), dijkstra(&grid, s, t).cost.unwrap_or(INF), "initial seed {seed}");
        for round in 0..15 {
            for _ in 0..1 + rng.below(4) {
                let c = rng.below(n);
                if c as u32 != s && c as u32 != t {
                    grid.cells[c] = [WALL, 50, 100, 200, 400][rng.below(5)];
                }
            }
            if round == 9 {
                grid.corner_cutting = !grid.corner_cutting;
            }
            l.sync(&grid);
            let want = dijkstra(&grid, s, t);
            assert_eq!(l.lpa.distance(), want.cost.unwrap_or(INF), "seed {seed} round {round}");
            let p = l.lpa.path();
            match want.cost {
                Some(c) => validate_path(&grid, &p, s, t, c).unwrap(),
                None => assert!(p.is_empty()),
            }
            let mut rp = l.replay();
            rp.run();
            assert_eq!(rp.stats().path_cost, l.lpa.distance());
        }
    }
}

#[test]
fn lpa_repair_is_cheaper_than_rerunning_astar_for_local_edits() {
    let grid = random_map(60, 40, 5, 10);
    let n = grid.num_vertices();
    let (s, t) = (0u32, (n - 1) as u32);
    let mut l = GridLpa::new(&grid, s, t);
    let mut g2 = grid.clone();
    let mut rng = Rng::new(3);
    let mut cheaper = 0;
    for _ in 0..12 {
        // a wall right next to the current route
        let p = l.lpa.path();
        if p.len() < 4 {
            break;
        }
        let c = p[1 + rng.below(p.len() - 2)];
        g2.cells[c as usize] = WALL;
        l.sync(&g2);
        assert_eq!(l.lpa.distance(), dijkstra(&g2, s, t).cost.unwrap_or(INF));
        cheaper += (l.last.order.len() as u64 <= l.last.astar_expanded) as usize;
    }
    assert!(cheaper >= 9, "{cheaper}");
}
