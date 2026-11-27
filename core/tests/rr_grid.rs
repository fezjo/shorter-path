use spcore::gen::random_map;
use spcore::grid::*;
use spcore::rng::Rng;
use spcore::rr_grid::*;
use spcore::search::Search;

#[test]
fn grid_rr_matches_dijkstra_after_edit_batches_and_replays() {
    let mut rng = Rng::new(5);
    for seed in 0..10u64 {
        let mut grid = random_map(30, 22, seed, 18);
        grid.corner_cutting = seed % 2 == 0;
        let n = (grid.w * grid.h) as u32;
        let mut s = rng.below(n as usize) as u32;
        while grid.terrain(s) == WALL {
            s = rng.below(n as usize) as u32;
        }
        let mut rr = GridRr::new(&grid, s);
        assert!(field_matches_dijkstra(&rr));
        for round in 0..12 {
            for _ in 0..1 + rng.below(4) {
                let c = rng.below(n as usize);
                if c as u32 != s {
                    grid.cells[c] = [WALL, 50, 100, 200, 400][rng.below(5)];
                }
            }
            if round == 7 {
                grid.corner_cutting = !grid.corner_cutting;
            }
            rr.sync(&grid);
            assert!(field_matches_dijkstra(&rr), "seed {seed} round {round}");
            assert!(rr.last.order.len() as u64 <= 2 * n as u64);
            let mut rp = rr.replay();
            let mut steps = 0;
            while rp.step() {
                steps += 1;
            }
            assert_eq!(steps + 1, rr.last.order.len().max(1));
            assert_eq!(rp.stats().expanded as usize, rr.last.order.len());
        }
    }
}

#[test]
fn small_edit_repairs_much_less_than_scratch() {
    let grid = random_map(60, 40, 3, 10);
    let mut rr = GridRr::new(&grid, 0);
    let mut g2 = grid.clone();
    let far = (grid.w * grid.h - 1) as usize;
    g2.cells[far - 3] = WALL;
    rr.sync(&g2);
    assert!(field_matches_dijkstra(&rr));
    assert!(rr.last.order.len() as u64 * 4 < rr.last.scratch_expanded, "{} vs {}", rr.last.order.len(), rr.last.scratch_expanded);
}
