use spcore::astar::{dijkstra, validate_path};
use spcore::cch::{Cch, CchSearch};
use spcore::gen::random_map;
use spcore::graph::Graph;
use spcore::grid::*;
use spcore::rng::Rng;
use spcore::search::Search;

#[test]
fn cch_search_replays_the_query_and_follows_terrain_edits() {
    let mut rng = Rng::new(8);
    for seed in 0..8u64 {
        let mut grid = random_map(28, 20, seed, 20);
        grid.corner_cutting = seed % 2 == 1;
        let mut cch = Cch::for_grid_size(grid.w, grid.h);
        cch.customize(&grid);
        for round in 0..6 {
            let n = grid.num_vertices();
            for _ in 0..3 {
                for _ in 0..4 {
                    let c = rng.below(n);
                    grid.cells[c] = [WALL, 50, 100, 200, 400][rng.below(5)];
                }
                cch.customize(&grid); // same structure, new metric
            }
            for _ in 0..10 {
                let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
                let want = dijkstra(&grid, s, t);
                let stall = round % 2 == 0;
                let mut q = CchSearch::new(&cch, s, t, stall);
                q.run();
                assert!(q.finished());
                let got = q.stats().path_cost;
                assert_eq!(want.cost.unwrap_or(spcore::graph::INF), got, "{s}->{t}");
                if want.cost.is_some() {
                    validate_path(&grid, &q.path(), s, t, got).unwrap();
                }
                assert_eq!(q.stats().expanded, cch.query_opt(s, t, stall).stats.expanded);
            }
        }
    }
}
