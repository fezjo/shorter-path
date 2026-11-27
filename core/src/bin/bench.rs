//! Headless bench: runs the algorithms on seeded random maps and prints average counters.
//! usage: bench [w h wall% seeds queries kind]   kind = random | rooms | noise | roads
use spcore::alt::{Alt, LandmarkStrategy};
use spcore::astar::{astar, dijkstra};
use spcore::bidir::bidirectional;
use spcore::ch::{ch_query, Ch, ChParams};
use spcore::gen::{generate, MapKind};
use spcore::rng::Rng;
use std::sync::Arc;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |i: usize, d: usize| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (w, h, wall, seeds, queries) = (arg(1, 96), arg(2, 64), arg(3, 20), arg(4, 5), arg(5, 30));
    let kind = args.get(6).and_then(|s| MapKind::parse(s)).unwrap_or(MapKind::RandomWalls);
    println!("{kind:?} grid {w}x{h}, {wall}% walls (random kind only); average `expanded` over {queries} random reachable queries per map");
    println!(
        "{:>4} | {:>8} {:>8} {:>8} {:>8} {:>8} | {:>9} {:>9} {:>9} | {:>8} {:>8} {:>9} {:>8}",
        "seed", "dijkstra", "A*", "bidir", "ALT16", "CH", "dij us", "A* us", "CH us", "shortc", "up edges", "build ms", "max deg"
    );
    for seed in 0..seeds as u64 {
        let grid = generate(kind, w, h, seed, wall);
        let alt = Arc::new(Alt::build(&grid, 16, LandmarkStrategy::Farthest, true));
        let ch = Arc::new(Ch::build(&grid, ChParams::default()));
        let mut rng = Rng::new(seed + 1000);
        let mut sum = [0u64; 5];
        let mut us = [0u64; 3];
        let mut cnt = 0u64;
        for _ in 0..queries * 20 {
            if cnt as usize >= queries {
                break;
            }
            let (s, t) = (rng.below(w * h) as u32, rng.below(w * h) as u32);
            let d = dijkstra(&grid, s, t);
            let Some(c) = d.cost else { continue };
            let a = astar(&grid, s, t, grid.heuristic_to(t));
            let b = bidirectional(&grid, s, t);
            let l = astar(&grid, s, t, alt.heuristic(t, grid.heuristic_owned(t)));
            let q = ch_query(&ch, s, t, true);
            for r in [a.cost, b.cost, l.cost, q.cost] {
                assert_eq!(r, Some(c));
            }
            for (i, e) in [d.stats.expanded, a.stats.expanded, b.stats.expanded, l.stats.expanded, q.stats.expanded].into_iter().enumerate() {
                sum[i] += e;
            }
            us[0] += d.stats.wall_time_us;
            us[1] += a.stats.wall_time_us;
            us[2] += q.stats.wall_time_us;
            cnt += 1;
        }
        if cnt == 0 {
            continue;
        }
        println!(
            "{:>4} | {:>8} {:>8} {:>8} {:>8} {:>8} | {:>9} {:>9} {:>9} | {:>8} {:>8} {:>9.0} {:>8}",
            seed,
            sum[0] / cnt,
            sum[1] / cnt,
            sum[2] / cnt,
            sum[3] / cnt,
            sum[4] / cnt,
            us[0] / cnt,
            us[1] / cnt,
            us[2] / cnt,
            ch.build.shortcuts,
            ch.build.upward_edges,
            ch.build.contraction_ms,
            ch.build.max_up_degree
        );
    }
}
