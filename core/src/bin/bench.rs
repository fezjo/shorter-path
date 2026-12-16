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
    if matches!(args.get(1).map(String::as_str), Some("extra" | "tierbc")) {
        extra(&args[2..]);
        return;
    }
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

/// `bench extra [w h seeds queries]` (alias `tierbc`): the extra pane algorithms, averages over random reachable queries
/// (Manhattan distance >= (w+h)/4 so queries are not trivial). All exact algorithms are asserted equal to Dijkstra.
fn extra(args: &[String]) {
    use spcore::adaptive::{AdaptiveAStar, AdaptiveState};
    use spcore::ara::{AraStar, DEFAULT_SCHEDULE};
    use spcore::es::EsTree;
    use spcore::graph::Graph;
    use spcore::grid::{Grid, GRASS, WALL};
    use spcore::hpa::{Hpa, HpaSearch};
    use spcore::hublabel::{order_by_ch, HubLabels};
    use spcore::jps::Jps;
    use spcore::phast::Phast;
    use spcore::search::Search;
    use std::sync::Mutex;
    let arg = |i: usize, d: usize| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (w, h, seeds, queries) = (arg(0, 96), arg(1, 64), arg(2, 4), arg(3, 25));
    println!("Extra algorithms on {w}x{h} maps, {seeds} seeds x {queries} queries; `expanded` averages (the headline counter)\n");
    for (name, kind) in [("random 15% walls", MapKind::RandomWalls), ("roads over grass", MapKind::RoadsOverGrass), ("noise terrain", MapKind::Noise)] {
        let (mut n, mut e_a, mut e_ara, mut e_ara1, mut ara_first, mut ara_iters) = (0u64, 0u64, 0u64, 0u64, 0f64, 0u64);
        let (mut e_hpa, mut hpa_ratio, mut hpa_worst) = (0u64, 0f64, 1f64);
        let (mut e_ad2, mut e_a2) = (0u64, 0u64);
        let (mut hl_scanned, mut hl_avg, mut hl_ms) = (0u64, 0f64, 0f64);
        let (mut ph_sweep, mut dij_all) = (0u64, 0u64);
        for seed in 0..seeds as u64 {
            let grid = generate(kind, w, h, seed, 15);
            let hpa = Hpa::build(&grid, 10);
            let ch = Arc::new(Ch::build(&grid, ChParams::default()));
            let hl = Arc::new(HubLabels::build(&grid, &order_by_ch(&ch)));
            hl_avg += hl.avg_label_size();
            hl_ms += hl.stats.build_us as f64 / 1000.0;
            let ph = Phast::new(&ch);
            let mut rng = Rng::new(seed + 7);
            let mut got = 0;
            for _ in 0..queries * 40 {
                if got >= queries {
                    break;
                }
                let (s, t) = (rng.below(w * h) as u32, rng.below(w * h) as u32);
                let (a, b) = (grid.xy(s), grid.xy(t));
                if grid.terrain(s) == WALL || grid.terrain(t) == WALL || a.0.abs_diff(b.0) + a.1.abs_diff(b.1) < (w + h) / 4 {
                    continue;
                }
                let d = dijkstra(&grid, s, t);
                let Some(opt) = d.cost else { continue };
                got += 1;
                n += 1;
                let a_star = astar(&grid, s, t, grid.heuristic_to(t));
                e_a += a_star.stats.expanded;
                // ARA*: default schedule, and eps = 1 alone
                let mut ara = AraStar::new(&grid, s, t, grid.heuristic_owned(t), DEFAULT_SCHEDULE.to_vec());
                ara.run();
                assert_eq!(ara.stats.path_cost, opt);
                e_ara += ara.stats.expanded;
                ara_iters += ara.iters.len() as u64;
                ara_first += ara.iters[0].path_cost as f64 / opt as f64;
                let mut one = AraStar::new(&grid, s, t, grid.heuristic_owned(t), vec![100]);
                one.run();
                e_ara1 += one.stats.expanded;
                // HPA*
                let mut q = HpaSearch::new(&hpa, s, t);
                q.run();
                e_hpa += q.stats().expanded;
                let r = q.stats().path_cost as f64 / opt as f64;
                hpa_ratio += r;
                hpa_worst = hpa_worst.max(r);
                // hub labels
                let (dl, _, scanned) = hl.query(s, t);
                assert_eq!(dl, opt);
                hl_scanned += scanned;
                // Adaptive A*: second search after walling the middle of the first route
                let st = Arc::new(Mutex::new(AdaptiveState::new(&grid, t)));
                let ga = Arc::new(grid.clone());
                AdaptiveAStar::new(ga, s, t, st.clone()).run();
                let path = astar(&grid, s, t, grid.heuristic_to(t)).path;
                let mut g2 = grid.clone();
                let mid = path[path.len() / 2];
                if mid != s && mid != t {
                    let (x, y) = grid.xy(mid);
                    for dy in 0..3usize {
                        g2.set(x, (y + dy).min(h - 1), WALL);
                    }
                }
                let a2 = astar(&g2, s, t, g2.heuristic_to(t));
                let mut ad = AdaptiveAStar::new(Arc::new(g2.clone()), s, t, st);
                ad.run();
                assert_eq!(ad.stats().path_cost, a2.cost.unwrap_or(spcore::graph::INF));
                e_ad2 += ad.stats().expanded;
                e_a2 += a2.stats.expanded;
                // PHAST sweep vs Dijkstra one-to-all (every vertex)
                let _ = ph.one_to_all(&ch, s);
                ph_sweep += ph.order.len() as u64;
                dij_all += grid.num_vertices() as u64;
            }
        }
        let c = n.max(1);
        println!("== {name} ({n} queries)");
        println!("  A* {} | ARA* 3>2>1.5>1 total {} in {:.1} iterations (first path {:+.1}% over optimal), ARA* eps=1 alone {}", e_a / c, e_ara / c, ara_iters as f64 / c as f64, (ara_first / c as f64 - 1.0) * 100.0, e_ara1 / c);
        println!("  Adaptive A*, 2nd search after a 3-cell wall on the route: {} expanded vs A* from scratch {}", e_ad2 / c, e_a2 / c);
        println!("  HPA* b=10: {} expanded (A* {}), mean quality ratio {:.3}, worst {:.3}", e_hpa / c, e_a / c, hpa_ratio / c as f64, hpa_worst);
        println!("  hub labels (CH order): avg label {:.1} entries, built in {:.0} ms/map, query scans {} label entries", hl_avg / seeds as f64, hl_ms / seeds as f64, hl_scanned / c);
        println!("  PHAST one-to-all sweeps {} vertices per source (= every vertex; Dijkstra settles {})", ph_sweep / c, dij_all / c);
    }
    // Uniform-terrain algorithms (JPS, Even-Shiloach)
    let (mut n, mut e_a, mut e_j, mut scans, mut e_d, mut r_a) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut es_work, mut es_fresh, mut es_updates) = (0u64, 0u64, 0u64);
    for seed in 0..seeds as u64 {
        let mut grid: Grid = generate(MapKind::RandomWalls, w, h, seed, 15);
        for c in grid.cells.iter_mut() {
            if *c != WALL {
                *c = GRASS;
            }
        }
        grid.corner_cutting = false;
        let ga = Arc::new(grid.clone());
        let mut rng = Rng::new(seed + 99);
        let mut got = 0;
        for _ in 0..queries * 40 {
            if got >= queries {
                break;
            }
            let (s, t) = (rng.below(w * h) as u32, rng.below(w * h) as u32);
            let (a, b) = (grid.xy(s), grid.xy(t));
            if grid.terrain(s) == WALL || grid.terrain(t) == WALL || a.0.abs_diff(b.0) + a.1.abs_diff(b.1) < (w + h) / 4 {
                continue;
            }
            let d = dijkstra(&grid, s, t);
            let Some(opt) = d.cost else { continue };
            got += 1;
            n += 1;
            let hh = |u: u32| {
                let (ax, ay) = grid.xy(u);
                let (bx, by) = grid.xy(t);
                let (dx, dy) = (ax.abs_diff(bx) as u64, ay.abs_diff(by) as u64);
                100 * (1000 * (dx.max(dy) - dx.min(dy)) + 1414 * dx.min(dy))
            };
            let a_star = astar(&grid, s, t, hh);
            assert_eq!(a_star.cost, Some(opt));
            let mut j = Jps::new(ga.clone(), s, t);
            j.run();
            assert_eq!(j.stats().path_cost, opt);
            e_a += a_star.stats.expanded;
            r_a += a_star.stats.relaxed;
            e_j += j.stats().expanded;
            e_d += d.stats.expanded;
            scans += j.scan_steps;
        }
        // Even-Shiloach: single wall clicks from a fixed source
        let src = (0..grid.cells.len() as u32).find(|&v| grid.terrain(v) != WALL).unwrap();
        let (mut tree, _, _) = EsTree::build(&grid, src);
        let mut g2 = grid.clone();
        for _ in 0..40 {
            let c = rng.below(w * h) as u32;
            if c == src || g2.terrain(c) == WALL {
                continue;
            }
            let (x, y) = g2.xy(c);
            g2.set(x, y, WALL);
            let reach = tree.reachable() as u64;
            let (_, work) = tree.update(&g2).expect("deletion");
            es_work += work.reexamined;
            es_fresh += reach;
            es_updates += 1;
        }
    }
    let c = n.max(1);
    println!("== uniform terrain (all grass, 15% walls, no corner cutting), {n} queries");
    println!("  Dijkstra {} | A* (exact heuristic) {} expanded, {} edges relaxed | JPS {} jump points expanded, {} cell steps scanned by the jumps", e_d / c, e_a / c, r_a / c, e_j / c, scans / c);
    println!("  Even-Shiloach, single random wall clicks: {} vertices re-examined per click vs {} for a BFS from scratch ({} clicks)", es_work / es_updates.max(1), es_fresh / es_updates.max(1), es_updates);
}
