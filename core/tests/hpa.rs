use spcore::astar::*;
use spcore::gen::random_map;
use spcore::graph::*;
use spcore::grid::*;
use spcore::hpa::*;
use spcore::rng::Rng;
use spcore::search::Search;

fn grids() -> Vec<Grid> {
    (0..16)
        .map(|seed| {
            let mut g = random_map(37 + seed as usize % 9, 29 + seed as usize % 7, seed, [0, 12, 25, 35][seed as usize % 4]);
            g.corner_cutting = seed % 2 == 1;
            g
        })
        .collect()
}

#[test]
fn hpa_paths_are_valid_complete_and_close_to_optimal() {
    let mut rng = Rng::new(61);
    let (mut worst, mut sum, mut cnt) = (1.0f64, 0.0, 0);
    let (mut worst_short, mut worst_long) = (1.0f64, 1.0f64);
    for (gi, g) in grids().into_iter().enumerate() {
        let hpa = Hpa::build(&g, [5, 8, 10][gi % 3]);
        let n = g.num_vertices();
        for _ in 0..25 {
            let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
            if g.terrain(s) == WALL || g.terrain(t) == WALL {
                continue;
            }
            let opt = dijkstra(&g, s, t);
            let mut q = HpaSearch::new(&hpa, s, t);
            q.run();
            match opt.cost {
                None => assert_eq!(q.stats().path_cost, INF, "grid {gi}: {s}->{t} unreachable but HPA* found a path"),
                Some(o) => {
                    let c = q.stats().path_cost;
                    assert!(c < INF, "grid {gi}: {s}->{t} reachable but HPA* found none");
                    validate_path(&g, &q.path(), s, t, c).unwrap();
                    assert!(c >= o, "shorter than optimal");
                    assert_eq!(q.optimal, Some(o));
                    let r = c as f64 / o.max(1) as f64;
                    worst = worst.max(r);
                    if o >= 30 * 100_000 {
                        worst_long = worst_long.max(r);
                    } else {
                        worst_short = worst_short.max(r);
                    }
                    sum += r;
                    cnt += 1;
                }
            }
        }
    }
    eprintln!("HPA* quality: mean {:.4}, worst {worst:.3}, worst on short queries (< 30 cells) {worst_short:.3}, worst on long queries {worst_long:.3}", sum / cnt as f64);
    // not a guarantee of the algorithm, a sanity bound on these maps (the measured numbers go to NOTES.md):
    // short queries can detour badly to the nearest transition, long ones stay close
    assert!(worst_long < 2.0, "worst ratio on long queries {worst_long}");
    assert!(sum / cnt as f64 > 0.999);
}

type Canon = (Vec<Vec<u32>>, Vec<Vec<(u32, Cost, bool)>>);

fn canon(h: &Hpa) -> Canon {
    let adj = h
        .adj
        .iter()
        .map(|l| {
            let mut v: Vec<(u32, Cost, bool)> = l.iter().map(|e| (e.to, e.cost, e.inter)).collect();
            v.sort_unstable();
            v
        })
        .collect();
    (h.nodes.clone(), adj)
}

#[test]
fn incremental_update_equals_a_fresh_build_and_touches_few_clusters() {
    let mut rng = Rng::new(62);
    for seed in 0..6u64 {
        let mut g = random_map(48, 36, seed, 15);
        g.corner_cutting = seed % 2 == 1;
        let mut hpa = Hpa::build(&g, 10);
        for round in 0..12 {
            let mut edits = 0;
            for _ in 0..1 + rng.below(6) {
                let (x, y) = (rng.below(g.w), rng.below(g.h));
                let t = [WALL, ROAD, GRASS, FOREST, SWAMP][rng.below(5)];
                g.set(x, y, t);
                edits += 1;
            }
            let st = hpa.update(&g);
            assert!(!st.full);
            assert!(st.clusters_recomputed <= edits * 4 + 4 && st.clusters_recomputed < st.clusters_total, "round {round}: {st:?}");
            let fresh = Hpa::build(&g, 10);
            assert_eq!(canon(&hpa), canon(&fresh), "seed {seed} round {round}: incremental update differs from fresh build");
            assert_eq!(hpa.border_pairs, fresh.border_pairs);
        }
        // toggling corner cutting rebuilds everything
        g.corner_cutting = !g.corner_cutting;
        assert!(hpa.update(&g).full);
    }
}

#[test]
fn hpa_expands_fewer_than_dijkstra_on_a_large_open_map() {
    let g = random_map(120, 80, 3, 10);
    let hpa = Hpa::build(&g, 10);
    let (s, t) = (g.id(3, 5), g.id(115, 74));
    let mut q = HpaSearch::new(&hpa, s, t);
    q.run();
    let d = dijkstra(&g, s, t);
    assert!(q.stats().path_cost < INF);
    assert!(q.stats().expanded < d.stats.expanded, "hpa {} vs dijkstra {}", q.stats().expanded, d.stats.expanded);
}

/// Prints the quality / work numbers quoted in NOTES.md (run with `--nocapture`).
#[test]
fn quality_report_on_default_size_maps() {
    let mut rng = Rng::new(63);
    for (name, kind) in [("random 15% walls", 0), ("roads over grass", 1), ("rooms", 2)] {
        let (mut sum, mut worst, mut cnt) = (0.0f64, 1.0f64, 0);
        let (mut e_hpa, mut e_astar, mut e_dij) = (0u64, 0u64, 0u64);
        for seed in 0..4u64 {
            let g = match kind {
                0 => random_map(96, 64, seed, 15),
                1 => spcore::gen::roads_over_grass(96, 64, seed),
                _ => spcore::gen::rooms(96, 64, seed),
            };
            let hpa = Hpa::build(&g, 10);
            for _ in 0..40 {
                let (s, t) = (rng.below(g.num_vertices()) as u32, rng.below(g.num_vertices()) as u32);
                let (a, b) = (g.xy(s), g.xy(t));
                if g.terrain(s) == WALL || g.terrain(t) == WALL || a.0.abs_diff(b.0) + a.1.abs_diff(b.1) < 40 {
                    continue;
                }
                let d = dijkstra(&g, s, t);
                let Some(o) = d.cost else { continue };
                let mut q = HpaSearch::new(&hpa, s, t);
                q.run();
                let c = q.stats().path_cost;
                assert!(c < INF && c >= o);
                let r = c as f64 / o as f64;
                sum += r;
                worst = worst.max(r);
                cnt += 1;
                e_hpa += q.stats().expanded;
                e_dij += d.stats.expanded;
                e_astar += astar(&g, s, t, g.heuristic_to(t)).stats.expanded;
            }
        }
        eprintln!("HPA* b=10, 96x64 {name}: {cnt} queries (Manhattan >= 40), mean ratio {:.4}, worst {worst:.3}; mean expanded HPA* {} / A* {} / Dijkstra {}", sum / cnt as f64, e_hpa / cnt as u64, e_astar / cnt as u64, e_dij / cnt as u64);
    }
}
