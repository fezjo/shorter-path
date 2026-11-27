use spcore::astar::*;
use spcore::ch::*;
use spcore::gen::random_map;
use spcore::graph::*;
use spcore::grid::*;
use spcore::phast::*;
use spcore::phast_grid::*;
use spcore::rng::Rng;
use spcore::search::Search;
use std::sync::Arc;

#[test]
fn animated_phast_and_rphast_match_dijkstra_and_core_phast() {
    let mut rng = Rng::new(41);
    for seed in 0..8u64 {
        let mut g = random_map(28, 20, seed, [0, 15, 30][seed as usize % 3]);
        g.corner_cutting = seed % 2 == 1;
        let n = g.num_vertices();
        let ch = Arc::new(Ch::build(&g, ChParams::default()));
        let ph = Phast::new(&ch);
        for _ in 0..3 {
            let s = rng.below(n) as u32;
            if g.terrain(s) == WALL {
                continue;
            }
            let truth = sssp(&g, s, false);
            // one-to-all
            let mut a = PhastSearch::new(ch.clone(), &ph, s, s, None);
            a.run();
            assert_eq!(a.d, truth, "seed {seed}: PHAST field from {s}");
            assert_eq!(a.d, ph.one_to_all(&ch, s).0);
            assert!(a.stats().expanded as usize >= a.upward_settled());
            // RPHAST with clustered and random targets
            for (k, cluster) in [(1usize, false), (12, true), (30, false)] {
                let goal = rng.below(n) as u32;
                if g.terrain(goal) == WALL {
                    continue;
                }
                let targets = pick_targets(&g, goal, k, cluster, seed);
                assert!(targets.contains(&goal));
                let mut r = PhastSearch::new(ch.clone(), &ph, s, goal, Some(&targets));
                r.run();
                for &t in &targets {
                    assert_eq!(r.d[t as usize], truth[t as usize], "seed {seed}: RPHAST target {t}");
                }
                assert_eq!(r.stats().path_cost, truth[goal as usize]);
                let sel = r.sel.as_ref().unwrap();
                assert!(sel.set.len() <= n);
                assert!(r.sweep_len() == sel.set.len());
                // every value the sweep computed is a valid upper bound and never below the truth
                for (dv, tv) in r.d.iter().zip(&truth) {
                    assert!(dv >= tv);
                }
            }
        }
    }
}

#[test]
fn clustered_rphast_set_is_small() {
    let g = random_map(60, 60, 2, 10);
    let ch = Arc::new(Ch::build(&g, ChParams::default()));
    let ph = Phast::new(&ch);
    let goal = g.id(50, 50);
    let targets = pick_targets(&g, goal, 25, true, 1);
    let r = PhastSearch::new(ch, &ph, g.id(5, 5), goal, Some(&targets));
    assert!(r.sweep_len() < g.num_vertices(), "restricted set {} of {}", r.sweep_len(), g.num_vertices());
}
