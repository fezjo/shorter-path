use spcore::astar::*;
use spcore::ch::*;
use spcore::gen::random_map;
use spcore::graph::*;
use spcore::phast::*;
use spcore::rng::Rng;
use spcore::road::*;

fn check<G: Graph>(g: &G, rng: &mut Rng, what: &str) {
    let n = g.num_vertices();
    let ch = Ch::build(g, ChParams::default());
    let ph = Phast::new(&ch);
    for _ in 0..4 {
        let s = rng.below(n) as u32;
        let (d, st) = ph.one_to_all(&ch, s);
        assert_eq!(d, sssp(g, s, false), "{what}: one-to-all from {s}");
        assert!(st.upward_settled >= 1);
        let (d, _) = ph.all_to_one(&ch, s);
        assert_eq!(d, sssp(g, s, true), "{what}: all-to-one to {s}");
    }
    let mut scratch = RphastScratch::new(n);
    for k in [1usize, 5, 20] {
        let targets: Vec<u32> = (0..k).map(|_| rng.below(n) as u32).collect();
        let sources: Vec<u32> = (0..6).map(|_| rng.below(n) as u32).collect();
        let sel = ph.select(&ch, &targets);
        assert!(targets.iter().all(|t| sel.set.contains(t)));
        assert!(sel.set.len() <= n);
        let table = table_buckets(&ch, &sources, &targets);
        for (si, &s) in sources.iter().enumerate() {
            let truth = sssp(g, s, false);
            let want: Vec<Cost> = targets.iter().map(|&t| truth[t as usize]).collect();
            assert_eq!(ph.rphast_query(&ch, &sel, s, &mut scratch), want, "{what}: rphast {k} targets from {s}");
            assert_eq!(&table[si * k..(si + 1) * k], &want[..], "{what}: buckets");
        }
    }
}

#[test]
fn phast_rphast_and_buckets_match_dijkstra_on_grids_with_unreachable_cells() {
    let mut rng = Rng::new(8);
    for seed in 0..8u64 {
        let mut g = random_map(22, 18, seed, [0, 20, 38][seed as usize % 3]);
        g.corner_cutting = seed % 2 == 1;
        check(&g, &mut rng, "grid");
    }
}

#[test]
fn phast_rphast_and_buckets_match_dijkstra_on_directed_road_graphs() {
    let mut rng = Rng::new(9);
    for seed in 0..6u64 {
        let g = synthetic_road(&RoadParams { w: 16, h: 14, seed, ..Default::default() });
        check(&g, &mut rng, "road");
    }
}

#[test]
fn rphast_restricted_set_is_much_smaller_than_the_graph_for_few_targets() {
    let g = random_map(60, 60, 4, 10);
    let ch = Ch::build(&g, ChParams::default());
    let ph = Phast::new(&ch);
    let sel = ph.select(&ch, &[100, 2000, 3000]);
    assert!(sel.set.len() * 3 < g.num_vertices(), "restricted set {} of {}", sel.set.len(), g.num_vertices());
}
