use spcore::astar::*;
use spcore::ch::*;
use spcore::gen::random_map;
use spcore::graph::*;
use spcore::hublabel::*;
use spcore::rng::Rng;
use spcore::road::*;
use spcore::search::Search;
use std::sync::Arc;

fn check<G: Graph>(g: &G, order: &[u32], rng: &mut Rng, what: &str) -> HubLabels {
    let n = g.num_vertices();
    let hl = HubLabels::build(g, order);
    // labels sorted by hub rank, each vertex has itself as a hub with distance 0
    for v in 0..n {
        for l in [&hl.out[v], &hl.inn[v]] {
            assert!(l.windows(2).all(|w| w[0].hub < w[1].hub), "{what}: unsorted label");
        }
    }
    for _ in 0..80 {
        let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
        let d = dijkstra(g, s, t);
        let (q, hub, _) = hl.query(s, t);
        assert_eq!(q, d.cost.unwrap_or(INF), "{what}: {s}->{t}");
        if let Some(c) = d.cost {
            let p = hl.path(s, t);
            validate_path(g, &p, s, t, c).unwrap_or_else(|e| panic!("{what}: {s}->{t} via {hub:?}: {e}"));
            // the stepping query agrees
            let mut hq = HubQuery::new(Arc::new(hl.clone()), s, t);
            hq.run();
            assert_eq!(hq.stats().path_cost, c);
        } else {
            assert!(hl.path(s, t).is_empty());
        }
    }
    hl
}

#[test]
fn hub_labels_match_dijkstra_on_grids() {
    let mut rng = Rng::new(51);
    for seed in 0..8u64 {
        let mut g = random_map(14, 12, seed, [0, 20, 35][seed as usize % 3]);
        g.corner_cutting = seed % 2 == 1;
        let ord = order_by_degree(&g, seed);
        check(&g, &ord, &mut rng, "grid degree");
        let ch = Ch::build(&g, ChParams::default());
        check(&g, &order_by_ch(&ch), &mut rng, "grid ch");
    }
}

#[test]
fn hub_labels_match_dijkstra_on_directed_road_graphs() {
    let mut rng = Rng::new(52);
    for seed in 0..6u64 {
        let g = synthetic_road(&RoadParams { w: 12, h: 11, seed, ..Default::default() });
        let ch = Ch::build(&g, ChParams::default());
        let hl = check(&g, &order_by_ch(&ch), &mut rng, "road ch");
        check(&g, &order_by_degree(&g, 3), &mut rng, "road degree");
        // directed: out and in labels differ somewhere
        assert!((0..g.num_vertices()).any(|v| hl.out[v].len() != hl.inn[v].len() || hl.out[v] != hl.inn[v]));
    }
}

#[test]
fn a_good_order_makes_smaller_labels() {
    let g = random_map(24, 24, 4, 10);
    let ch = Ch::build(&g, ChParams::default());
    let good = HubLabels::build(&g, &order_by_ch(&ch));
    let bad: Vec<u32> = (0..g.num_vertices() as u32).collect(); // row-major order
    let worse = HubLabels::build(&g, &bad);
    let deg = HubLabels::build(&g, &order_by_degree(&g, 1));
    eprintln!("24x24 random map, avg label size: CH order {:.1}, degree order {:.1}, row-major order {:.1}", good.avg_label_size(), deg.avg_label_size(), worse.avg_label_size());
    assert!(good.avg_label_size() < worse.avg_label_size(), "{} vs {}", good.avg_label_size(), worse.avg_label_size());
}
