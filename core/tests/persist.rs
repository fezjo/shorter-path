use spcore::alt::{Alt, LandmarkStrategy};
use spcore::astar::{astar, dijkstra};
use spcore::ch::{ch_query, Ch, ChParams};
use spcore::persist::*;
use spcore::road::{synthetic_roadgraph, RoadParams};
use std::sync::Arc;

#[test]
fn alt_and_ch_roundtrip_and_fingerprint_guard() {
    std::env::set_var("SHORTER_PATH_CACHE", std::env::temp_dir().join(format!("sp-persist-{}", std::process::id())));
    let rg = synthetic_roadgraph(&RoadParams { w: 15, h: 13, seed: 4, ..Default::default() });
    let g = &rg.graph;
    assert!(load_alt("t", g, 6).is_none() && load_ch("t", g, &ChParams::default()).is_none());
    let alt = Alt::build(g, 6, LandmarkStrategy::Farthest, false);
    let ch = Ch::build(g, ChParams::default());
    save_alt("t", g, &alt).unwrap();
    save_ch("t", g, &ch).unwrap();
    let alt2 = Arc::new(load_alt("t", g, 6).expect("alt loads"));
    let ch2 = Arc::new(load_ch("t", g, &ChParams::default()).expect("ch loads"));
    assert_eq!(alt2.landmarks, alt.landmarks);
    assert_eq!(ch2.rank, ch.rank);
    assert_eq!(ch2.build.shortcuts, ch.build.shortcuts);
    let n = spcore::graph::Graph::num_vertices(g) as u32;
    for i in 0..60u32 {
        let (s, t) = ((i * 37) % n, (i * 91 + 5) % n);
        let want = dijkstra(g, s, t).cost;
        assert_eq!(astar(g, s, t, alt2.heuristic(t, |_| 0)).cost, want);
        assert_eq!(ch_query(&ch2, s, t, true).cost, want);
    }
    // a changed cost, other parameters or a truncated file all miss instead of loading stale data
    let mut g2 = g.clone();
    g2.set_cost(0, g2.cost(0) + 1);
    assert!(load_alt("t", &g2, 6).is_none() && load_ch("t", &g2, &ChParams::default()).is_none());
    assert!(load_ch("t", g, &ChParams { hop_limit: 3, ..Default::default() }).is_none());
    assert!(load_alt("t", g, 7).is_none());
    let p = spcore::roadnet::cache_dir().join("pre").join("t-ch.bin");
    let bytes = std::fs::read(&p).unwrap();
    std::fs::write(&p, &bytes[..bytes.len() / 2]).unwrap();
    assert!(load_ch("t", g, &ChParams::default()).is_none());
}

#[test]
fn cch_structure_roundtrip_survives_cost_changes() {
    use spcore::cch::Cch;
    use spcore::graph::Graph;
    std::env::set_var("SHORTER_PATH_CACHE", std::env::temp_dir().join(format!("sp-persist-cch-{}", std::process::id())));
    let rg = synthetic_roadgraph(&RoadParams { w: 16, h: 14, seed: 9, ..Default::default() });
    let mut g = rg.graph.clone();
    assert!(load_cch("c", &g).is_none());
    save_cch("c", &g, &Cch::build_structure(&g)).unwrap();
    // a metric change must not invalidate the cached structure
    g.set_cost(0, g.cost(0) + 50);
    let (mut cch, _) = load_cch("c", &g).expect("structure loads after a cost change");
    cch.customize(&g);
    let n = g.num_vertices() as u32;
    for i in 0..80u32 {
        let (s, t) = ((i * 41) % n, (i * 73 + 3) % n);
        assert_eq!(cch.query(s, t).cost, dijkstra(&g, s, t).cost, "{s}->{t}");
    }
    // a different topology misses
    let other = synthetic_roadgraph(&RoadParams { w: 16, h: 14, seed: 10, ..Default::default() });
    assert!(load_cch("c", &other.graph).is_none());
}
