mod fixture;
use fixture::*;
use osm_import::*;
use spcore::alt::{Alt, LandmarkStrategy};
use spcore::astar::*;
use spcore::bidir::bidirectional;
use spcore::ch::{ch_query, Ch, ChParams};
use spcore::graph::*;
use spcore::rng::Rng;
use spcore::roadnet::*;
use std::sync::Arc;

fn write_fixture(tag: &str) -> String {
    let path = std::env::temp_dir().join(format!("sp_fixture_{tag}_{}.osm.pbf", std::process::id()));
    std::fs::write(&path, city().to_pbf()).unwrap();
    path.to_str().unwrap().to_string()
}

fn import(tag: &str, bbox: Option<BBox>) -> RoadGraph {
    let p = write_fixture(tag);
    let g = import_pbf(&p, "fixture", bbox, &ImportOptions::default(), |_| {}).unwrap();
    std::fs::remove_file(p).ok();
    g
}

fn nearest(g: &RoadGraph, x: i64, y: i64) -> (u32, f64) {
    let (lon, lat) = node_lonlat(x, y);
    let (px, py) = g.project(lon, lat);
    let mut best = (0, f64::MAX);
    for v in 0..g.graph.num_vertices() as u32 {
        let (vx, vy) = g.graph.coord(v).unwrap();
        let d = ((vx - px).powi(2) + (vy - py).powi(2)).sqrt();
        if d < best.1 {
            best = (v, d);
        }
    }
    best
}

#[test]
fn fixture_imports_to_a_few_thousand_strongly_connected_vertices() {
    let g = import("a", None);
    let n = g.graph.num_vertices();
    assert!((1000..4000).contains(&n), "vertices: {n}");
    assert!(largest_scc(&g.graph).iter().all(|&k| k), "not strongly connected");
    // island and spur dropped: nothing near the island
    let (lon, lat) = (LON0 + 0.2, LAT0 + 0.2);
    let (x, y) = g.project(lon, lat);
    assert!((0..n as u32).all(|v| {
        let c = g.graph.coord(v).unwrap();
        ((c.0 - x).powi(2) + (c.1 - y).powi(2)).sqrt() > 1000.0
    }));
    // every edge has class, geometry and cost >= 1
    assert_eq!(g.edge_class.len(), g.graph.num_edges());
    assert!((0..g.graph.num_edges()).all(|e| g.graph.cost(e) >= 1));
}

#[test]
fn binary_file_round_trips() {
    let g = import("b", None);
    let mut buf = Vec::new();
    g.save(&mut buf).unwrap();
    let h = RoadGraph::load(&mut buf.as_slice()).unwrap();
    assert_eq!(h.name, g.name);
    assert_eq!((h.graph.num_vertices(), h.graph.num_edges()), (g.graph.num_vertices(), g.graph.num_edges()));
    for e in 0..g.graph.num_edges() {
        assert_eq!(h.graph.edge_head(e), g.graph.edge_head(e));
        assert_eq!(h.graph.base_cost(e), g.graph.base_cost(e));
        assert_eq!(h.edge_class[e], g.edge_class[e]);
        assert_eq!(h.edge_points(e), g.edge_points(e));
    }
    for v in 0..g.graph.num_vertices() as u32 {
        assert_eq!(h.graph.coord(v), g.graph.coord(v));
    }
    assert_eq!(h.vmax_mps, g.vmax_mps);
    assert!(RoadGraph::load(&mut &b"garbage!"[..]).is_err());
}

#[test]
fn one_way_streets_are_directed() {
    let g = import("c", None);
    // row 10 is one-way west -> east: (5,10) -> (6,10) exists, reverse does not
    let (a, da) = nearest(&g, 5, 10);
    let (b, db) = nearest(&g, 6, 10);
    assert!(da < 1.0 && db < 1.0, "junctions should be vertices: {da} {db}");
    assert!(g.graph.edge_cost(a, b).is_some());
    assert!(g.graph.edge_cost(b, a).is_none() || g.graph.out_edges(b).any(|e| e.to == a && e.cost > g.graph.edge_cost(a, b).unwrap() * 3));
    // row 20 is "-1": east -> west
    let (a, _) = nearest(&g, 5, 20);
    let (b, _) = nearest(&g, 6, 20);
    assert!(g.graph.edge_cost(b, a).is_some());
    // motorway column 30 is implicitly one-way south -> north
    let (a, _) = nearest(&g, 30, 7);
    let (b, _) = nearest(&g, 30, 8);
    assert!(g.graph.edge_cost(a, b).is_some());
    assert!(g.graph.edge_cost(b, a).is_none() || g.graph.edge_cost(b, a).unwrap() > g.graph.edge_cost(a, b).unwrap() * 3);
}

#[test]
fn travel_times_follow_speed_and_length() {
    let g = import("d", None);
    // two adjacent junctions on the 30 km/h residential row 7 (columns 5 -> 6, a two-way street)
    let (a, _) = nearest(&g, 5, 7);
    let (b, _) = nearest(&g, 6, 7);
    let (ax, ay) = g.graph.coord(a).unwrap();
    let (bx, by) = g.graph.coord(b).unwrap();
    let len = ((ax - bx).powi(2) + (ay - by).powi(2)).sqrt();
    let want = ((len / (30.0 / 3.6) * 10.0).ceil()) as u64;
    assert_eq!(g.graph.edge_cost(a, b), Some(want));
    // primary row 5 at 70 km/h is faster over the same distance
    let (c, _) = nearest(&g, 5, 5);
    let (d, _) = nearest(&g, 6, 5);
    assert!(g.graph.edge_cost(c, d).unwrap() < want);
    assert!((g.vmax_mps * 3.6 - 110.0).abs() < 1e-9, "vmax should be the motorway default");
}

#[test]
fn excluded_ways_do_not_appear() {
    let g = import("e", None);
    // footway nodes (and the private road end) are far from every vertex
    for (lon, lat) in [(LON0 + 0.0006, LAT0 - 0.0010), (LON0 + 0.0009, LAT0 - 0.0014)] {
        let (x, y) = g.project(lon, lat);
        let d = (0..g.graph.num_vertices() as u32)
            .map(|v| {
                let c = g.graph.coord(v).unwrap();
                ((c.0 - x).powi(2) + (c.1 - y).powi(2)).sqrt()
            })
            .fold(f64::MAX, f64::min);
        assert!(d > 20.0, "excluded way produced a vertex {d} m away");
    }
}

#[test]
fn degree_two_vertices_are_contracted() {
    let g = import("f", None);
    for v in 0..g.graph.num_vertices() as u32 {
        let mut nb: Vec<u32> = g.graph.out_edges(v).map(|e| e.to).chain(g.graph.in_edges(v).map(|e| e.to)).collect();
        nb.sort_unstable();
        nb.dedup();
        assert!(nb.len() != 2 || nb.contains(&v), "vertex {v} has exactly two neighbours");
    }
    // polylines of merged segments are kept for drawing (the roundabout alone has several points)
    assert!((0..g.graph.num_edges()).any(|e| !g.edge_points(e).is_empty()));
}

#[test]
fn bbox_clipping_keeps_only_inner_streets() {
    let full = import("g", None);
    let b = BBox { min_lon: LON0 - 0.001, min_lat: LAT0 - 0.001, max_lon: LON0 + 30.0 * DLON, max_lat: LAT0 + 25.0 * DLAT };
    let part = import("h", Some(b));
    assert!(part.graph.num_vertices() < full.graph.num_vertices() / 2 + 200);
    assert!(part.graph.num_vertices() > 100);
    for v in 0..part.graph.num_vertices() as u32 {
        let (x, y) = part.graph.coord(v).unwrap();
        let (lon, lat) = part.unproject(x, y);
        assert!(lon >= b.min_lon - 1e-6 && lon <= b.max_lon + 1e-6 && lat >= b.min_lat - 1e-6 && lat <= b.max_lat + 1e-6);
    }
    assert!(largest_scc(&part.graph).iter().all(|&k| k));
}

#[test]
fn all_algorithms_agree_on_the_imported_directed_graph() {
    let g = import("i", None);
    let n = g.graph.num_vertices();
    let alt = Arc::new(Alt::build(&g.graph, 8, LandmarkStrategy::Farthest, false));
    let ch = Arc::new(Ch::build(&g.graph, ChParams::default()));
    let mut rng = Rng::new(42);
    for _ in 0..40 {
        let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
        let d = dijkstra(&g.graph, s, t);
        let c = d.cost.expect("strongly connected");
        assert_eq!(astar(&g.graph, s, t, g.geo_heuristic(t)).cost, Some(c));
        assert_eq!(bidirectional(&g.graph, s, t).cost, Some(c));
        assert_eq!(astar(&g.graph, s, t, alt.heuristic(t, |_| 0)).cost, Some(c));
        for stall in [false, true] {
            let q = ch_query(&ch, s, t, stall);
            assert_eq!(q.cost, Some(c));
            validate_path(&g.graph, &q.path, s, t, c).unwrap();
        }
    }
    check_consistency(&g.graph, 17, g.geo_heuristic(17)).unwrap();
}

#[test]
fn tag_parsing() {
    let o = ImportOptions::default();
    let c = |tags: &[(&str, &str)]| classify(tags.iter().copied(), &o);
    assert_eq!(c(&[("highway", "motorway")]), Some((0, Dir::Forward, 110.0)));
    assert_eq!(c(&[("highway", "residential"), ("maxspeed", "30")]), Some((6, Dir::Both, 30.0)));
    assert_eq!(c(&[("highway", "residential"), ("maxspeed", "20 mph")]).map(|x| x.2.round()), Some(32.0));
    assert_eq!(c(&[("highway", "residential"), ("maxspeed", "SK:urban")]).map(|x| x.2), Some(30.0));
    assert_eq!(c(&[("highway", "primary"), ("junction", "roundabout")]).map(|x| x.1), Some(Dir::Forward));
    assert_eq!(c(&[("highway", "primary"), ("oneway", "-1")]).map(|x| x.1), Some(Dir::Backward));
    assert_eq!(c(&[("highway", "motorway"), ("oneway", "no")]).map(|x| x.1), Some(Dir::Both));
    assert!(c(&[("highway", "footway")]).is_none());
    assert!(c(&[("highway", "track")]).is_none());
    assert!(c(&[("highway", "service")]).is_none());
    assert!(c(&[("highway", "residential"), ("access", "private")]).is_none());
    assert!(c(&[("highway", "residential"), ("motor_vehicle", "no")]).is_none());
    assert!(c(&[("highway", "residential"), ("access", "private"), ("motor_vehicle", "yes")]).is_some());
    assert!(classify([("highway", "service")].into_iter(), &ImportOptions { include_service: true }).is_some());
    let link = c(&[("highway", "motorway_link")]).unwrap();
    assert_eq!(link.0, 0);
    assert!(link.2 < 110.0);
}
