use spcore::road::{synthetic_roadgraph, RoadParams};
use spcore::scaling::*;

#[test]
fn measure_agrees_and_roundtrips() {
    let rg = synthetic_roadgraph(&RoadParams { w: 14, h: 12, seed: 2, ..Default::default() });
    let mut last = 0;
    let row = measure("synthetic", &rg, 30, 1, |d| last = d);
    assert_eq!(last, 30);
    assert_eq!(row.vertices, 14 * 12);
    // work ordering on a road-like graph: CH < ALT < Dijkstra
    assert!(row.expanded[4] < row.expanded[0]);
    assert!(row.expanded[3] < row.expanded[0]);
    std::env::set_var("SHORTER_PATH_CACHE", std::env::temp_dir().join("sp-scaling-test"));
    save(std::slice::from_ref(&row)).unwrap();
    assert_eq!(load(), vec![row]);
}
