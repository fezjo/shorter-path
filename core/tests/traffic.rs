//! Demo 3 (city with simulated traffic): traffic model, Customizable CH, ALT staleness, CH rebuilds,
//! D* Lite and Ramalingam-Reps repairs. All on the synthetic directed road generator, so no download.
use spcore::alt::{Alt, LandmarkStrategy};
use spcore::astar::*;
use spcore::cch::Cch;
use spcore::ch::*;
use spcore::dstar::DStarLite;
use spcore::gen::random_map;
use spcore::graph::*;
use spcore::rng::Rng;
use spcore::road::*;
use spcore::roadnet::RoadGraph;
use spcore::rr::DynSssp;
use spcore::traffic::*;
use std::sync::Arc;

fn city(seed: u64) -> RoadGraph {
    synthetic_roadgraph(&RoadParams { w: 22, h: 20, seed, ..Default::default() })
}

fn dist(g: &CsrGraph, s: u32, t: u32) -> Option<Cost> {
    dijkstra(g, s, t).cost
}

#[test]
fn traffic_costs_are_bounded_deterministic_and_reversible() {
    let rg = city(1);
    let m = TrafficModel::new(&rg, 7);
    let mut g = rg.graph.clone();
    let ch0 = m.apply(&mut g, 0.0);
    assert!(ch0.is_empty(), "no congestion = base costs");
    let up = m.apply(&mut g, 1.0);
    assert!(!up.is_empty());
    let mut worst = 1.0f64;
    for e in 0..g.num_edges() {
        let (b, c) = (g.base_cost(e), g.cost(e));
        assert!(c >= b, "traffic never speeds a road up");
        worst = worst.max(c as f64 / b as f64);
        assert!(c as f64 <= b as f64 * 3.0 + 1.0, "factor at most 3");
    }
    assert!(worst > 1.5, "some arterial is clearly slower, got {worst}");
    for ch in &up {
        assert!(ch.new > ch.old);
    }
    // deterministic
    let mut g2 = rg.graph.clone();
    TrafficModel::new(&rg, 7).apply(&mut g2, 1.0);
    assert_eq!(g.costs(), g2.costs());
    // back to free flow restores the base exactly
    let down = m.apply(&mut g, 0.0);
    assert_eq!(down.len(), up.len());
    assert_eq!(g.costs(), rg.graph.clone().costs());
}

#[test]
fn incidents_close_both_directions_and_clear() {
    let rg = city(2);
    let mut m = TrafficModel::new(&rg, 1);
    let mut g = rg.graph.clone();
    let mut rng = Rng::new(3);
    let ids = m.random_incidents(&mut rng, 6, 1.0);
    assert_eq!(ids.len(), 6);
    let changes = m.apply(&mut g, 0.0);
    assert!(changes.iter().all(|c| c.new == INF));
    // every closed edge has its reverse (if it exists) closed too
    for c in &changes {
        if let Some(back) = changes.iter().find(|d| d.u == c.v && d.v == c.u) {
            assert_eq!(back.new, INF);
        }
    }
    m.clear_incidents();
    let back = m.apply(&mut g, 0.0);
    assert_eq!(back.len(), changes.len());
    assert_eq!(g.costs(), rg.graph.costs());
}

fn check_cch(g: &CsrGraph, cch: &Cch, rng: &mut Rng, pairs: usize, what: &str) -> usize {
    let n = g.num_vertices();
    let mut unreachable = 0;
    for _ in 0..pairs {
        let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
        let want = dist(g, s, t);
        let r = cch.query(s, t);
        assert_eq!(r.cost, want, "{what} {s}->{t}");
        let plain = cch.query_opt(s, t, false);
        assert_eq!(plain.cost, want, "{what} {s}->{t} without stalling");
        assert!(r.stats.relaxed <= plain.stats.relaxed, "{what}: stalling relaxed more edges");
        match r.cost {
            Some(c) => validate_path(g, &r.path, s, t, c).unwrap_or_else(|e| panic!("{what} {s}->{t}: {e}")),
            None => {
                unreachable += 1;
                assert!(r.path.is_empty());
            }
        }
    }
    unreachable
}

#[test]
fn cch_matches_dijkstra_on_directed_roads_and_after_traffic_updates() {
    let mut rng = Rng::new(11);
    for seed in 0..6u64 {
        let rg = city(seed);
        let mut g = rg.graph.clone();
        let mut cch = Cch::build_structure(&g);
        cch.customize(&g);
        check_cch(&g, &cch, &mut rng, 40, "free flow");
        let mut model = TrafficModel::new(&rg, seed);
        // a sequence of metric changes: congestion up, incidents, congestion down, incidents cleared
        for (round, c) in [0.6, 1.0, 0.3, 0.0, 0.8].into_iter().enumerate() {
            if round == 1 {
                model.random_incidents(&mut rng, 8, 0.7);
            }
            if round == 3 {
                model.clear_incidents();
            }
            model.apply(&mut g, c);
            cch.customize(&g);
            check_cch(&g, &cch, &mut rng, 40, &format!("seed {seed} round {round}"));
        }
    }
}

#[test]
fn cch_matches_dijkstra_on_grids() {
    let mut rng = Rng::new(12);
    let mut unreachable = 0;
    for seed in 0..8u64 {
        let mut g = random_map(18 + seed as usize % 4, 15, seed, [0, 20, 35, 42][seed as usize % 4]);
        g.corner_cutting = seed % 2 == 0;
        let mut cch = Cch::build_structure(&g);
        cch.customize(&g);
        for _ in 0..30 {
            let n = g.num_vertices();
            let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
            let want = dijkstra(&g, s, t).cost;
            let r = cch.query(s, t);
            assert_eq!(r.cost, want);
            if let Some(c) = r.cost {
                validate_path(&g, &r.path, s, t, c).unwrap();
            } else {
                unreachable += 1;
            }
        }
    }
    assert!(unreachable > 0);
}

#[test]
fn cch_structure_is_metric_independent() {
    // the order and the edge set depend only on the topology; closing roads must not need a rebuild
    let rg = city(3);
    let mut g = rg.graph.clone();
    let mut cch = Cch::build_structure(&g);
    cch.customize(&g);
    let (edges, order) = (cch.stats.edges, cch.order.clone());
    let mut m = TrafficModel::new(&rg, 5);
    m.random_incidents(&mut Rng::new(1), 20, 1.0);
    m.apply(&mut g, 1.0);
    cch.customize(&g);
    assert_eq!(cch.stats.edges, edges);
    assert_eq!(cch.order, order);
    assert_eq!(cch.stats.customizations, 2);
    assert!(cch.stats.shortcuts > 0);
}

#[test]
fn alt_stays_correct_for_increases_and_flags_decreases() {
    let rg = city(4);
    let mut g = rg.graph.clone();
    let alt = Arc::new(Alt::build(&g, 8, LandmarkStrategy::Farthest, false));
    let snap = snapshot(&g);
    let mut model = TrafficModel::new(&rg, 9);
    let mut rng = Rng::new(21);
    model.random_incidents(&mut rng, 10, 0.5);
    model.apply(&mut g, 0.9);
    assert!(!costs_decreased(&snap, &g), "only increases so far");
    let n = g.num_vertices();
    for _ in 0..120 {
        let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
        let r = astar(&g, s, t, alt.heuristic(t, |_| 0));
        assert_eq!(r.cost, dist(&g, s, t), "ALT built on free flow is still exact when roads only slow down");
    }
    // landmarks built in heavy traffic, then traffic eases: stale
    let alt_heavy = Arc::new(Alt::build(&g, 8, LandmarkStrategy::Farthest, false));
    let snap_heavy = snapshot(&g);
    let model2 = TrafficModel::new(&rg, 9);
    model2.apply(&mut g, 0.0);
    assert!(costs_decreased(&snap_heavy, &g), "costs dropped below the preprocessed ones");
    // The stale potential is allowed to be wrong; count how often (the UI shows the badge instead)
    let mut wrong = 0;
    for _ in 0..400 {
        let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
        let r = astar(&g, s, t, alt_heavy.heuristic(t, |_| 0));
        if r.cost != dist(&g, s, t) {
            wrong += 1;
        }
    }
    assert!(wrong > 0, "stale landmarks demonstrably give wrong answers on this map");
    // recomputing fixes it
    let fresh = Arc::new(Alt::build(&g, 8, LandmarkStrategy::Farthest, false));
    for _ in 0..120 {
        let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
        assert_eq!(astar(&g, s, t, fresh.heuristic(t, |_| 0)).cost, dist(&g, s, t));
    }
}

#[test]
fn old_ch_is_stale_after_traffic_and_rebuild_fixes_it() {
    let rg = city(5);
    let mut g = rg.graph.clone();
    let old = Arc::new(Ch::build(&g, ChParams::default()));
    let mut model = TrafficModel::new(&rg, 2);
    let mut rng = Rng::new(8);
    model.random_incidents(&mut rng, 12, 0.5);
    model.apply(&mut g, 1.0);
    let n = g.num_vertices();
    let mut differ = 0;
    for _ in 0..300 {
        let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
        if ch_query(&old, s, t, true).cost != dist(&g, s, t) {
            differ += 1;
        }
    }
    assert!(differ > 0, "a hierarchy built for free flow answers for the old weights");
    let new = Arc::new(Ch::build(&g, ChParams::default()));
    for _ in 0..200 {
        let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
        assert_eq!(ch_query(&new, s, t, true).cost, dist(&g, s, t));
    }
}

/// Distance from the robot to the goal on the current graph.
fn truth(g: &CsrGraph, s: u32, t: u32) -> Cost {
    dist(g, s, t).unwrap_or(INF)
}

fn drive_dstar(rg: &RoadGraph, seed: u64, use_alt: bool) {
    let n = rg.graph.num_vertices();
    let mut rng = Rng::new(seed);
    let (start, goal) = (rng.below(n) as u32, rng.below(n) as u32);
    let alt = Arc::new(Alt::build(&rg.graph, 6, LandmarkStrategy::Farthest, false));
    let geo = rg.geo_pair_owned();
    let h = move |a: u32, b: u32| if use_alt { alt.lower_bound(a, b).max(geo(a, b)) } else { geo(a, b) };
    let mut d = DStarLite::new(rg.graph.clone(), start, goal, h);
    d.compute_shortest_path();
    assert_eq!(d.start_distance(), truth(d.graph(), start, goal));
    let mut model = TrafficModel::new(rg, seed);
    let mut walked = 0;
    for round in 0..14 {
        // the driver advances a few vertices, then the world changes
        for _ in 0..3 {
            if let Some(next) = d.next_step() {
                walked += d.graph().edge_cost(d.start, next).unwrap();
                d.move_to(next);
            }
        }
        match round % 4 {
            0 => model.random_incidents(&mut rng, 4, 0.8).len(),
            1 => 0,
            2 => {
                model.clear_incidents();
                0
            }
            _ => model.random_incidents(&mut rng, 3, 1.0).len(),
        };
        let c = [0.2, 0.7, 1.0, 0.4][round % 4];
        let changes = model.apply(d.graph_mut(), c);
        d.update_edges(&changes);
        d.compute_shortest_path();
        assert_eq!(d.start_distance(), truth(d.graph(), d.start, goal), "round {round} use_alt={use_alt}");
    }
    let _ = walked;
}

#[test]
fn dstar_lite_repairs_after_traffic_and_incidents() {
    for seed in 0..5u64 {
        let rg = city(seed + 10);
        drive_dstar(&rg, seed, false);
        drive_dstar(&rg, seed, true);
    }
}

#[test]
fn dstar_lite_expands_less_than_astar_on_a_local_incident() {
    let rg = city(20);
    let n = rg.graph.num_vertices();
    let mut rng = Rng::new(5);
    let mut win = 0;
    let mut total = 0;
    for _ in 0..12 {
        let (s, t) = (rng.below(n) as u32, rng.below(n) as u32);
        let mut d = DStarLite::new(rg.graph.clone(), s, t, rg.geo_pair_owned());
        d.compute_shortest_path();
        let plan = d.plan(10_000);
        if plan.len() < 12 || *plan.last().unwrap() != t {
            continue;
        }
        // close a road segment near the end of the plan, then count both repairs
        let mut model = TrafficModel::new(&rg, 1);
        let (a, b) = (plan[plan.len() * 3 / 4], plan[plan.len() * 3 / 4 + 1]);
        let e = rg.graph.out_range(a).find(|&e| rg.graph.edge_head(e) == b).unwrap();
        model.close_edge(e);
        let changes = model.apply(d.graph_mut(), 0.0);
        d.update_edges(&changes);
        d.compute_shortest_path();
        let astar_run = astar(d.graph(), s, t, rg.geo_heuristic(t));
        assert_eq!(Some(d.start_distance()), astar_run.cost.or(Some(INF)));
        total += 1;
        if d.batch_expanded < astar_run.stats.expanded {
            win += 1;
        }
    }
    assert!(total >= 4, "enough usable queries");
    assert!(win * 2 >= total, "D* Lite repair beats A* from scratch on most local incidents ({win}/{total})");
}

#[test]
fn ramalingam_reps_matches_dijkstra_after_edit_batches() {
    for seed in 0..5u64 {
        let rg = city(seed + 30);
        let n = rg.graph.num_vertices();
        let mut rng = Rng::new(seed);
        let source = rng.below(n) as u32;
        let mut rr = DynSssp::new(rg.graph.clone(), source);
        assert_eq!(rr.g, sssp(rr.graph(), source, false));
        let mut model = TrafficModel::new(&rg, seed);
        for round in 0..12 {
            if round % 3 == 0 {
                model.random_incidents(&mut rng, 5, 0.6);
            }
            if round % 4 == 3 {
                model.clear_incidents();
            }
            let c = [0.0, 0.5, 1.0, 0.2][round % 4];
            let changes = model.apply(rr.graph_mut(), c);
            rr.update_edges(&changes);
            assert_eq!(rr.g, sssp(rr.graph(), source, false), "seed {seed} round {round}");
            assert!(rr.last_expanded <= 2 * n as u64, "every vertex changes at most twice");
        }
    }
}

#[test]
fn ramalingam_reps_repair_is_local_for_a_single_closure() {
    let rg = city(40);
    let n = rg.graph.num_vertices();
    let mut rr = DynSssp::new(rg.graph.clone(), 0);
    let mut model = TrafficModel::new(&rg, 1);
    // close one segment far from the source
    let e = rg.graph.num_edges() - 5;
    model.close_edge(e);
    let changes = model.apply(rr.graph_mut(), 0.0);
    rr.update_edges(&changes);
    assert_eq!(rr.g, sssp(rr.graph(), 0, false));
    assert!(rr.last_expanded < n as u64 / 2, "repair expanded {} of {n}", rr.last_expanded);
}
