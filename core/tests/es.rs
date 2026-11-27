use spcore::es::*;
use spcore::gen::random_map;
use spcore::grid::*;
use spcore::rng::Rng;
use spcore::search::Search;

fn uniformize(g: &mut Grid) {
    for c in g.cells.iter_mut() {
        if *c != WALL {
            *c = GRASS;
        }
    }
}

#[test]
fn levels_equal_a_fresh_bfs_after_every_batch_of_wall_clicks() {
    let mut rng = Rng::new(81);
    let (mut total_work, mut total_fresh, mut cascades) = (0u64, 0u64, 0usize);
    for seed in 0..12u64 {
        let mut g = random_map(40, 30, seed, [0, 10, 25][seed as usize % 3]);
        uniformize(&mut g);
        g.corner_cutting = false;
        let source = g.id(2, 2);
        g.set(2, 2, GRASS);
        let (mut tree, changes, _) = EsTree::build(&g, source);
        assert_eq!(changes.len(), tree.reachable());
        for round in 0..25 {
            for _ in 0..1 + rng.below(3) {
                let (x, y) = (rng.below(g.w), rng.below(g.h));
                if g.id(x, y) != source {
                    g.set(x, y, WALL);
                }
            }
            let before = tree.reachable() as u64;
            let (ch, work) = tree.update(&g).expect("only deletions");
            let (fresh, _, _) = EsTree::build(&g, source);
            assert_eq!(tree.level, fresh.level, "seed {seed} round {round}");
            // changed list is exactly the cells whose level differs from before
            assert!(ch.iter().all(|c| tree.level[c.cell as usize] == c.new && c.old != c.new));
            total_work += work.reexamined;
            total_fresh += before;
            if ch.len() > 3 {
                cascades += 1;
            }
        }
    }
    assert!(cascades > 5, "need some real cascades, got {cascades}");
    assert!(total_work < total_fresh, "ES re-examined {total_work} vs {total_fresh} for rebuilding every time");
}

#[test]
fn insertions_are_refused_and_the_replay_search_reports_work() {
    let mut g = random_map(30, 20, 3, 20);
    uniformize(&mut g);
    let source = g.id(1, 1);
    g.set(1, 1, GRASS);
    let (mut tree, changes, work) = EsTree::build(&g, source);
    let mut walls = g.clone();
    walls.set(10, 10, WALL);
    assert!(tree.update(&walls).is_some());
    let mut opened = walls.clone();
    opened.set(10, 10, GRASS);
    assert!(tree.update(&opened).is_none(), "a removed wall is an insertion");
    // a replayed build ends with the same counters it recorded
    let (tree2, changes2, work2) = EsTree::build(&g, source);
    let mut s = EsSearch::new(vec![UNREACHED; g.cells.len()], &tree2, changes2, work2.clone(), "build", g.id(25, 15));
    s.run();
    assert_eq!(s.stats().expanded, work2.reexamined);
    let _ = (changes, work);
}

#[test]
fn a_cut_off_region_goes_unreachable() {
    let mut g = Grid::new(12, 8, GRASS);
    let source = g.id(0, 4);
    let (mut tree, _, _) = EsTree::build(&g, source);
    for y in 0..8 {
        g.set(6, y, WALL);
    }
    let (ch, _) = tree.update(&g).unwrap();
    assert!(tree.level[g.id(9, 4) as usize] == UNREACHED);
    assert!(ch.iter().any(|c| c.cell == g.id(9, 4) && c.new == UNREACHED));
}
