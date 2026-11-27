use spcore::gen::*;
use spcore::graph::*;
use spcore::grid::*;
use spcore::mapfile;

fn components(g: &Grid) -> Vec<usize> {
    let n = g.num_vertices();
    let mut comp = vec![usize::MAX; n];
    let mut sizes = Vec::new();
    for s in 0..n {
        if comp[s] != usize::MAX || g.cells[s] == WALL {
            continue;
        }
        let id = sizes.len();
        let mut stack = vec![s as u32];
        comp[s] = id;
        let mut count = 0;
        while let Some(u) = stack.pop() {
            count += 1;
            for e in g.out_edges(u) {
                if comp[e.to as usize] == usize::MAX {
                    comp[e.to as usize] = id;
                    stack.push(e.to);
                }
            }
        }
        sizes.push(count);
    }
    sizes
}

#[test]
fn generators_are_seeded_and_well_formed() {
    for (kind, _) in MapKind::ALL {
        for (w, h) in [(96, 64), (40, 40), (130, 70)] {
            let a = generate(kind, w, h, 7, 20);
            let b = generate(kind, w, h, 7, 20);
            let c = generate(kind, w, h, 8, 20);
            assert_eq!(a, b, "{kind:?} not deterministic");
            assert_ne!(a, c, "{kind:?} ignores the seed");
            assert_eq!((a.w, a.h, a.cells.len()), (w, h, w * h));
            assert!(a.cells.iter().all(|&t| t == WALL || t >= ROAD));
        }
    }
}

#[test]
fn rooms_are_mostly_connected_and_have_walls() {
    for seed in 0..10 {
        let g = rooms(96, 64, seed);
        let walls = g.cells.iter().filter(|&&c| c == WALL).count();
        assert!(walls > 100, "rooms need walls");
        let passable = g.cells.len() - walls;
        let biggest = *components(&g).iter().max().unwrap();
        assert!(biggest * 100 >= passable * 95, "seed {seed}: largest component {biggest} of {passable}");
    }
}

#[test]
fn roads_over_grass_has_long_roads_and_noise_has_all_terrains() {
    let g = roads_over_grass(96, 64, 3);
    assert!(g.cells.iter().filter(|&&c| c == ROAD).count() > 150);
    assert!(g.cells.contains(&GRASS) && g.cells.contains(&FOREST));
    let n = noise_terrain(96, 64, 3);
    for t in [SWAMP, GRASS, FOREST, WALL] {
        assert!(n.cells.contains(&t), "noise map lacks terrain {t}");
    }
}

#[test]
fn map_file_round_trips() {
    for (kind, _) in MapKind::ALL {
        let mut g = generate(kind, 50, 30, 5, 20);
        g.corner_cutting = true;
        let (s, t) = (g.id(3, 4), g.id(40, 20));
        let text = mapfile::save(&g, s, t);
        let m = mapfile::load(&text).unwrap();
        assert_eq!((m.grid, m.start, m.goal), (g, s, t));
    }
}

#[test]
fn map_file_rejects_bad_input_and_accepts_custom_palette() {
    assert!(mapfile::load("hello").is_err());
    let ok = "shortest-path-map 1\nsize 3 2\nstart 0 0\ngoal 2 1\ncorner_cutting 0\npalette a:100 b:wall c:75\nabc\ncca\n";
    let m = mapfile::load(ok).unwrap();
    assert_eq!(m.grid.cells, vec![100, WALL, 75, 75, 75, 100]);
    assert_eq!(m.goal, 5);
    for bad in [
        "shortest-path-map 1\nsize 3 2\nstart 0 0\ngoal 2 1\npalette a:100 c:10\naca\naaa\n", // cost below T_MIN
        "shortest-path-map 1\nsize 3 2\nstart 0 0\ngoal 2 1\naaa\n",                       // missing row
        "shortest-path-map 1\nsize 3 2\nstart 0 0\ngoal 2 1\naaa\naaaa\n",                 // wrong width
        "shortest-path-map 1\nsize 3 2\nstart 0 0\ngoal 9 9\naaa\naaa\n",                  // goal outside
        "shortest-path-map 1\nsize 3 2\nstart 0 0\ngoal 1 1\n=x=\n===\n",                   // unknown char
    ] {
        assert!(mapfile::load(bad).is_err(), "{bad:?}");
    }
}
