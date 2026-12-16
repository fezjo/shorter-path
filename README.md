# Shorter paths

A desktop visualizer (Rust, egui) for a lecture on shortest paths beyond Dijkstra and A*, on a terrain
grid with a visible counter of work done. The algorithms live in `core` (no GUI dependencies, fully
tested headless); `viz` is the GUI; `bench` prints counters on seeded random maps.

![Grid mode](screenshot-grid.png)

![Road network mode](screenshot-road.png)

```bash
cargo run --release -p viz          # the visualizer (always use --release; debug is far too slow)
cargo run --release --bin bench     # counters table; args: w h wall% seeds queries kind
cargo test                          # all tests (core)
```

`bench` kinds: `random`, `rooms`, `noise`, `roads`. Example: `cargo run --release --bin bench 96 64 20 5 30 roads`.

## World

8-way grid. Costs are fixed-point integers: road 50, grass 100, forest 200, swamp 400 (hundredths per
unit length), wall impassable; edge cost = step length x (t(a)+t(b))/2, a diagonal step is 1.414.
Displayed costs are in grass-cell units (a straight run of grass costs its length). A diagonal needs both
side cells passable unless "allow corner cutting" is on. Palette and costs are in `core/src/grid.rs`.

## Implemented

| Algorithm | Notes |
| --- | --- |
| Dijkstra, A* | one engine; A* uses `t_min` x octile; ties prefer larger g; weight and tie-break are tunable |
| Bidirectional Dijkstra | stops on `top_f + top_b >= mu` |
| ALT | 1-32 landmarks, `farthest` or `planar`, max with octile; "landmarks stale" badge when a cost drops |
| D* Lite | the optimized Figure 4 version, in scenario mode (robot + live edits + A* rerun comparison); optional fog of war (sensor radius, unknown cells assumed grass) |
| LPA* | Figure 2, fixed start: a pane that repairs its search after each edit, with the A* rerun next to it |
| Contraction Hierarchies | built on a background thread; stall-on-demand; rank heat map; shortcuts; stale badge |
| PHAST, RPHAST, CH buckets | road-network mode only (isochrones, distance tables) |
| Customizable CH, Ramalingam-Reps | grid panes (below) and the city-traffic mode (`core/src/cch.rs`, `rr.rs`) |

Tier B/C on the grid exist, see "Tier B / C panes" at the end (see "Road networks" and "City traffic" below for the road demos).
See `NOTES.md` for status, decisions and deviations.

## Using the GUI

* Canvas: left-drag paints, right-drag erases to grass, scroll zooms, Ctrl+drag or middle-drag pans.
  Drag the green/red markers to move start/goal (or use the "Set start/goal" tools).
* Playback (top of the sidebar): Play/Pause (Space), Step (S), Run to end, Reset (R). Undo Ctrl+Z, redo Ctrl+Shift+Z.
* **Panes**: "+ add pane" adds the next algorithm in the order Dijkstra, bidirectional, A*, ALT, CH
  (worst first, so you can add them one by one). Each pane box has Stop (do not simulate), Hide, Reset and
  Remove; a removed pane comes back with its settings. Panes are tiled automatically; "overlay on one map"
  draws them all on one canvas in different colours with the cheapest search on top.
* "Work compared" (above the tabs) shows expanded cells and route length per pane. A route marked `(+x%)` is
  longer than the best one found: weighted A*, ALT with stale landmarks and CH on changed terrain can do that.
* Tabs: Algorithms (panes or the D* Lite scenario), Map & edit (tools, brush, generators, save/load), View (overlays).

## One-page demo script

1. **Baseline.** Generate "roads over grass" (Map & edit), pick two far-apart points, add a Dijkstra pane and
   Run to end. Point at the disc of closed cells and the `expanded` counter.
2. **Add panes one by one** (bidirectional, A*, ALT, CH) with "Play" at a high speed, or "overlay on one map" and
   Run to end: the cheapest search is drawn on top of the others. Read the "x fewer" bars.
3. **Weights.** On the A* pane raise "heuristic weight" to 200%: fewer expansions, but the route turns
   `(+x%)` longer than the others. Drop ALT to 2 landmarks, switch farthest/planar, show the landmark cells.
4. **Stale landmarks.** With ALT running, paint roads over swamp: the badge turns red ("a cost dropped"), and
   the result can be wrong. Paint walls instead (costs only rise) and ALT stays correct. Press Recompute.
5. **CH.** Look at the rank heat map and the shortcut lines (View tab), then the forward/backward search
   spaces. Paint anything: "CH stale", routes are for the old map until "Rebuild CH" (watch the progress bar).
6. **D* Lite.** Tick "D* Lite scenario", Play, and paint walls/swamp in front of the robot. Compare the per-edit
   and cumulative expansions of D* Lite with A* rerun from scratch. White cells were expanded since the last edit.

## Findings so far (measure them yourself; `bench`, 96x64, 30 queries/map, average `expanded`)

| map kind | Dijkstra | A* | bidirectional | ALT16 | CH | CH build / shortcuts |
| --- | --- | --- | --- | --- | --- | --- |
| random walls + mixed terrain | ~2100-2600 | ~1200-1800 | ~1200-1900 | ~100-150 | ~70-76 | 0.3 s / 12k |
| rooms with doors | ~2100-2500 | ~1400-1700 | ~1400-1700 | ~110-160 | ~45-50 | 0.2 s / 10k |
| smooth noise terrain | ~2600-3600 | ~1600-2200 | ~1700-2400 | ~125-150 | ~230-250 | 4.5 s / 45k |
| roads over grass | ~3000-3200 | ~1000-1100 | ~1800-2100 | ~120-210 | ~210-260 | 4 s / 44k |

CH does not win everywhere on grids: on smooth terrain and roads-over-grass it produces more shortcuts than the
grid has edges, takes seconds to build, and ALT16 expands fewer cells at query time. The numbers are shown as
measured, not tuned (default witness limits: 200 settled vertices, 8 hops).

## Road networks (mode switch at the top of the sidebar)

Real OpenStreetMap data (directed, travel times from `maxspeed` or class defaults; turn restrictions ignored).

```bash
# extracts from Geofabrik go to ~/.cache/shorter-path (or $SHORTER_PATH_CACHE); see cities.toml
cargo run --release -p osm-import -- Bratislava Berlin Slovakia
cargo run --release --bin bench_road Slovakia 100      # counters for all algorithms on random queries
```

In the viz, choose a city, click start and destination (or "Random far-apart pair"), press Run: all algorithms run on
the same query; the table shows expanded/relaxed cells, query time, route time and preprocessing. "Clean reset" forgets
ALT/CH preprocessing (a race including it), "Precompute" builds it so a run shows queries only. "Run average"
repeats N random queries in the background.

| Slovakia (156k vertices, 367k edges), average of 100 random queries | expanded | query time |
| --- | --- | --- |
| Dijkstra | 77,720 | 19.5 ms |
| bidirectional | 58,687 | 19.7 ms |
| A* (straight line / fastest speed) | 42,836 | 14.0 ms |
| ALT, 16 landmarks (1.0 s, 40 MB) | 5,872 | 4.4 ms |
| CH (3.2 s, 10 MB) | 118 | 89 us |

Tabs in Roads mode: **Routes** (Run animates the search spaces growing, with Pause/Step/Finish), **Isochrones (PHAST)**
(click a source: colour bands rescaled to the farthest reachable vertex, PHAST vs Dijkstra timing) and **Distance tables** (k x k travel times by four methods,
timed and cross-checked: Dijkstra from each source, CH point-to-point, CH buckets, RPHAST).

| Slovakia | Dijkstra | PHAST / RPHAST / buckets |
| --- | --- | --- |
| one source to all 156k vertices | 36.8 ms | PHAST 2.7-3.0 ms |
| 50 x 50 table | 1.9 s | RPHAST 3.3 ms, CH buckets 5.6 ms (2500 CH queries: 226 ms) |

Map data © OpenStreetMap contributors (ODbL).

Roads mode also has a **Scaling** tab: the same random queries on every imported graph, a log-scale chart of
average `expanded` per algorithm, query times and preprocessing (cached in `<cache>/scaling.tsv`).

## City traffic (third mode switch; demo 3)

A city with **simulated** traffic (labelled as such in the UI; no real data). Needs an imported city, as above.

```bash
cargo run --release --bin bench_traffic Bratislava 100 0.8   # the same table without the GUI
```

Demo script: pick a city, press "Random far-apart pair". The table shows Dijkstra, A*, ALT, CH and Customizable CH on
the same query.
1. Drag the **congestion** slider (or run the rush hour): ALT stays exact, only slower; CH turns red "STALE" and its route
   is marked "differs!" because it answers for the old weights.
2. **Rebuild** CH (seconds on a country) against CCH **Customize** (tens of ms): same answers, about 30x less update time.
   Press Recompute on ALT to see the landmark cost and the expansions drop.
3. **Random incidents** / **Close a road on the route** / click-to-close: roads turn magenta (closed) or violet (x5).
   Bring congestion back to 0 after building ALT in heavy traffic to see "STALE: a cost dropped" on ALT.
4. **Driver**: Start driver, Drive, then close roads ahead. The table lists D* Lite expansions per edit against A* rerun
   from the vehicle (teal and orange overlays), cumulative bars, and Ramalingam-Reps repairs for all targets. A closure that
   forces a big detour can make D* Lite no better than A*; local ones are far cheaper. Tick "ALT heuristic" for the
   ALT-based variant.

Measured (release, congestion 0.8, 100 queries), see `NOTES.md` for the full table: Slovakia CH rebuild 3.5 s vs CCH
customization 119 ms; expanded per query Dijkstra 72,841, ALT old landmarks 31,952, ALT recomputed 4,717, CH 115, CCH 475.

## Map file format

Plain text, see `core/src/mapfile.rs`:

```text
shortest-path-map 1
size 96 64
start 12 32
goal 83 32
corner_cutting 0
palette =:50 .:100 f:200 ~:400 #:wall
<one line of characters per row>
```

## Layout

* `core/src/graph.rs` graph abstraction (directed, in/out edges, CSR with base/current costs), `grid.rs` the grid,
  `astar.rs`, `bidir.rs`, `alt.rs`, `dstar.rs`, `ch.rs`, `gen.rs`, `mapfile.rs`, `road.rs` (synthetic directed road graph).
* `core/src/traffic.rs` traffic model, `cch.rs` Customizable CH, `rr.rs` Ramalingam-Reps, `viz/src/traffic.rs` the city-traffic mode.
* `core/src/roadnet.rs` road graph + binary format, `osm-import/` the importer, `cities.toml` the city list.
* `viz/src/main.rs` the application, `viz/src/scenario.rs` the D* Lite scenario, `viz/src/roads.rs` the road-network mode.
* Playback extras (grid mode): "Clean reset" forgets ALT/CH data so the next run includes preprocessing; "Precompute" builds it first.

### Tier B / C panes (terrain grid)

New pane algorithms (see `NOTES.md`, "Tier B / Tier C", for details and measured numbers):

| Pane | What to show |
| --- | --- |
| ARA* | "first eps" slider (schedule 3 > 2 > 1.5 > ...), one line per iteration with expansions, path cost and the published bound; INCONS in the second frontier colour |
| Adaptive A* | run, add walls (or move the start), run again: the heat map is the learned h; painting a cheaper terrain turns on the "heuristic stale" badge and the next search resets h |
| PHAST / RPHAST | distance field of the whole map from the start, or only a target set (clustered around the goal or random); needs the CH build |
| Hub labels | maps up to 96 x 64; "Inspect label" tool in Map & edit shows a cell's hubs with distances; the query is an animated merge |
| HPA* | cluster borders, transition nodes and inter-edges in the View tab; the route is longer than the exact one (quality ratio shown); edits recompute only the affected clusters |
| Customizable CH | nested-dissection order built once per map size; paint anything and only the customization re-runs (ms shown, "Time a CH rebuild" for the comparison); rank heat map in the View tab; maps up to 200 x 200 |
| Ramalingam-Reps | distance field of the start repaired after each edit; the pane reports expansions, `||delta||` and what a full Dijkstra would settle; heat map = the field; maps up to 200 x 200 |
| JPS, Even-Shiloach | only on uniform terrain: tick "uniform terrain" in Map & edit first; Even-Shiloach shows the level cascade after you paint a wall |

`cargo run --release --bin bench tierbc` prints the Tier B/C comparison table (about 45 s).
