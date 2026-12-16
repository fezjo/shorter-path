# User guide

Detailed reference for the visualizer: controls, demo scripts for each mode, measured numbers, the map file
format and the code layout. For a short overview see the [README](../README.md); for development status,
design decisions and deviations from the papers see [`NOTES.md`](../NOTES.md).

Always build with `--release`; a debug build is far too slow.

- [Algorithms](#algorithms)
- [Grid mode](#grid-mode)
- [Road networks](#road-networks)
- [City traffic](#city-traffic)
- [Command-line tools](#command-line-tools)
- [Map file format](#map-file-format)
- [Code layout](#code-layout)

## Algorithms

The idea behind each algorithm in one paragraph. The same text is shown as a tooltip when you hover an
algorithm's name in the app; it lives in `core/src/about.rs`, and a test checks that this section matches it.

### Dijkstra

Settles vertices in order of distance from the start, using a priority queue. Every vertex closer than the goal gets expanded, so the search grows as a disc (or a blob shaped by the costs) around the start. Needs no preprocessing and no heuristic; it is the baseline everything else is measured against.

### A*

Dijkstra ordered by g + h instead of g, where h is a lower bound on the remaining distance (here the straight-line or octile distance times the cheapest cost per unit). The search leans towards the goal and skips vertices that cannot be on a shorter route. With an admissible, consistent h the answer stays exact; multiplying h by a weight > 1 expands fewer vertices but the route can be longer by up to that factor.

### Bidirectional Dijkstra

Runs Dijkstra forward from the start and backward from the goal at the same time and keeps the best route seen where the two searches touch. It can stop once the two queue minima add up to at least that best route. Two discs of half the radius cover roughly half the area of one big disc, and the same idea is what makes the CH query work.

### ALT

A* with landmarks and the triangle inequality. Precompute exact distances from and to a few landmark vertices placed on the edge of the map; then for any vertex v, d(v, goal) >= |d(L, goal) - d(L, v)| for every landmark L, and the best of these is a much tighter heuristic than straight-line distance. Costs memory per landmark per vertex. Stays exact when edge costs rise, but a cost that drops can make the bound too high and the answer wrong until recomputed.

### Contraction Hierarchies

Preprocessing ranks the vertices by importance and removes them one by one, from least to most important, adding a shortcut edge whenever a removed vertex was the only shortest connection between two of its neighbours. A query is a bidirectional Dijkstra that only follows edges to more important vertices, so it climbs to the important part of the graph and meets in the middle after a few hundred vertices even on a country. Any change to edge costs invalidates the shortcuts.

### CH buckets

Many-to-many distances with a contraction hierarchy. Run the backward upward search from each target once and leave (target, distance) in a bucket at every vertex it reaches; then the forward upward search from each source scans those buckets. A k x k table costs 2k small searches instead of k^2 queries.

### PHAST

One-to-all distances with a contraction hierarchy. An upward search from the source finds distances to the important vertices, then a single linear sweep over all vertices from most to least important relaxes the downward edges. The sweep has no priority queue and reads memory in order, so it beats Dijkstra on the same task by an order of magnitude.

### RPHAST

PHAST restricted to a set of targets: first collect only the vertices whose downward edges can lead to a target, then sweep just that subset. Selecting the subset is paid once per target set, after which each source costs a tiny sweep; good for distance tables.

### Hub labels

Store at every vertex a list of hubs with their distances, chosen so that for any two vertices some shortest route passes through a hub both lists share. A query only merges two sorted lists, which takes microseconds. Labels are built by pruned Dijkstra searches from vertices in order of importance (here CH order), skipping anything the existing labels already explain; the price is memory.

### D* Lite

Search for a robot that moves and discovers changes on the way. It searches backward from the goal and keeps the result: g holds the old distance and rhs a one-step lookahead, and a vertex whose two values disagree is put back in the queue. After an edit only the vertices whose distance really changed are re-expanded, and the robot's moving start is handled by a key offset instead of a rebuild. Local changes are cheap; a change that reroutes everything costs about as much as a new A*.

### LPA*

Lifelong Planning A*, the incremental core of D* Lite with a fixed start. It keeps g and rhs (a one-step lookahead) for every vertex it touched; an edge change only marks its endpoint inconsistent, and the next search repairs exactly the vertices whose distance changed, ordered by an A*-style key, instead of starting over.

### Customizable CH

Contraction hierarchies split into a part that depends only on the graph's shape and a part that depends on the costs. The order comes from nested dissection (cut the graph with small separators, contract the separators last), and the shortcut structure is built once. When costs change, only the customization runs: a bottom-up pass that computes the shortcut weights, in milliseconds rather than the seconds a CH rebuild takes.

### Ramalingam-Reps

Keeps the distances from one source to all vertices up to date as edges change. An increase first finds the vertices that lost their only shortest route, then fixes them with a small Dijkstra seeded from their unaffected neighbours; a decrease runs Dijkstra from the improved edge. The work is proportional to the vertices whose distance actually changed.

### ARA*

Anytime Repairing A*: run weighted A* with a large weight to get some route quickly, then lower the weight step by step down to 1, reusing the previous search instead of restarting. Every intermediate route comes with a proven bound on how far it can be from optimal, so you can stop whenever time runs out.

### Adaptive A*

For repeated searches to the same goal. After a search, every expanded vertex v learns the better heuristic h(v) = g(goal) - g(v), which is still a lower bound. The next search, after walls were added or the start moved, uses the learned values and expands fewer vertices. If a cost drops the learned values may overestimate and must be thrown away.

### HPA*

Hierarchical path-finding: cut the grid into square clusters, place transition nodes on the cluster borders and precompute the distances between them inside each cluster. A query connects start and goal to their cluster's border, searches the small abstract graph and expands the result back to cells. Fast and edits only recompute the affected clusters, but the route is slightly longer than optimal.

### Jump Point Search

A* for grids where every passable cell costs the same. Many routes of equal length are just reorderings of the same moves, so JPS keeps going straight and only stops at jump points: cells next to an obstacle where a turn could be necessary. The queue holds only those, often a tiny fraction of what A* expands, with the same exact answer.

### Even-Shiloach tree

Maintains BFS levels (distances in steps) from one source while edges are deleted, for graphs with unit costs. A vertex that loses its last neighbour on the level above drops one level, which can make its children drop too; levels only ever grow, so the total work over all deletions is bounded. Painting a wall shows the cascade of level changes.

## Grid mode

### World

8-way grid. Costs are fixed-point integers: road 50, grass 100, forest 200, swamp 400 (hundredths per
unit length), wall impassable; edge cost = step length x (t(a)+t(b))/2, a diagonal step is 1.414.
Displayed costs are in grass-cell units (a straight run of grass costs its length). A diagonal needs both
side cells passable unless "allow corner cutting" is on. Palette and costs are in `core/src/grid.rs`.

### Controls

* Canvas: left-drag paints, right-drag erases to grass, scroll zooms, Ctrl+drag or middle-drag pans.
  Drag the green/red markers to move start/goal (or use the "Set start/goal" tools).
* Playback (top of the sidebar): Play/Pause (Space), Step (S), Run to end, Reset (R). Undo Ctrl+Z, redo Ctrl+Shift+Z.
  "Clean reset" forgets ALT/CH data so the next run includes preprocessing; "Precompute" builds it first.
* **Panes**: "+ add pane" adds the next algorithm in the order Dijkstra, bidirectional, A*, ALT, CH
  (worst first, so you can add them one by one). Each pane box has Stop (do not simulate), Hide, Reset and
  Remove; a removed pane comes back with its settings. Panes are tiled automatically; "overlay on one map"
  draws them all on one canvas in different colours with the cheapest search on top.
* "Work compared" (above the tabs) shows expanded cells and route length per pane. A route marked `(+x%)` is
  longer than the best one found: weighted A*, ALT with stale landmarks and CH on changed terrain can do that.
* Tabs: Algorithms (panes or the D* Lite scenario), Map & edit (tools, brush, generators, save/load), View (overlays).

### Core algorithms

| Algorithm | Notes |
| --- | --- |
| Dijkstra, A* | one engine; A* uses `t_min` x octile; ties prefer larger g; weight and tie-break are tunable |
| Bidirectional Dijkstra | stops on `top_f + top_b >= mu` |
| ALT | 1-32 landmarks, `farthest` or `planar`, max with octile; "landmarks stale" badge when a cost drops |
| D* Lite | the optimized Figure 4 version, in scenario mode (robot + live edits + A* rerun comparison); optional fog of war (sensor radius, unknown cells assumed grass) |
| LPA* | Figure 2, fixed start: a pane that repairs its search after each edit, with the A* rerun next to it |
| Contraction Hierarchies | built on a background thread; stall-on-demand; rank heat map; shortcuts; stale badge |

### More panes

Further algorithms, each with something specific to show:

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

### Demo script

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

### Measured (`bench`, 96x64, 30 queries/map, average `expanded`)

| map kind | Dijkstra | A* | bidirectional | ALT16 | CH | CH build / shortcuts |
| --- | --- | --- | --- | --- | --- | --- |
| random walls + mixed terrain | ~2100-2600 | ~1200-1800 | ~1200-1900 | ~100-150 | ~70-76 | 0.3 s / 12k |
| rooms with doors | ~2100-2500 | ~1400-1700 | ~1400-1700 | ~110-160 | ~45-50 | 0.2 s / 10k |
| smooth noise terrain | ~2600-3600 | ~1600-2200 | ~1700-2400 | ~125-150 | ~230-250 | 4.5 s / 45k |
| roads over grass | ~3000-3200 | ~1000-1100 | ~1800-2100 | ~120-210 | ~210-260 | 4 s / 44k |

CH does not win everywhere on grids: on smooth terrain and roads-over-grass it produces more shortcuts than the
grid has edges, takes seconds to build, and ALT16 expands fewer cells at query time. The numbers are shown as
measured, not tuned (default witness limits: 200 settled vertices, 8 hops).

## Road networks

Mode switch at the top of the sidebar. Real OpenStreetMap data (directed, travel times from `maxspeed` or
class defaults; turn restrictions ignored). Import a city or country first:

```bash
# extracts from Geofabrik go to ~/.cache/shorter-path (or $SHORTER_PATH_CACHE); see cities.toml
cargo run --release -p osm-import -- Bratislava Berlin Slovakia
```

Choose a city, click start and destination (or "Random far-apart pair"), press Run: all algorithms run on
the same query; the table shows expanded/relaxed cells, query time, route time and preprocessing. "Clean reset"
forgets ALT/CH preprocessing (a race including it), "Precompute" builds it so a run shows queries only. "Run
average" repeats N random queries in the background.

Tabs:

* **Routes**: Run animates the search spaces growing, with Pause/Step/Finish.
* **Isochrones (PHAST)**: click a source: colour bands rescaled to the farthest reachable vertex, PHAST vs
  Dijkstra timing.
* **Distance tables**: k x k travel times by four methods, timed and cross-checked: Dijkstra from each source,
  CH point-to-point, CH buckets, RPHAST.
* **Scaling**: the same random queries on every imported graph, a log-scale chart of average `expanded` per
  algorithm, query times and preprocessing (cached in `<cache>/scaling.tsv`).

| Slovakia (156k vertices, 367k edges), average of 100 random queries | expanded | query time |
| --- | --- | --- |
| Dijkstra | 77,720 | 19.5 ms |
| bidirectional | 58,687 | 19.7 ms |
| A* (straight line / fastest speed) | 42,836 | 14.0 ms |
| ALT, 16 landmarks (1.0 s, 40 MB) | 5,872 | 4.4 ms |
| CH (3.2 s, 10 MB) | 118 | 89 us |

| Slovakia | Dijkstra | PHAST / RPHAST / buckets |
| --- | --- | --- |
| one source to all 156k vertices | 36.8 ms | PHAST 2.7-3.0 ms |
| 50 x 50 table | 1.9 s | RPHAST 3.3 ms, CH buckets 5.6 ms (2500 CH queries: 226 ms) |

## City traffic

Third mode switch. A city with **simulated** traffic (labelled as such in the UI; no real data). Needs an
imported city, as above.

Demo script: pick a city, press "Random far-apart pair". The table shows Dijkstra, A*, ALT, CH and Customizable
CH on the same query.

1. Drag the **congestion** slider (or run the rush hour): ALT stays exact, only slower; CH turns red "STALE" and
   its route is marked "differs!" because it answers for the old weights.
2. **Rebuild** CH (seconds on a country) against CCH **Customize** (tens of ms): same answers, about 30x less
   update time. Press Recompute on ALT to see the landmark cost and the expansions drop.
3. **Random incidents** / **Close a road on the route** / click-to-close: roads turn magenta (closed) or violet
   (x5). Bring congestion back to 0 after building ALT in heavy traffic to see "STALE: a cost dropped" on ALT.
4. **Driver**: Start driver, Drive, then close roads ahead. The table lists D* Lite expansions per edit against
   A* rerun from the vehicle (teal and orange overlays), cumulative bars, and Ramalingam-Reps repairs for all
   targets. A closure that forces a big detour can make D* Lite no better than A*; local ones are far cheaper.
   Tick "ALT heuristic" for the ALT-based variant.

Measured (release, congestion 0.8, 100 queries; full table in `NOTES.md`): Slovakia CH rebuild 3.5 s vs CCH
customization 119 ms; expanded per query Dijkstra 72,841, ALT old landmarks 31,952, ALT recomputed 4,717,
CH 115, CCH 475.

## Command-line tools

```bash
cargo run --release --bin bench                    # grid counters; args: w h wall% seeds queries kind
cargo run --release --bin bench 96 64 20 5 30 roads
cargo run --release --bin bench extra              # comparison table for the "More panes" algorithms (about 45 s)
cargo run --release --bin bench_road Slovakia 100  # all algorithms on random queries on a road graph
cargo run --release --bin bench_traffic Bratislava 100 0.8   # the city-traffic table without the GUI
```

`bench` kinds: `random`, `rooms`, `noise`, `roads`.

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

## Code layout

* `core/src/graph.rs` graph abstraction (directed, in/out edges, CSR with base/current costs), `grid.rs` the
  grid, `road.rs` a synthetic directed road graph, `roadnet.rs` the real road graph and its binary format.
* One file per algorithm in `core/src/`: `astar.rs` (Dijkstra and A*), `bidir.rs`, `alt.rs`, `dstar.rs`,
  `lpa.rs`, `ch.rs`, `cch.rs`, `phast.rs`, `rr.rs`, `ara.rs`, `adaptive.rs`, `hublabel.rs`, `hpa.rs`, `jps.rs`,
  `es.rs`; tests in `core/tests/`.
* `core/src/traffic.rs` the traffic model, `gen.rs` map generators, `mapfile.rs` save/load.
* `osm-import/` the OpenStreetMap importer, `cities.toml` the list of cities it knows.
* `viz/src/main.rs` the application (grid mode), `scenario.rs` the D* Lite scenario, `roads.rs` the road-network
  mode, `traffic.rs` the city-traffic mode, `scaling.rs` the scaling tab.
* `refs/` the papers the implementations follow.

Map data © OpenStreetMap contributors (ODbL).
