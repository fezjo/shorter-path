# Handoff: standalone shortest-path visualizer in Rust

You are implementing a standalone desktop visualizer that a lecturer will use live, for roughly the second half of a one-hour lecture on shortest paths beyond Dijkstra and A*. The audience knows competitive programming, so they know Dijkstra and A* already. The lecture shows algorithms that CP does not cover, with a visible counter of work done. It runs on three kinds of input: a terrain grid (sections 1-10), a real country road network, and a city road network with simulated traffic (section 11). The same algorithms must run on all three, so read section 11 before designing the `core` data structures.

Read this whole file first. Decisions already made are listed under "Decisions"; do not reopen them, and do not ask the user questions unless something is truly blocked. Where the spec is silent, pick the simplest option and note it in `NOTES.md`.

The working directory is `/home/fezjo/programming/ksp_sustredenie_26z/shorter-path` (empty except for this file and `refs/`). Rust 1.95 is installed. You will need network access to fetch crates.

## 1. What to build

A Rust workspace with two crates:

- `core` (library, no GUI dependencies): a `Graph` abstraction (directed edges, in- and out-neighbours, optional coordinates), the grid model and the road-network model as two implementations of it, every algorithm written against the abstraction, instrumentation, test suite. It must be fully testable headless. Do not hard-code the grid into the algorithms: a road network has directed edges, millions of vertices and no 8-way structure.
- `viz` (binary): the GUI on top of `core`. Use `eframe`/`egui` (immediate mode, one dependency, easy to hand-draw a grid with the painter API). If you have a strong reason to prefer `macroquad`, say so in `NOTES.md`, but egui is the default.

Also add a small headless binary or example, `bench`, that runs all algorithms on seeded random maps and prints a table of counters. The lecturer will use it to pick good demo maps.

### The world

- A rectangular grid, default 96 x 64, adjustable up to about 512 x 512.
- 8-way movement. Each cell has a terrain type with a cost per unit distance, or is impassable.
- Palette (editable in one place in code): road 0.5, grass 1.0, forest 2.0, swamp 4.0, wall = impassable.
- Edge between neighbouring cells a and b, step length L (1 orthogonal, sqrt(2) diagonal): cost = L * (t(a) + t(b)) / 2. This makes the graph undirected with symmetric costs.
- Fixed-point integers, no floats in algorithms. Terrain costs are stored in hundredths (road 50, grass 100, forest 200, swamp 400). Orthogonal half-length 500, diagonal half-length 707 (so the diagonal step is 1414 units). Edge cost = (t(a) + t(b)) * L_half. This keeps ties exact and makes cross-algorithm comparisons trivial. Costs are `u64`; infinity is `u64::MAX / 4`.
- Corner cutting is a global toggle. Default: a diagonal step is allowed only if both orthogonal cells it passes are passable. The same rule must be used by every algorithm.
- Heuristic for A*-family algorithms: h(u) = t_min * octile(u, goal), in the same fixed-point units: `t_min * (1000 * (max(dx,dy) - min(dx,dy)) + 1414 * min(dx,dy))`, where `t_min` is the smallest terrain cost the editor can ever produce (the palette minimum, 50), not the smallest currently on the map. This is consistent. Add a debug assertion helper that checks the reduced costs of any potential are non-negative on a map.
- Tie-breaking in every A*-style queue: among equal f, prefer larger g.

### Algorithms, in implementation order

Every algorithm must report the same counters (see section 3) and expose a step-by-step interface so the GUI can animate it.

1. **Dijkstra** and **A\*** (with the heuristic above). Baselines.
2. **Bidirectional Dijkstra.** Stopping rule: stop when top_f + top_b >= mu, where mu is the best s-t length found so far. Stopping at the first meeting vertex is wrong and is a classic bug; add a test that would catch it.
3. **ALT** (A\* with landmarks and the triangle inequality). Preprocessing: pick k landmarks (default 16), run Dijkstra from each on the full grid, store distances. Potential: `h(u) = max over landmarks l of |d(l,u) - d(l,t)|`, combined by max with the octile heuristic. Landmark selection: implement `farthest` (repeatedly add the vertex farthest from those chosen so far) and `planar` (cut the map into k pie-slice sectors around the centre, pick the farthest vertex in each), selectable in the UI. The Goldberg-Harrelson paper has details: `refs/goldberg-harrelson-alt-2005.pdf`.
   - Known property to display in the UI: if terrain costs only *increase* after preprocessing, the old landmark distances stay valid lower bounds; if any cost *decreases* below its preprocessed value, the potential can become inadmissible. Show a warning badge ("landmarks stale") when that happens, and offer a "recompute landmarks" button.
4. **LPA\* and D\* Lite.** This is the main demo. Implement the *optimized D\* Lite of Figure 4* exactly; the figure is in `refs/dstar-lite-figure4-optimized.png` and transcribed in section 4. LPA\* (Figure 2, fixed start) is on the page image `refs/dstar-lite-figure2-lpa-star-page.png`; implement it too if it is cheap, since D\* Lite is the same machinery.
5. **Contraction Hierarchies** on the grid graph (see section 5). This one may disappoint on open grids; that is a finding the lecturer wants to be able to show, so instrument shortcut counts and search-space sizes honestly.
6. Everything in the tiers below, only after 1-5 are solid and tested.

### Algorithm catalogue

**Tier A, required:** Dijkstra, A\*, bidirectional Dijkstra, ALT, LPA\*/D\* Lite, Contraction Hierarchies (items 1-5 above).

**Tier B, stretch, in this order of value for the lecture.** Each shares the same counters and stepping interface as Tier A.

1. **ARA\*** (`refs/likhachev-ara-star-2003.pdf`). Anytime search: run A\* with an inflated heuristic `eps * h` (eps > 1), which expands fewer cells but returns a path at most `eps` times the optimal cost, then lower `eps` step by step down to 1, reusing earlier work. Mechanics from the paper: each iteration expands every state at most once (this keeps the bound valid because the inflated heuristic is inconsistent); a state whose g-value dropped after it was expanded goes into an `INCONS` list; the next iteration starts from `OPEN` plus `INCONS`. After each iteration publish the bound `eps' = min(eps, g(goal) / min over OPEN and INCONS of g + h)`. Visual: eps slider or schedule (3.0, 2.0, 1.5, 1.0), the path improving, expansions per iteration. The paper's Figure 2 uses an eight-connected grid, so it matches your world.
2. **Adaptive A\*** (`refs/koenig-likhachev-adaptive-astar-2005.pdf`). Repeated searches to the same goal: after each search ends with cost `g*`, set `h(s) = g* - g(s)` for every state `s` in the closed list (not the open list). Overlay the learned h-values. Only guaranteed correct when costs *increase*; if a cost decreases, h can become inconsistent. Show a "heuristic stale" badge when a decrease happens, and fall back to resetting h. Generalized Adaptive A\* fixes the decrease case; mention it in the UI text, do not implement it.
3. **PHAST and RPHAST** on top of your CH (`refs/delling-phast-techreport-2010.pdf`, `refs/delling-rphast-2011.pdf`). One-to-all distance field: run the upward CH search from the source, then sweep all vertices in descending rank order and for each vertex `v` set `d[v] = min(d[v], d[u] + w(u,v))` over incoming downward edges `(u,v)`. RPHAST adds a target-selection phase: starting from the target set `T`, repeatedly add the tail `w` of every incoming downward edge `(w,u)` of a vertex `u` already in the set; the query then sweeps only that restricted graph. Visual: the distance field as a heat map, and the restricted vertex set for a chosen set of targets. Verify against Dijkstra from the same source.
4. **Pruned Landmark Labeling / hub labels** (`refs/akiba-pruned-landmark-labeling-2013.pdf`). Small maps only (at most about 64 x 64). Process vertices in importance order (for example by degree, or reuse the CH order); from each, run Dijkstra, and when it reaches `u` at distance `d`, prune if the labels built so far already give a distance `<= d`, otherwise add `(root, d)` to `u`'s label and continue. Query: merge two sorted labels and take the minimum of `d(s,h) + d(h,t)`. Visual: click a cell to see its label (hub cells highlighted with their distances), average label size, query as a merge. Verify against Dijkstra.
5. **Customizable CH** (`refs/dibbelt-customizable-ch.pdf`). On a grid the metric-independent order is easy: nested dissection by recursive bisection of the rectangle (separator = the middle row or column of the current rectangle, its cells ranked last, recurse on both halves). Contract in that order without witness searches (a shortcut between every pair of uncontracted neighbours that are not already adjacent). Customization after a terrain change: process arcs bottom-up by rank, and for each arc `(x,y)` and each lower triangle `{x,y,z}` (z of lower rank than both) set `m(x,y) = min(m(x,y), m(x,z) + m(z,y))`. Query: the same up-only bidirectional search as CH. Visual: after painting terrain, show customization time against a full CH rebuild.
6. **Ramalingam-Reps dynamic SSSP** (`refs/ramalingam-reps-incremental-sssp-1996.pdf`). Maintain distances from a fixed source to *all* cells under a batch of edge changes. Same mechanism as LPA\*, without a goal or heuristic: a vertex whose stored value is too large is lowered; one whose value is too small is first set to infinity and then re-derived; every vertex changes at most twice. The cost measure is `||delta||`, the number of vertices whose distance changes plus their incident edges, which you can display. Visual: the distance field as a heat map, with the repaired region highlighted after each edit; compare with recomputing Dijkstra from scratch.
7. **HPA\*** (`refs/botea-hpa-star-2004.pdf`). Cut the grid into `b x b` clusters (`b = 10`); entrances on cluster borders become way-points; inter-edges join matching way-points of neighbouring clusters with their original cost, intra-edges join way-points inside one cluster with the best in-cluster path cost. Query: insert start and goal, plan on the abstract graph, refine down to cells. The paper says it handles variable-cost terrain and adapts to changes by recomputing only the affected clusters' edges. Paths are near-optimal, not optimal, so show the quality ratio against the exact answer. This is a good "what practitioners actually do on game grids" contrast to the exact methods.

**Tier C, optional contrast modes, implement only if you finish Tier B with time to spare.**

- **Jump Point Search** (`refs/harabor-grastien-jps-2011.pdf`): works only on uniform-cost grids. Offer it behind a "uniform terrain" mode that forces every passable cell to cost 1; it prunes neighbours that equal-cost paths reach anyway and jumps in straight and diagonal lines to the next cell with a forced neighbour. Use it to show *why* exact speed-ups that depend on symmetric equal-cost paths do not survive varied terrain.
- **Even-Shiloach tree** (`refs/even-shiloach-1981.pdf`): only for unweighted graphs, so also only in "uniform terrain" mode. Maintain BFS levels from a source under cell deletions; a vertex whose last neighbour on the level above is deleted drops a level, which can cascade. Visual: the level field and the cascade after clicking a wall. Low priority.

**Not to be implemented (explanations only in the lecture):** Arc Flags, Reach, Transit Node Routing, Compressed Path Databases (all need a partition or large tables and add little to a grid demo), time-dependent routing, Anytime D\*, Generalized Adaptive A\*, Moving Target D\* Lite and Fringe-Saving A\* (moving-target variants; your robot has a fixed goal), Thorup-Zwick distance oracles (`refs/thorup-zwick-distance-oracles-2005.pdf` is there for reference only; approximate), dynamic hub-label papers, and the 2025 Duan et al. algorithm (a theory result with no practical implementation). If you have spare time, Arc Flags on a rectangular partition is the easiest of these and would make a decent extra, but only after Tier B.

## 2. UI requirements

Layout: a central grid canvas and a side panel. Everything must be operable with the mouse; keyboard shortcuts are a bonus.

- **Terrain painting.** Brush with a terrain selector and a brush size; left-drag paints, right-drag erases to grass. Shift-click to flood fill a rectangle is a nice-to-have.
- **Start and goal.** Click-to-place with a modifier or mode button; draggable.
- **Overlays**, each toggleable:
  - terrain colours (road / grass / forest / swamp / wall) with a legend;
  - closed (settled) cells coloured by the order they were settled (a gradient), and the frontier (open list) in another colour;
  - the found path, with its cost printed;
  - for D\* Lite: each cell's state (consistent / overconsistent / underconsistent), and optionally g and rhs values as text when zoomed in far enough;
  - for ALT: the landmark cells;
  - for CH: a rank heat map, and the shortcuts drawn as lines (with a cap on how many are drawn); for a query, the forward and backward search spaces in two colours.
- **Playback.** Run to completion, pause, single-step, speed slider, reset. Animating one expansion per frame at adjustable speed is enough.
- **Compare mode.** Show two algorithms side by side on the same map (two canvases sharing the same terrain), each with its own counters. The lecturer will use this for A\* vs ALT, Dijkstra vs CH, and rerun-A\* vs D\* Lite.
- **D\* Lite scenario mode** (the most important screen):
  - A robot starts at the start cell and walks toward the goal along the current best path, one step per tick.
  - The user paints terrain while it walks (blocking cells, making cells slower or faster).
  - After each edit batch, the app updates D\* Lite incrementally and, in parallel, runs A\* from scratch from the robot's current cell for comparison. Show per-edit and cumulative expansion counts for both.
  - The robot may start with full knowledge of the map (the default) or with a "fog of war" option where cells become known only within a sensor radius. Implement full knowledge first.
- **Maps.** Save and load as a simple text format (one char per cell, plus a header with width, height, start, goal, and the palette). Provide a few generators with a seed: random walls, rooms with doors, smooth noise terrain, and "roads over grass" (a few long road corridors).
- Window must remain responsive on a 256 x 256 map; algorithms may run on the UI thread when stepping, but "run to completion" on large maps should be fast enough not to hang (a few hundred ms). If not, move it to a worker thread.

## 3. Instrumentation (required, shared by all algorithms)

Every algorithm reports:

- `expanded` (settled / popped-and-processed vertices),
- `relaxed` (edge relaxations),
- `pushed` (queue insertions),
- `max_queue`,
- `path_cost` (fixed-point and a display value in cost units),
- `wall_time_us` for run-to-completion,
- preprocessing counters where relevant (landmarks computed, shortcuts added, contraction time).

The primary comparison number in the lecture is `expanded`, not wall time. For D\* Lite, `expanded` counts vertex expansions in `ComputeShortestPath`.

Design the stepping interface as a trait along these lines, but adjust as needed:

```rust
pub trait Search {
    /// Do one unit of work (one expansion). Returns false when finished.
    fn step(&mut self, world: &World) -> bool;
    fn stats(&self) -> &Stats;
    fn overlay(&self) -> Overlay<'_>; // closed, frontier, path, extras for drawing
}
```

## 4. D* Lite, exactly as published (Koenig and Likhachev, AAAI 2002, Figure 4)

Notation: `g`, `rhs`, `U` is the priority queue, keys are compared lexicographically, `Pred`/`Succ` are the graph's predecessors and successors (here the 8 neighbours, with symmetric costs). The search runs *backward* from the goal: `g(s)` is the estimated distance from `s` to the goal, and `h(s_start, s)` estimates the distance from the robot to `s`.

```text
CalculateKey(s):
    return [ min(g(s), rhs(s)) + h(s_start, s) + k_m ;  min(g(s), rhs(s)) ]

Initialize():
    U = empty;  k_m = 0
    for all s: rhs(s) = g(s) = infinity
    rhs(s_goal) = 0
    U.Insert(s_goal, [ h(s_start, s_goal) ; 0 ])

UpdateVertex(u):
    if g(u) != rhs(u) and u in U:           U.Update(u, CalculateKey(u))
    else if g(u) != rhs(u) and u not in U:  U.Insert(u, CalculateKey(u))
    else if g(u) == rhs(u) and u in U:      U.Remove(u)

ComputeShortestPath():
    while U.TopKey() < CalculateKey(s_start) or rhs(s_start) > g(s_start):
        u = U.Top();  k_old = U.TopKey();  k_new = CalculateKey(u)
        if k_old < k_new:
            U.Update(u, k_new)                       # stale key: put back with fresh key
        else if g(u) > rhs(u):                       # overconsistent
            g(u) = rhs(u);  U.Remove(u)
            for s in Pred(u):
                if s != s_goal: rhs(s) = min(rhs(s), c(s, u) + g(u))
                UpdateVertex(s)
        else:                                        # underconsistent
            g_old = g(u);  g(u) = infinity
            for s in Pred(u) + [u]:
                if rhs(s) == c(s, u) + g_old and s != s_goal:
                    rhs(s) = min over s' in Succ(s) of c(s, s') + g(s')
                UpdateVertex(s)

Main():
    s_last = s_start;  Initialize();  ComputeShortestPath()
    while s_start != s_goal:
        # if rhs(s_start) == infinity there is no known path
        s_start = argmin over s' in Succ(s_start) of c(s_start, s') + g(s')
        move to s_start;  scan graph for changed edge costs
        if any edge costs changed:
            k_m = k_m + h(s_last, s_start);  s_last = s_start
            for each directed edge (u, v) with changed cost:
                c_old = c(u, v);  update c(u, v)
                if c_old > c(u, v):
                    if u != s_goal: rhs(u) = min(rhs(u), c(u, v) + g(v))
                else if rhs(u) == c_old + g(v):
                    if u != s_goal: rhs(u) = min over s' in Succ(u) of c(u, s') + g(s')
                UpdateVertex(u)
            ComputeShortestPath()
```

Requirements from the paper for the heuristic: non-negative, never above the true cost, and `h(a, c) <= h(a, b) + h(b, c)` for all vertices. The octile times `t_min` heuristic satisfies this. Every edge cost must stay strictly positive (impassable = infinity, not zero).

Grid-specific points:

- One painted cell changes up to 8 incoming and 8 outgoing directed edges at the cell, plus any diagonals whose corner-cutting status changes. Build the "changed edges" list by diffing the neighbourhood's edge costs before and after the edit; do not hand-enumerate.
- Keep `t_min` fixed to the palette minimum for the whole session.
- Verification: after any sequence of random edits, `g(s_start)` must equal a fresh Dijkstra distance from the goal. This is the core test.
- Expected scale, from the Adaptive A\* paper's experiment (201 x 201, 4-connected unit-cost random mazes, agent in unknown terrain): A\* expanded about 53,000 cells per run, D\* Lite about 11,400 (about 4.6 times fewer). Your 8-way terrain map will differ, but D\* Lite should be clearly below repeated A\* on small local edits; if it is not, suspect a bug.

## 5. Contraction Hierarchies, what to implement

The graph is the passable cells with the 8-way edges above (undirected and symmetric on the grid; on directed road networks, section 11, keep separate upward edge sets for the forward and the backward search). Source: `refs/geisberger-ch-wea-2008.pdf`.

- **Contraction.** Order vertices by a priority, contract the lowest first. To contract `v`: for each pair of remaining neighbours `u`, `w`, add shortcut `(u, w)` with cost `c(u,v) + c(v,w)` unless a *witness* path of at most that cost exists that avoids `v`. Store `v` as the shortcut's middle vertex.
- **Witness search.** Dijkstra from `u` in the remaining graph ignoring `v`, stopped at distance `d(u,v) + max over w of c(v,w)`, and limited by a hop count and a settled-node count. The paper starts with hop limit 1 and raises it when the average degree of the remaining graph exceeds a bound. If no witness is found within the limits, add the shortcut anyway: this only costs extra edges, never correctness.
- **Priority.** Linear combination of the edge difference (shortcuts that would be added minus edges removed) and the number of already contracted neighbours. The paper also uses the size of the vertex's Voronoi region and cost-of-contraction terms; these are optional. Use lazy updates: before contracting the top vertex, recompute its priority, and if it is no longer the minimum, put it back; recompute the neighbours' priorities after each contraction.
- **Query.** Edges are directed "upward" (towards higher rank). Run bidirectional Dijkstra, both searches using only upward edges (the graph is undirected, so one upward graph serves both). Each direction stops when its smallest queue key is at least the best candidate found; the answer is the minimum of `d_f(v) + d_b(v)` over vertices reached by both. Add **stall-on-demand**: before settling `v` at distance `d`, if some neighbour `w` of higher rank gives `d(w) + c(w,v) < d`, stall `v` (settle it but do not relax its edges); unstall if a shorter path to it is later found.
- **Path unpacking.** Recursively expand shortcuts through their stored middle vertices.
- **Visualization.** Rank heat map; shortcuts as lines (cap the number drawn); for a query, the two search spaces. Report: shortcuts added, edges before and after, contraction time, and per-query `expanded`.
- **Honest expectations.** The literature says CH on road networks gives query search spaces in the hundreds of vertices where Dijkstra settles millions. A paper on jump point search (Harabor and Grastien, ICAPS 2014) states that CH and Transit Node Routing have been found to do worse on grids, especially game grids. The lecturer wants to *see* what happens on terrain maps with roads and walls. Do not tune the implementation to make CH look good; do show the numbers. A "roads over grass" generator is a good test map.
- Changing terrain invalidates the hierarchy. For the demo, a "rebuild CH" button and a visible "stale" badge are enough. Customizable CH is the stretch goal that would fix this properly.

## 6. Testing (must pass before you call anything done)

All tests live in `core` and run with `cargo test`. Use seeded RNGs so failures reproduce.

- On many random maps (with walls, mixed terrain, both corner-cutting settings, unreachable goals included): Dijkstra, A\*, bidirectional Dijkstra, ALT and CH all return the same path cost; D\* Lite's initial result matches too. Return paths too and check that every step is a legal edge and the summed edge costs equal the reported cost.
- Bidirectional Dijkstra: include a case where the first meeting vertex is not on the shortest path.
- Heuristic checks: octile times `t_min` and the ALT potential are consistent (reduced costs non-negative) on random maps.
- D\* Lite: random sequences of edits (block, unblock, slower, faster), with moves interleaved; after each batch `g(s_start)` equals fresh Dijkstra. Also check the robot's walked path cost against optimal when the map stops changing.
- ALT: after cost *increases* the old landmarks still give admissible results; after a decrease the test should either detect staleness or recompute. Do not silently return wrong answers.
- CH: query distance equals Dijkstra for all sampled pairs; unpacked path is valid; stall-on-demand on and off give the same distance.
- Property: expansions of A\* are never more than Dijkstra's on the same query (ties aside); this catches a broken heuristic.

## 7. Milestones

1. `core`: the `Graph` abstraction (directed, with coordinates), the grid implementation, fixed-point costs, Dijkstra, A\*, tests, `bench` skeleton. Commit-sized checkpoint: tests green. Also add a small synthetic road-like directed graph generator now, so every later algorithm is tested on a directed graph from the start.
2. `viz` skeleton: draw the grid, paint terrain, place start and goal, animate Dijkstra and A\*.
3. Bidirectional Dijkstra and ALT with overlays and counters; compare mode.
4. D\* Lite scenario mode (the main screen), with the rerun-A\* comparison and the test suite above.
5. CH, with overlays and honest numbers.
6. Map generators, save/load, polish, `README.md` with a one-page "how to demo" for the lecturer.
7. Tier B from the catalogue in section 1, in the listed order, one algorithm per checkpoint with its own tests (each must match Dijkstra or the exact answer, except ARA\* and HPA\*, which must stay within their stated bounds: ARA\* within `eps` of optimal, HPA\* reports its quality ratio). Then Tier C if time remains.

After each milestone, run `cargo test` and `cargo clippy`, then summarize what works and what does not in `NOTES.md`. Do not claim a milestone is done without running the tests.

## 8. Decisions already made

- Fixed-point integer costs, undirected symmetric graph, edge cost `L * (t(a) + t(b)) / 2`.
- Heuristic is `t_min` times octile distance, with `t_min` fixed to the palette minimum.
- Default corner cutting: a diagonal needs both adjacent orthogonal cells passable; toggle available.
- D\* Lite is the optimized Figure 4 version, backward search from the goal, with the `k_m` key modifier.
- `expanded` is the headline metric.
- Rust workspace, `core` + `viz`, egui.

## 9. Open points where you should just pick

- Exact colours, fonts, and layout polish.
- Map file format details.
- Whether to run long algorithms on a worker thread.
- Names of types and modules.

## 10. References in `refs/`

- `koenig-likhachev-dstar-lite-2002.pdf` and the two page images: D\* Lite and LPA\* pseudocode (Figures 2 and 4). The PDF's text layer garbles the pseudocode; use the images.
- `goldberg-harrelson-alt-2005.pdf`: ALT, landmark selection (farthest, planar, optimized variants), bidirectional consistency.
- `geisberger-ch-wea-2008.pdf`: Contraction Hierarchies (node ordering terms, witness search, query, stall-on-demand, unpacking).
- `akiba-pruned-landmark-labeling-2013.pdf`: pruned landmark labeling (stretch goal).
- `dibbelt-customizable-ch.pdf`: customizable CH (stretch goal; the customization pass is `m(x,y) <- min(m(x,y), m(x,z) + m(z,y))` over lower triangles, bottom-up by rank).
- `koenig-likhachev-adaptive-astar-2005.pdf`: Adaptive A\* (stretch goal) and the benchmark mentioned in section 4.

The papers for Tier B and Tier C are named in the catalogue in section 1 (`likhachev-ara-star-2003.pdf`, `delling-phast-techreport-2010.pdf`, `delling-rphast-2011.pdf`, `ramalingam-reps-incremental-sssp-1996.pdf`, `botea-hpa-star-2004.pdf`, `harabor-grastien-jps-2011.pdf`, `even-shiloach-1981.pdf`, `thorup-zwick-distance-oracles-2005.pdf`). The Even-Shiloach scan has a garbled text layer; its algorithm is short and described in the catalogue.

The lecturer's longer field guide (with context on every algorithm and what to say about it) is a private document and is not available to you; this file plus the papers are everything you need. If a paper contradicts this file, the paper wins; note the discrepancy in `NOTES.md`.

## 11. Road-network demos (country and city)

### Why three demos

Each algorithm family shows off on a different graph, and the contrast is part of the lecture:

| Demo | Graph | What it shows |
| --- | --- | --- |
| 1. Terrain grid (sections 1-10) | 8-way grid, varied terrain | Goal-directed and incremental search: A\*, ALT, ARA\*, D\* Lite, HPA\*. A geometric heuristic is strong here, and edits are local. |
| 2. Country road network (static) | Real OpenStreetMap data, directed, about a million vertices | Why preprocessing pays: ALT, Contraction Hierarchies, hub labels, PHAST isochrones, many-to-many tables. |
| 3. City with traffic | A city extract plus *simulated* traffic | Changing weights: ALT stays valid when costs only rise, CH needs a rebuild, Customizable CH re-customizes, D\* Lite and Ramalingam-Reps repair. |

Findings the demos should make visible (all from the literature, measure them yourself and report what you actually see):

- On road networks, A\* with a straight-line-distance bound barely beats Dijkstra, because the fastest roads are much faster than the bound assumes. The Bast et al. survey says so; ALT with landmarks is much better, and CH is better by orders of magnitude. On the grid, the octile heuristic is strong. The same A\* code, two graphs, opposite verdicts.
- Reference scale from the survey, Western Europe (18 million vertices), single core: Dijkstra settles about 9.3 million vertices (about 2.2 s), bidirectional Dijkstra about 4.9 million, CH about 280 vertices (about 110 microseconds, 5 minutes of preprocessing), hub labels about 0.56 microseconds (18.8 GiB). A country has far fewer vertices, so absolute numbers will be smaller; the ratios are what to look for.
- No real-time traffic data at city scale is freely available, so traffic is **simulated and labelled as simulated** in the UI.

### The graph abstraction

Design for these requirements from the start:

- Directed edges with both out-edges and in-edges (backward searches need in-edges). Compressed sparse row layout for road networks.
- Vertex coordinates (for drawing and for the geographic heuristic).
- Edge costs are integers (travel time in tenths of a second, at least 1), so the exactness arguments of section 1 still hold. Keep a separate base cost and current cost per edge, so traffic can scale and restore weights.
- Algorithms that I wrote for the grid must be re-checked for directed graphs:
  - ALT needs distances from and to each landmark; the lower bound is `max over landmarks of max(d(u,l) - d(t,l), d(l,t) - d(l,u))`. The absolute-value shortcut is only valid on symmetric graphs.
  - Bidirectional searches run the backward search on the reversed graph.
  - CH needs separate upward forward and upward backward edge sets; the contraction considers predecessor-successor pairs.
  - PHAST and RPHAST follow the same pattern with downward in-edges.
- Geographic heuristic for A\*: great-circle (or projected Euclidean) distance divided by the fastest speed on the map, in the same integer time units. It is admissible and consistent but weak; it exists to show that it is weak.

### Data pipeline (`osm-import`, a separate binary in `core` or its own crate)

- Input: an OpenStreetMap extract in `.osm.pbf` format, for example from Geofabrik. Use the `osmpbf` crate or similar. Downloading data needs network access and a few hundred megabytes; check the extract size first, and ask the user before downloading anything large. Cache downloads outside the repo and add them to `.gitignore`. OpenStreetMap data is under the ODbL licence: show an attribution line in the UI.
- Keep `highway=*` ways that cars can use (motorway, trunk, primary, secondary, tertiary, unclassified, residential, living_street, service optionally, and the `_link` types). Skip footways, cycleways, tracks.
- Speeds: parse `maxspeed` when present, otherwise a default per road class (a small table in code). Travel time = length / speed, rounded to tenths of a second, minimum 1.
- Direction: handle `oneway=yes|-1|no`, motorways and roundabouts as implicitly one-way. Ignore turn restrictions and turn costs (document this limitation in the UI "About" text).
- Simplify: contract degree-2 chains into single edges but keep the polyline geometry for drawing. Keep only the largest strongly connected component, so every query has an answer.
- Output: a compact binary file (for example with `bincode`) containing the CSR graph, coordinates, per-edge road class, and edge geometry, so the GUI starts in under a second.
- Provide a tiny OSM fixture (a few thousand vertices, committed to the repo or generated) for tests.
- **A set of cities, not one.** The importer takes a source extract and an optional bounding box, so any city can be cut out of a country or regional extract. Keep the list in one config file (`cities.toml`: name, source extract, bounding box, default map centre), so the user can add or remove cities without touching code. The GUI has a city selector, and each city gets its own cached binary file. Default list, to be confirmed by checking what extracts are actually available:
  - **Bratislava** (required; the lecturer wants it; from a Slovakia extract),
  - **Vienna** (Austria extract) and **Budapest** (Hungary extract) and **Prague** (Czechia extract), as mid-sized neighbours,
  - one or two much larger cities for the scaling view below, for example **Berlin** (a Berlin or Berlin-Brandenburg extract), **Paris** (Ile-de-France) or **London** (Greater London). Prefer city or regional extracts over whole-country files; Geofabrik and BBBike offer both, but check which exist before assuming.
  - A **whole-country** network (for demo 2's headline numbers) is a separate entry, not a city: Slovakia by default.
- Expect very roughly 10^5 vertices for Bratislava up to a few million for the largest metropolitan extracts after simplification. These are estimates, not measurements; print the real vertex and edge counts in the UI and in `bench`.
- Do not download anything over a few hundred megabytes without asking the user, and do not download all cities at once: start with Bratislava and the Slovakia extract, get the whole pipeline working, then add the rest.

### Demo 2: country road network

Screens and controls:

- Pan and zoom map. Click to place start and destination, or choose from a list of large towns.
- **Route comparison.** Run Dijkstra, bidirectional Dijkstra, A\* with the geographic heuristic, ALT, CH (and hub labels if memory allows, see below) on the same query. For each: `expanded`, `relaxed`, query time, path cost, and the preprocessing time and memory of the structure. A single table, plus the routes drawn on the map. A "pick random far-apart pair" button for the average-case numbers over, say, 1000 random queries.
- **Search spaces.** Overlay the settled vertices of the chosen algorithm as a heat raster (see rendering below). The visual contrast between Dijkstra's huge disc and CH's two thin upward trees is the point of the demo.
- **Isochrones with PHAST.** From a clicked source, compute travel time to every vertex with PHAST and colour the map by travel time (bands of 15 minutes). Show the time taken, next to Dijkstra's. This is the most impressive visual on the country map.
- **Distance tables with CH buckets or RPHAST.** Select 20-50 points (or the top N towns); show the full distance matrix and the computation time against running that many point-to-point queries.
- **Hub labels (optional here).** Hub labels at country scale may be too memory-hungry for a laptop; implement them on the city extract first, and on the country only if memory allows. Show the label size distribution and "a query is a merge of two sorted lists".
- Preprocessing (CH, ALT landmarks, PHAST ordering) happens on first start and is cached to disk, with a progress bar.
- **Scaling view across cities.** For every imported city (and the country), run the same 1000 random queries with Dijkstra, bidirectional Dijkstra, A\* (geographic), ALT and CH, and show one table or chart: vertices, edges, average `expanded` per algorithm, average query time, preprocessing time, memory. This is where the lecture's main claim becomes visible: Dijkstra's work grows roughly with the size of the graph, while CH's search spaces grow very slowly. Include Bratislava through the largest city, and use a log scale on the chart. Run it as a background job with a progress bar; cache the results.
- Hub labels and Customizable CH are memory- and time-hungry on the largest extracts. Make their availability per city depend on a size limit, show "skipped: too large (n vertices)" instead of crashing, and report the actual memory used where they do run.

### Demo 3: city with simulated traffic

Traffic model (simple, deterministic given a seed, clearly labelled as synthetic):

- A "congestion" slider from 0 to 1. At 1, travel times on arterial classes (trunk, primary, secondary) are multiplied by up to 3, strongest near the city centre and decaying outward; residential roads get a smaller factor (up to 1.5).
- A "rush hour" preset animating the slider, and a "random incidents" button that closes a few edges (cost to infinity) or slows them down, and another that clears them again.
- Edge colours show congestion (green to red).

What to compare after each traffic update (this is the point of the demo; show all columns in a table):

| Method | What happens | What to show |
| --- | --- | --- |
| Dijkstra, A\* | Nothing to update | Query time and `expanded` |
| ALT | Landmark distances from before the update. Valid for cost *increases*; stale after any decrease below the preprocessed value | Query still correct, but slower when costs rose; a "landmarks stale" badge after decreases; a recompute button with its time |
| CH | Shortcuts bake in the old weights | Full rebuild time (seconds to minutes), and a "stale" badge until rebuilt |
| Customizable CH | Fixed metric-independent order; customization re-runs the lower-triangle pass | Customization time against full CH rebuild, then query time |
| D\* Lite / Ramalingam-Reps | A driver is en route; edge weights change | Repair expansions against re-running A\* or Dijkstra from the current position |

Also add a **driver scenario**: a vehicle follows the best route; the user clicks a road to close it (or the incident button fires); the route is recomputed by D\* Lite, with `expanded` shown beside A\* from scratch. On a road network, a geographic heuristic is weak, so also run D\* Lite with an ALT-based heuristic if time allows (the potential must satisfy the consistency requirements in section 4; keep the landmark distances fixed and valid for increases, and show the stale badge on decreases).

### Rendering road networks

- One million vertices cannot be drawn as individual painter calls every frame. Render the base map once to an image at several zoom levels (rasterize edge polylines, colour by road class), and draw that as a texture. Do not re-rasterize while panning; re-render on zoom change or traffic update.
- Dynamic overlays (settled vertices, search spaces, isochrones, congestion) go into a pixel buffer or a second texture of the viewport size that you update directly. Plot each vertex as one pixel with an alpha, never as a shape. Routes are drawn as polylines with the painter.
- Level of detail: hide residential roads at low zoom; show motorways and primary roads first.
- Use an equirectangular or Web Mercator projection with the city's mean latitude correction; no map tiles from the network.

### Tests for road networks

- Random queries: Dijkstra, bidirectional Dijkstra, ALT, CH (with and without stall-on-demand), hub labels (city), and PHAST agree on cost, on directed graphs, including unreachable pairs if you keep any.
- After traffic updates: Customizable CH queries equal Dijkstra on the *updated* weights; ALT stays correct for increases and either flags staleness or recomputes after decreases; D\* Lite's `g(s_start)` equals a fresh Dijkstra after random incident sequences.
- PHAST distances for a random source equal Dijkstra's for every vertex.
- Importer: the fixture round-trips; one-way edges are directed; the graph is strongly connected after filtering.
- Run these on the synthetic directed generator and on the OSM fixture, so the test suite does not need a large download.

### Milestones for this section

After milestone 5 (CH on the grid):

- 5a. Directed-graph versions of ALT and CH verified on the synthetic generator.
- 5b. `osm-import` with bounding-box clipping and `cities.toml`, the binary graph format, the tiny OSM fixture, the map viewer with the base-map raster, and the city selector. Get Bratislava end to end first.
- 5c. Demo 2: route comparison table, search-space overlays, then PHAST isochrones, then distance tables.
- 5d. Demo 3: traffic model, ALT behaviour, CH rebuild, Customizable CH customization, the comparison table, and the driver scenario.

The grid demo stays the primary one; if time runs short, finish demo 2 before demo 3, and demo 3's CH-versus-Customizable-CH comparison before its driver scenario.
