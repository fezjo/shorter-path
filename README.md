# Shorter paths

An interactive desktop visualizer for shortest-path algorithms beyond Dijkstra and A*. It was built for a
lecture: every algorithm runs step by step next to the others, with a live counter of how much work each one
does, on a paintable terrain grid, on real OpenStreetMap road networks, and on a city with simulated traffic.

![Grid mode](screenshot-grid.png)

![Road network mode](screenshot-road.png)

## What you can see

- **Point-to-point speedups**: bidirectional Dijkstra, ALT (landmarks), Contraction Hierarchies, hub labels,
  HPA*, Jump Point Search. Compare how many vertices each one touches on the same query.
- **Changing graphs**: paint walls or cheaper terrain while a search runs and watch which methods stay correct
  (ALT after costs rise), which go stale (CH, ALT after costs drop), and which repair themselves cheaply
  (D* Lite, LPA*, Ramalingam-Reps, Customizable CH, Adaptive A*).
- **Anytime and approximate search**: weighted A*, ARA*.
- **One-to-many**: PHAST and RPHAST isochrones and distance tables, compared with repeated Dijkstra.
- **Real data**: import any city or country from OpenStreetMap and see the same algorithms at scale (on Slovakia,
  CH answers a query after expanding ~120 vertices where Dijkstra expands ~78,000).

## Getting started

Needs a recent stable Rust toolchain.

```bash
cargo run --release -p viz
```

Always use `--release`; the debug build is far too slow. The app opens in grid mode: drag the green and red
markers to set start and goal, add algorithm panes in the sidebar and press Play.

To try road networks, import some data first (downloads extracts from Geofabrik into `~/.cache/shorter-path`;
the available places are listed in [`cities.toml`](cities.toml)):

```bash
cargo run --release -p osm-import -- Bratislava Slovakia
```

then switch the mode at the top of the sidebar.

```bash
cargo test
```

runs the test suite; the exact algorithms are checked against plain Dijkstra on random maps and random edits.

## Learn more

- [User guide](docs/GUIDE.md): controls, demo scripts for each mode, measured numbers, command-line benchmarks,
  map file format, code layout.
- [`refs/`](refs/): the papers the implementations follow.
- [`NOTES.md`](NOTES.md): development log, design decisions and where the code deviates from the papers.

## Structure

| Crate | Contents |
| --- | --- |
| `core` | graph models and all algorithms, no GUI dependencies, tested headless; `bench*` binaries |
| `viz` | the GUI (Rust, egui) |
| `osm-import` | OpenStreetMap importer |

## License

GNU General Public License v3.0 or later, see [LICENSE](LICENSE). Map data © OpenStreetMap contributors (ODbL).
