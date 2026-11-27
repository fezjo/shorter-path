//! Road networks: a directed `CsrGraph` plus per-edge road class and drawing geometry, a compact
//! binary file format, and the geographic heuristic.
//!
//! Costs are travel times in tenths of a second (>= 1). Vertex coordinates (`CsrGraph::coord`) are
//! in metres on an equirectangular projection around `origin_lonlat`. Edge geometry (intermediate
//! polyline points, metres in the same frame) is stored once per road segment; the two directions
//! of a two-way road share it (`edge_geom` holds `geom_id * 2 + reversed`).
use crate::graph::{Cost, CsrGraph, Graph, INF};
use std::io::{self, Read, Write};

pub const EARTH_RADIUS_M: f64 = 6_371_008.8;

/// Road classes, most important first (this is also the drawing order from back to front reversed).
pub const CLASS_NAMES: [&str; 9] = ["motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street", "service"];
/// Default speeds in km/h per class when `maxspeed` is absent.
pub const DEFAULT_KMH: [f64; 9] = [110.0, 90.0, 70.0, 60.0, 50.0, 45.0, 30.0, 10.0, 20.0];

#[derive(Clone)]
pub struct RoadGraph {
    pub name: String,
    pub graph: CsrGraph,
    /// (lon, lat) in degrees of the projection origin
    pub origin_lonlat: (f64, f64),
    /// road class (index into `CLASS_NAMES`) per edge id
    pub edge_class: Vec<u8>,
    /// `geom_id * 2 + reversed` per edge id
    pub edge_geom: Vec<u32>,
    pub geom_first: Vec<u32>,
    pub geom_pts: Vec<(f32, f32)>,
    /// fastest speed on the map in m/s; basis of the geographic heuristic
    pub vmax_mps: f64,
}

/// Input record for `RoadGraph::build`: one directed edge.
pub struct RoadEdge {
    pub from: u32,
    pub to: u32,
    pub cost: Cost,
    pub class: u8,
    /// index into the geometry list given to `build`, and whether to read it backwards
    pub geom: u32,
    pub reversed: bool,
}

impl RoadGraph {
    /// `geoms[i]` are the intermediate points (metres) of segment `i`, from its first to last vertex.
    pub fn build(name: &str, origin_lonlat: (f64, f64), coords: Vec<(f64, f64)>, mut edges: Vec<RoadEdge>, geoms: Vec<Vec<(f32, f32)>>, vmax_mps: f64) -> RoadGraph {
        let n = coords.len();
        // CsrGraph sorts stably by tail; do the same here so per-edge arrays line up
        edges.sort_by_key(|e| e.from);
        let triples: Vec<(u32, u32, Cost)> = edges.iter().map(|e| (e.from, e.to, e.cost)).collect();
        let graph = CsrGraph::from_edges(n, &triples, coords);
        let mut geom_first = Vec::with_capacity(geoms.len() + 1);
        let mut geom_pts = Vec::new();
        for g in &geoms {
            geom_first.push(geom_pts.len() as u32);
            geom_pts.extend_from_slice(g);
        }
        geom_first.push(geom_pts.len() as u32);
        RoadGraph {
            name: name.to_string(),
            graph,
            origin_lonlat,
            edge_class: edges.iter().map(|e| e.class).collect(),
            edge_geom: edges.iter().map(|e| e.geom * 2 + e.reversed as u32).collect(),
            geom_first,
            geom_pts,
            vmax_mps,
        }
    }

    pub fn num_geoms(&self) -> usize {
        self.geom_first.len() - 1
    }

    /// Points of an edge's geometry, tail to head, excluding the endpoints themselves.
    pub fn edge_points(&self, e: usize) -> Vec<(f32, f32)> {
        let g = (self.edge_geom[e] / 2) as usize;
        let rev = self.edge_geom[e] % 2 == 1;
        let pts = &self.geom_pts[self.geom_first[g] as usize..self.geom_first[g + 1] as usize];
        if rev {
            pts.iter().rev().copied().collect()
        } else {
            pts.to_vec()
        }
    }

    /// Projection helpers (metres relative to the origin).
    pub fn project(&self, lon: f64, lat: f64) -> (f64, f64) {
        let (lon0, lat0) = self.origin_lonlat;
        let x = (lon - lon0).to_radians() * EARTH_RADIUS_M * lat0.to_radians().cos();
        let y = (lat - lat0).to_radians() * EARTH_RADIUS_M;
        (x, y)
    }
    pub fn unproject(&self, x: f64, y: f64) -> (f64, f64) {
        let (lon0, lat0) = self.origin_lonlat;
        (lon0 + (x / (EARTH_RADIUS_M * lat0.to_radians().cos())).to_degrees(), lat0 + (y / EARTH_RADIUS_M).to_degrees())
    }

    /// Bounding box of the vertices: (min_x, min_y, max_x, max_y).
    pub fn bounds(&self) -> (f64, f64, f64, f64) {
        let mut b = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for v in 0..self.graph.num_vertices() as u32 {
            let (x, y) = self.graph.coord(v).unwrap();
            b = (b.0.min(x), b.1.min(y), b.2.max(x), b.3.max(y));
        }
        b
    }

    /// Owning geographic heuristic between any two vertices, `h(a, b)` (for D* Lite).
    pub fn geo_pair_owned(&self) -> impl Fn(u32, u32) -> Cost + 'static {
        let coords: Vec<(f64, f64)> = (0..self.graph.num_vertices() as u32).map(|v| self.graph.coord(v).unwrap()).collect();
        let vmax = self.vmax_mps;
        move |a, b| {
            let (x, y) = coords[a as usize];
            let (gx, gy) = coords[b as usize];
            let d = ((x - gx).powi(2) + (y - gy).powi(2)).sqrt();
            ((d - 2.0).max(0.0) * 10.0 / vmax).floor() as Cost
        }
    }

    /// The geographic heuristic h(u -> goal) for one pair.
    pub fn geo_h(&self, u: u32, goal: u32) -> Cost {
        let (x, y) = self.graph.coord(u).unwrap();
        let (gx, gy) = self.graph.coord(goal).unwrap();
        let d = ((x - gx).powi(2) + (y - gy).powi(2)).sqrt();
        ((d - 2.0).max(0.0) * 10.0 / self.vmax_mps).floor() as Cost
    }

    /// Straight-line distance / fastest speed, in tenths of a second. Rounded down with a 2 m slack,
    /// so it is admissible and consistent despite coordinate rounding. Deliberately weak.
    pub fn geo_heuristic(&self, goal: u32) -> impl Fn(u32) -> Cost + '_ {
        let (gx, gy) = self.graph.coord(goal).unwrap();
        let vmax = self.vmax_mps;
        move |u| {
            let (x, y) = self.graph.coord(u).unwrap();
            let d = ((x - gx).powi(2) + (y - gy).powi(2)).sqrt();
            ((d - 2.0).max(0.0) * 10.0 / vmax).floor() as Cost
        }
    }

    /// Same, owning its data (usable with `Arc<CsrGraph>`-style searches).
    pub fn geo_heuristic_owned(&self, goal: u32) -> impl Fn(u32) -> Cost + 'static {
        let coords: Vec<(f64, f64)> = (0..self.graph.num_vertices() as u32).map(|v| self.graph.coord(v).unwrap()).collect();
        let (gx, gy) = coords[goal as usize];
        let vmax = self.vmax_mps;
        move |u| {
            let (x, y) = coords[u as usize];
            let d = ((x - gx).powi(2) + (y - gy).powi(2)).sqrt();
            ((d - 2.0).max(0.0) * 10.0 / vmax).floor() as Cost
        }
    }

    // ---- binary file ----
    pub fn save<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_all(b"SPRN0001")?;
        let name = self.name.as_bytes();
        w.write_all(&(name.len() as u32).to_le_bytes())?;
        w.write_all(name)?;
        let g = &self.graph;
        let (n, m) = (g.num_vertices(), g.num_edges());
        for v in [n as u64, m as u64, self.geom_first.len() as u64, self.geom_pts.len() as u64] {
            w.write_all(&v.to_le_bytes())?;
        }
        for v in [self.origin_lonlat.0, self.origin_lonlat.1, self.vmax_mps] {
            w.write_all(&v.to_le_bytes())?;
        }
        for v in 0..n as u32 {
            let (x, y) = g.coord(v).unwrap();
            w.write_all(&x.to_le_bytes())?;
            w.write_all(&y.to_le_bytes())?;
        }
        // out-CSR: first offsets are implied by the tail of every edge; write tails explicitly
        let mut tails = Vec::with_capacity(m);
        for u in 0..n as u32 {
            for _ in g.out_range(u) {
                tails.push(u);
            }
        }
        for (e, tail) in tails.iter().enumerate() {
            w.write_all(&tail.to_le_bytes())?;
            w.write_all(&g.edge_head(e).to_le_bytes())?;
            w.write_all(&g.base_cost(e).to_le_bytes())?;
            w.write_all(&[self.edge_class[e]])?;
            w.write_all(&self.edge_geom[e].to_le_bytes())?;
        }
        for v in &self.geom_first {
            w.write_all(&v.to_le_bytes())?;
        }
        for p in &self.geom_pts {
            w.write_all(&p.0.to_le_bytes())?;
            w.write_all(&p.1.to_le_bytes())?;
        }
        Ok(())
    }

    pub fn load<R: Read>(r: &mut R) -> io::Result<RoadGraph> {
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != b"SPRN0001" {
            return Err(bad("not a road graph file"));
        }
        let mut b4 = [0u8; 4];
        let mut b8 = [0u8; 8];
        r.read_exact(&mut b4)?;
        let mut name = vec![0u8; u32::from_le_bytes(b4) as usize];
        r.read_exact(&mut name)?;
        let mut rd_u64 = |r: &mut R| -> io::Result<u64> {
            r.read_exact(&mut b8)?;
            Ok(u64::from_le_bytes(b8))
        };
        let (n, m, gf, gp) = (rd_u64(r)? as usize, rd_u64(r)? as usize, rd_u64(r)? as usize, rd_u64(r)? as usize);
        if n > 1 << 28 || m > 1 << 30 || gf > 1 << 30 || gp > 1 << 31 {
            return Err(bad("implausible sizes"));
        }
        let mut f64s = [0f64; 3];
        for v in &mut f64s {
            *v = f64::from_bits(rd_u64(r)?);
        }
        let mut coords = Vec::with_capacity(n);
        for _ in 0..n {
            let x = f64::from_bits(rd_u64(r)?);
            let y = f64::from_bits(rd_u64(r)?);
            coords.push((x, y));
        }
        let mut edges = Vec::with_capacity(m);
        let (mut classes, mut geoms) = (Vec::with_capacity(m), Vec::with_capacity(m));
        let mut b1 = [0u8; 1];
        for _ in 0..m {
            r.read_exact(&mut b4)?;
            let from = u32::from_le_bytes(b4);
            r.read_exact(&mut b4)?;
            let to = u32::from_le_bytes(b4);
            let cost = rd_u64(r)?;
            r.read_exact(&mut b1)?;
            r.read_exact(&mut b4)?;
            let geom = u32::from_le_bytes(b4);
            if from as usize >= n || to as usize >= n || cost == 0 || cost >= INF {
                return Err(bad("corrupt edge"));
            }
            edges.push((from, to, cost));
            classes.push(b1[0]);
            geoms.push(geom);
        }
        let mut geom_first = Vec::with_capacity(gf);
        for _ in 0..gf {
            r.read_exact(&mut b4)?;
            geom_first.push(u32::from_le_bytes(b4));
        }
        let mut geom_pts = Vec::with_capacity(gp);
        for _ in 0..gp {
            r.read_exact(&mut b4)?;
            let x = f32::from_le_bytes(b4);
            r.read_exact(&mut b4)?;
            geom_pts.push((x, f32::from_le_bytes(b4)));
        }
        let graph = CsrGraph::from_edges(n, &edges, coords);
        Ok(RoadGraph {
            name: String::from_utf8_lossy(&name).into_owned(),
            graph,
            origin_lonlat: (f64s[0], f64s[1]),
            edge_class: classes,
            edge_geom: geoms,
            geom_first,
            geom_pts,
            vmax_mps: f64s[2],
        })
    }
}

/// Mark the vertices of the largest strongly connected component (iterative Kosaraju).
pub fn largest_scc<G: Graph>(g: &G) -> Vec<bool> {
    let n = g.num_vertices();
    // pass 1: finishing order on the forward graph
    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    for s in 0..n as u32 {
        if visited[s as usize] {
            continue;
        }
        visited[s as usize] = true;
        let mut stack: Vec<(u32, Vec<u32>)> = vec![(s, g.out_edges(s).map(|e| e.to).collect())];
        while let Some((u, nbrs)) = stack.last_mut() {
            if let Some(v) = nbrs.pop() {
                if !visited[v as usize] {
                    visited[v as usize] = true;
                    let list: Vec<u32> = g.out_edges(v).map(|e| e.to).collect();
                    stack.push((v, list));
                }
            } else {
                order.push(*u);
                stack.pop();
            }
        }
    }
    // pass 2: components on the reversed graph in reverse finishing order
    let mut comp = vec![u32::MAX; n];
    let mut sizes: Vec<usize> = Vec::new();
    for &s in order.iter().rev() {
        if comp[s as usize] != u32::MAX {
            continue;
        }
        let id = sizes.len() as u32;
        let mut size = 0;
        let mut stack = vec![s];
        comp[s as usize] = id;
        while let Some(u) = stack.pop() {
            size += 1;
            for e in g.in_edges(u) {
                if comp[e.to as usize] == u32::MAX {
                    comp[e.to as usize] = id;
                    stack.push(e.to);
                }
            }
        }
        sizes.push(size);
    }
    let best = sizes.iter().enumerate().max_by_key(|x| x.1).map(|x| x.0 as u32);
    comp.iter().map(|&c| Some(c) == best).collect()
}

/// Cache directory: `$SHORTER_PATH_CACHE`, else `$XDG_CACHE_HOME/shorter-path`, else `~/.cache/shorter-path`.
pub fn cache_dir() -> std::path::PathBuf {
    if let Ok(d) = std::env::var("SHORTER_PATH_CACHE") {
        return d.into();
    }
    if let Ok(d) = std::env::var("XDG_CACHE_HOME") {
        return std::path::Path::new(&d).join("shorter-path");
    }
    std::path::Path::new(&std::env::var("HOME").unwrap_or_else(|_| ".".into())).join(".cache/shorter-path")
}

/// Where the importer writes the graph of a city.
pub fn graph_path(name: &str) -> std::path::PathBuf {
    cache_dir().join("graphs").join(format!("{name}.sprn"))
}

/// Names of all imported graphs found in the cache.
pub fn available_graphs() -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(cache_dir().join("graphs"))
        .map(|d| d.filter_map(|e| e.ok()).filter_map(|e| e.path().file_stem().and_then(|s| s.to_str()).map(String::from)).collect())
        .unwrap_or_default();
    v.sort();
    v
}

pub fn load_graph(name: &str) -> io::Result<RoadGraph> {
    let f = std::fs::File::open(graph_path(name))?;
    RoadGraph::load(&mut io::BufReader::new(f))
}
