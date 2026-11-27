//! OpenStreetMap importer: `.osm.pbf` -> `RoadGraph`.
//!
//! Pipeline: read drivable `highway=*` ways -> cut them into segments between junction nodes
//! (shared nodes and way ends) -> optional bounding-box clip -> directed edges with travel times in
//! tenths of a second -> keep the largest strongly connected component -> contract degree-2
//! vertices (keeping the polyline geometry for drawing).
//!
//! Limitations (also shown in the GUI "About"): turn restrictions and turn costs are ignored;
//! only `maxspeed`, not `maxspeed:forward/backward` or conditional limits, is read; distances are
//! measured in an equirectangular projection (error up to about 2% across a country).
use spcore::graph::{Cost, CsrGraph};
use spcore::roadnet::{largest_scc, RoadEdge, RoadGraph, DEFAULT_KMH, EARTH_RADIUS_M};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dir {
    Both,
    Forward,
    Backward,
}

#[derive(Clone, Debug)]
pub struct WayRec {
    pub refs: Vec<i64>,
    pub class: u8,
    pub dir: Dir,
    pub speed_kmh: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct BBox {
    pub min_lon: f64,
    pub min_lat: f64,
    pub max_lon: f64,
    pub max_lat: f64,
}

impl BBox {
    fn contains(&self, lon: f64, lat: f64) -> bool {
        lon >= self.min_lon && lon <= self.max_lon && lat >= self.min_lat && lat <= self.max_lat
    }
}

#[derive(Clone, Debug, Default)]
pub struct ImportOptions {
    pub include_service: bool,
}

/// Turn the tags of a way into a `WayRec` (without node refs), or `None` if cars cannot use it.
pub fn classify<'a>(tags: impl Iterator<Item = (&'a str, &'a str)>, opts: &ImportOptions) -> Option<(u8, Dir, f64)> {
    let mut highway = None;
    let (mut oneway, mut junction, mut maxspeed) = (None, None, None);
    let mut blocked = false;
    let mut motor_yes = false;
    for (k, v) in tags {
        match k {
            "highway" => highway = Some(v),
            "oneway" => oneway = Some(v),
            "junction" => junction = Some(v),
            "maxspeed" => maxspeed = Some(v),
            "area" if v == "yes" => blocked = true,
            "access" if v == "no" || v == "private" => blocked = true,
            "vehicle" if v == "no" => blocked = true,
            "motor_vehicle" | "motorcar" => {
                if v == "yes" || v == "designated" || v == "permissive" {
                    motor_yes = true;
                } else if v == "no" || v == "private" {
                    blocked = true;
                }
            }
            _ => {}
        }
    }
    if blocked && !motor_yes {
        return None;
    }
    let hw = highway?;
    let (base, link) = match hw.strip_suffix("_link") {
        Some(b) => (b, true),
        None => (hw, false),
    };
    let class = match base {
        "motorway" => 0,
        "trunk" => 1,
        "primary" => 2,
        "secondary" => 3,
        "tertiary" => 4,
        "unclassified" => 5,
        "residential" => 6,
        "living_street" if !link => 7,
        "service" if !link && opts.include_service => 8,
        _ => return None,
    };
    let mut kmh = DEFAULT_KMH[class as usize];
    if link {
        kmh = (kmh * 0.6).max(20.0);
    }
    if let Some(ms) = maxspeed {
        if let Some(v) = parse_maxspeed(ms) {
            kmh = v;
        }
    }
    let implicit_oneway = class == 0 || matches!(junction, Some("roundabout") | Some("circular"));
    let dir = match oneway {
        Some("yes") | Some("true") | Some("1") => Dir::Forward,
        Some("-1") | Some("reverse") => Dir::Backward,
        Some("no") | Some("false") | Some("0") => Dir::Both,
        _ if implicit_oneway => Dir::Forward,
        _ => Dir::Both,
    };
    Some((class, dir, kmh))
}

/// "50", "50 km/h", "30 mph", "walk"; anything else (country codes, "none", "signals") is ignored.
pub fn parse_maxspeed(s: &str) -> Option<f64> {
    let s = s.trim();
    if s == "walk" {
        return Some(7.0);
    }
    let digits: String = s.chars().take_while(|c| c.is_ascii_digit()).collect();
    let v: f64 = digits.parse().ok()?;
    let v = if s.contains("mph") { v * 1.609 } else { v };
    (5.0..=140.0).contains(&v).then_some(v)
}

struct Rec {
    a: u32,
    b: u32,
    pts: Vec<(f32, f32)>,
    len_m: f64,
    class: u8,
    kmh: f64,
    fwd: Option<Cost>,
    bwd: Option<Cost>,
    alive: bool,
}

fn travel_tenths(len_m: f64, kmh: f64) -> Cost {
    ((len_m / (kmh / 3.6) * 10.0).ceil() as Cost).max(1)
}

/// Build a road graph. `ways[i].refs` are OSM node ids; `node_ids` must be sorted and unique and
/// `node_lonlat[i]` is the position of `node_ids[i]` (`None` if the node is missing).
pub fn build(name: &str, bbox: Option<BBox>, ways: &[WayRec], node_ids: &[i64], node_lonlat: &[Option<(f64, f64)>]) -> RoadGraph {
    assert_eq!(node_ids.len(), node_lonlat.len());
    let idx_of = |id: i64| node_ids.binary_search(&id).ok();
    // nodes outside the box count as missing
    let pos = |i: usize| node_lonlat[i].filter(|&(lon, lat)| bbox.is_none_or(|b| b.contains(lon, lat)));

    // junction nodes: used by two or more ways/positions, or at a way's end
    let mut uses = vec![0u8; node_ids.len()];
    for w in ways {
        for (k, &r) in w.refs.iter().enumerate() {
            if let Some(i) = idx_of(r) {
                uses[i] = uses[i].saturating_add(1);
                if k == 0 || k + 1 == w.refs.len() {
                    uses[i] = uses[i].saturating_add(1);
                }
            }
        }
    }

    // projection origin: centre of the box, or of the used nodes
    let origin = match bbox {
        Some(b) => ((b.min_lon + b.max_lon) / 2.0, (b.min_lat + b.max_lat) / 2.0),
        None => {
            let (mut lo, mut hi) = ((f64::MAX, f64::MAX), (f64::MIN, f64::MIN));
            for p in node_lonlat.iter().flatten() {
                lo = (lo.0.min(p.0), lo.1.min(p.1));
                hi = (hi.0.max(p.0), hi.1.max(p.1));
            }
            if lo.0 > hi.0 {
                (0.0, 0.0)
            } else {
                ((lo.0 + hi.0) / 2.0, (lo.1 + hi.1) / 2.0)
            }
        }
    };
    let kx = EARTH_RADIUS_M * origin.1.to_radians().cos();
    let project = |lon: f64, lat: f64| ((lon - origin.0).to_radians() * kx, (lat - origin.1).to_radians() * EARTH_RADIUS_M);

    // segments between junctions
    let mut vid: HashMap<usize, u32> = HashMap::new();
    let mut coords: Vec<(f64, f64)> = Vec::new();
    let mut recs: Vec<Rec> = Vec::new();
    for w in ways {
        let mut cur: Vec<usize> = Vec::new(); // node indices of the open segment, first is a junction
        for &r in &w.refs {
            let Some(i) = idx_of(r).filter(|&i| pos(i).is_some()) else {
                cur.clear();
                continue;
            };
            let is_junction = uses[i] >= 2;
            if cur.is_empty() {
                if is_junction {
                    cur.push(i);
                }
                continue;
            }
            cur.push(i);
            if !is_junction {
                continue;
            }
            // emit the segment cur[0] .. i
            let first = cur[0];
            let pts: Vec<(f64, f64)> = cur.iter().map(|&k| {
                let (lon, lat) = pos(k).unwrap();
                project(lon, lat)
            }).collect();
            cur = vec![i];
            if first == i {
                continue; // loop road
            }
            let len: f64 = pts.windows(2).map(|p| ((p[0].0 - p[1].0).powi(2) + (p[0].1 - p[1].1).powi(2)).sqrt()).sum();
            let mut vertex = |k: usize, p: (f64, f64)| {
                *vid.entry(k).or_insert_with(|| {
                    coords.push(p);
                    (coords.len() - 1) as u32
                })
            };
            let (a, b) = (vertex(first, pts[0]), vertex(i, *pts.last().unwrap()));
            let c = travel_tenths(len, w.speed_kmh);
            let (fwd, bwd) = match w.dir {
                Dir::Both => (Some(c), Some(c)),
                Dir::Forward => (Some(c), None),
                Dir::Backward => (None, Some(c)),
            };
            recs.push(Rec {
                a,
                b,
                pts: pts[1..pts.len() - 1].iter().map(|p| (p.0 as f32, p.1 as f32)).collect(),
                len_m: len,
                class: w.class,
                kmh: w.speed_kmh,
                fwd,
                bwd,
                alive: true,
            });
        }
    }
    let n0 = coords.len();

    // largest strongly connected component
    let mut triples: Vec<(u32, u32, Cost)> = Vec::new();
    for r in &recs {
        if let Some(c) = r.fwd {
            triples.push((r.a, r.b, c));
        }
        if let Some(c) = r.bwd {
            triples.push((r.b, r.a, c));
        }
    }
    let keep = largest_scc(&CsrGraph::from_edges(n0, &triples, vec![]));
    if std::env::var("OSM_DEBUG").is_ok() {
        eprintln!("  debug: {} segments, {} junction vertices, {} in largest SCC", recs.len(), n0, keep.iter().filter(|&&k| k).count());
    }
    for r in &mut recs {
        if !keep[r.a as usize] || !keep[r.b as usize] {
            r.alive = false;
        }
    }

    // contract degree-2 vertices
    let mut inc: Vec<Vec<usize>> = vec![Vec::new(); n0];
    for (i, r) in recs.iter().enumerate() {
        if r.alive {
            inc[r.a as usize].push(i);
            inc[r.b as usize].push(i);
        }
    }
    let mut vdead = vec![false; n0];
    let mut work: Vec<u32> = (0..n0 as u32).collect();
    while let Some(v) = work.pop() {
        let vi = v as usize;
        if vdead[vi] || inc[vi].len() != 2 || inc[vi][0] == inc[vi][1] {
            continue;
        }
        let (i1, i2) = (inc[vi][0], inc[vi][1]);
        let other = |r: &Rec| if r.a == v { r.b } else { r.a };
        let (a, b) = (other(&recs[i1]), other(&recs[i2]));
        if a == b || a == v || b == v {
            continue;
        }
        // orient r1 as a -> v and r2 as v -> b
        let (c1f, c1b, p1) = oriented(&recs[i1], a);
        let (c2f, c2b, p2) = oriented(&recs[i2], v);
        let fwd = c1f.zip(c2f).map(|(x, y)| x + y);
        let bwd = c2b.zip(c1b).map(|(x, y)| x + y);
        let mut pts = p1;
        pts.push((coords[vi].0 as f32, coords[vi].1 as f32));
        pts.extend(p2);
        let (r1, r2) = (&recs[i1], &recs[i2]);
        let (class, kmh) = if r1.len_m >= r2.len_m { (r1.class, r1.kmh) } else { (r2.class, r2.kmh) };
        let len_m = r1.len_m + r2.len_m;
        recs[i1].alive = false;
        recs[i2].alive = false;
        vdead[vi] = true;
        inc[vi].clear();
        inc[a as usize].retain(|&x| x != i1 && x != i2);
        inc[b as usize].retain(|&x| x != i1 && x != i2);
        if fwd.is_some() || bwd.is_some() {
            let id = recs.len();
            recs.push(Rec { a, b, pts, len_m, class, kmh, fwd, bwd, alive: true });
            inc[a as usize].push(id);
            inc[b as usize].push(id);
        }
        work.push(a);
        work.push(b);
    }

    // compact vertices and emit
    let mut new_id = vec![u32::MAX; n0];
    let mut out_coords = Vec::new();
    for v in 0..n0 {
        if !vdead[v] && keep[v] && !inc[v].is_empty() {
            new_id[v] = out_coords.len() as u32;
            out_coords.push(coords[v]);
        }
    }
    let mut edges = Vec::new();
    let mut geoms = Vec::new();
    let mut vmax_kmh: f64 = 1.0;
    for r in recs.iter().filter(|r| r.alive) {
        let g = geoms.len() as u32;
        geoms.push(r.pts.clone());
        vmax_kmh = vmax_kmh.max(r.kmh);
        let (a, b) = (new_id[r.a as usize], new_id[r.b as usize]);
        if let Some(c) = r.fwd {
            edges.push(RoadEdge { from: a, to: b, cost: c, class: r.class, geom: g, reversed: false });
        }
        if let Some(c) = r.bwd {
            edges.push(RoadEdge { from: b, to: a, cost: c, class: r.class, geom: g, reversed: true });
        }
    }
    RoadGraph::build(name, origin, out_coords, edges, geoms, vmax_kmh / 3.6)
}

/// (cost from `from` to the other end, cost back, intermediate points from `from` to the other end).
fn oriented(r: &Rec, from: u32) -> (Option<Cost>, Option<Cost>, Vec<(f32, f32)>) {
    if r.a == from {
        (r.fwd, r.bwd, r.pts.clone())
    } else {
        (r.bwd, r.fwd, r.pts.iter().rev().copied().collect())
    }
}

/// Read ways and node positions from a `.osm.pbf` file (two passes).
/// Ways, sorted unique node ids, and their positions.
pub type PbfData = (Vec<WayRec>, Vec<i64>, Vec<Option<(f64, f64)>>);

pub fn read_pbf(path: &str, opts: &ImportOptions, mut progress: impl FnMut(&str)) -> Result<PbfData, String> {
    use osmpbf::{Element, ElementReader};
    progress("pass 1/2: ways");
    let mut ways = Vec::new();
    let reader = ElementReader::from_path(path).map_err(|e| e.to_string())?;
    reader
        .for_each(|el| {
            if let Element::Way(w) = el {
                if let Some((class, dir, speed_kmh)) = classify(w.tags(), opts) {
                    let refs: Vec<i64> = w.refs().collect();
                    if refs.len() >= 2 {
                        ways.push(WayRec { refs, class, dir, speed_kmh });
                    }
                }
            }
        })
        .map_err(|e| e.to_string())?;
    progress(&format!("{} drivable ways; pass 2/2: nodes", ways.len()));
    let mut ids: Vec<i64> = ways.iter().flat_map(|w| w.refs.iter().copied()).collect();
    ids.sort_unstable();
    ids.dedup();
    let mut pos: Vec<Option<(f64, f64)>> = vec![None; ids.len()];
    let reader = ElementReader::from_path(path).map_err(|e| e.to_string())?;
    reader
        .for_each(|el| {
            let (id, lon, lat) = match el {
                Element::Node(n) => (n.id(), n.lon(), n.lat()),
                Element::DenseNode(n) => (n.id(), n.lon(), n.lat()),
                _ => return,
            };
            if let Ok(i) = ids.binary_search(&id) {
                pos[i] = Some((lon, lat));
            }
        })
        .map_err(|e| e.to_string())?;
    Ok((ways, ids, pos))
}

pub fn import_pbf(path: &str, name: &str, bbox: Option<BBox>, opts: &ImportOptions, progress: impl FnMut(&str)) -> Result<RoadGraph, String> {
    let (ways, ids, pos) = read_pbf(path, opts, progress)?;
    Ok(build(name, bbox, &ways, &ids, &pos))
}

// ---- configuration ----
#[derive(serde::Deserialize, Clone, Debug)]
pub struct CityConfig {
    pub name: String,
    pub source: String,
    #[serde(default)]
    pub url: String,
    pub bbox: Option<[f64; 4]>,
    pub centre: Option<[f64; 2]>,
    #[serde(default)]
    pub kind: String,
}

#[derive(serde::Deserialize, Debug)]
pub struct Config {
    pub city: Vec<CityConfig>,
}

impl CityConfig {
    pub fn bbox(&self) -> Option<BBox> {
        self.bbox.map(|b| BBox { min_lon: b[0], min_lat: b[1], max_lon: b[2], max_lat: b[3] })
    }
}

pub fn load_config(path: &str) -> Result<Config, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    toml::from_str(&text).map_err(|e| format!("{path}: {e}"))
}

pub use spcore::roadnet::{cache_dir, graph_path};
