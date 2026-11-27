//! Writes a small synthetic OpenStreetMap extract (.osm.pbf, uncompressed blobs) so importer tests
//! run the real PBF reading path without a download.
use std::collections::HashMap;

fn varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}
fn zigzag(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}
fn field_varint(out: &mut Vec<u8>, field: u32, v: u64) {
    varint(out, (field as u64) << 3);
    varint(out, v);
}
fn field_bytes(out: &mut Vec<u8>, field: u32, b: &[u8]) {
    varint(out, ((field as u64) << 3) | 2);
    varint(out, b.len() as u64);
    out.extend_from_slice(b);
}
fn packed(out: &mut Vec<u8>, field: u32, vals: impl Iterator<Item = u64>) {
    let mut tmp = Vec::new();
    for v in vals {
        varint(&mut tmp, v);
    }
    field_bytes(out, field, &tmp);
}

type WayDef = (i64, Vec<i64>, Vec<(&'static str, String)>);

pub struct Osm {
    pub nodes: Vec<(i64, f64, f64)>,
    /// (id, refs, tags)
    pub ways: Vec<WayDef>,
}

fn blob(kind: &str, data: &[u8]) -> Vec<u8> {
    let mut b = Vec::new();
    field_bytes(&mut b, 1, data); // Blob.raw
    let mut h = Vec::new();
    field_bytes(&mut h, 1, kind.as_bytes());
    field_varint(&mut h, 3, b.len() as u64);
    let mut out = (h.len() as u32).to_be_bytes().to_vec();
    out.extend(h);
    out.extend(b);
    out
}

impl Osm {
    pub fn to_pbf(&self) -> Vec<u8> {
        let mut header = Vec::new();
        field_bytes(&mut header, 4, b"OsmSchema-V0.6");
        let mut file = blob("OSMHeader", &header);

        let mut strings: Vec<String> = vec![String::new()];
        let mut sidx: HashMap<String, u32> = HashMap::new();
        let mut intern = |s: &str| -> u32 {
            if let Some(&i) = sidx.get(s) {
                return i;
            }
            strings.push(s.to_string());
            let i = (strings.len() - 1) as u32;
            sidx.insert(s.to_string(), i);
            i
        };
        let mut group = Vec::new();
        for &(id, lon, lat) in &self.nodes {
            let mut n = Vec::new();
            field_varint(&mut n, 1, zigzag(id));
            field_varint(&mut n, 8, zigzag((lat * 1e7).round() as i64));
            field_varint(&mut n, 9, zigzag((lon * 1e7).round() as i64));
            field_bytes(&mut group, 1, &n);
        }
        for (id, refs, tags) in &self.ways {
            let mut w = Vec::new();
            field_varint(&mut w, 1, *id as u64);
            let keys: Vec<u64> = tags.iter().map(|t| intern(t.0) as u64).collect();
            let vals: Vec<u64> = tags.iter().map(|t| intern(&t.1) as u64).collect();
            packed(&mut w, 2, keys.into_iter());
            packed(&mut w, 3, vals.into_iter());
            let mut prev = 0i64;
            let deltas: Vec<u64> = refs
                .iter()
                .map(|&r| {
                    let d = r - prev;
                    prev = r;
                    zigzag(d)
                })
                .collect();
            packed(&mut w, 8, deltas.into_iter());
            field_bytes(&mut group, 3, &w);
        }
        let mut st = Vec::new();
        for s in &strings {
            field_bytes(&mut st, 1, s.as_bytes());
        }
        let mut block = Vec::new();
        field_bytes(&mut block, 1, &st);
        field_bytes(&mut block, 2, &group);
        file.extend(blob("OSMData", &block));
        file
    }
}

pub const LON0: f64 = 17.10;
pub const LAT0: f64 = 48.15;
pub const DLON: f64 = 0.0010; // ~74 m
pub const DLAT: f64 = 0.0007; // ~78 m
pub const NX: i64 = 60;
pub const NY: i64 = 50;

pub fn node_id(x: i64, y: i64) -> i64 {
    1000 + y * NX + x
}
pub fn node_lonlat(x: i64, y: i64) -> (f64, f64) {
    (LON0 + x as f64 * DLON, LAT0 + y as f64 * DLAT)
}

/// A 60 x 50 street grid with: every 5th row primary (70 km/h), a motorway column (implicit
/// one-way), a one-way street, a reversed one-way street, a roundabout, a footway, a private road,
/// a one-way dead-end spur (not strongly connected) and a separate island of streets.
pub fn city() -> Osm {
    let mut nodes = Vec::new();
    for y in 0..NY {
        for x in 0..NX {
            let (lon, lat) = node_lonlat(x, y);
            nodes.push((node_id(x, y), lon, lat));
        }
    }
    let mut ways = Vec::new();
    let mut wid = 1;
    let mut way = |refs: Vec<i64>, tags: Vec<(&'static str, String)>| {
        ways.push((wid, refs, tags));
        wid += 1;
    };
    let t = |k: &'static str, v: &str| (k, v.to_string());
    for y in 0..NY {
        let refs: Vec<i64> = (0..NX).map(|x| node_id(x, y)).collect();
        match y {
            10 => way(refs, vec![t("highway", "residential"), t("oneway", "yes")]), // one-way street, west -> east
            20 => way(refs, vec![t("highway", "residential"), t("oneway", "-1")]),  // one-way, east -> west
            _ if y % 5 == 0 => way(refs, vec![t("highway", "primary"), t("maxspeed", "70")]),
            _ => way(refs, vec![t("highway", "residential"), t("maxspeed", "30")]),
        }
    }
    for x in 0..NX {
        let refs: Vec<i64> = (0..NY).map(|y| node_id(x, y)).collect();
        if x == 30 {
            way(refs, vec![t("highway", "motorway")]); // implicitly one-way south -> north
        } else {
            way(refs, vec![t("highway", "tertiary"), t("maxspeed", "50")]);
        }
    }
    // roundabout appended outside the grid, connected to grid node (59, 49)
    let base = 900_000;
    let (cx, cy) = (LON0 + 61.5 * DLON, LAT0 + 49.0 * DLAT);
    let mut ring = vec![node_id(59, 49)];
    for k in 1..8 {
        let a = k as f64 / 8.0 * std::f64::consts::TAU;
        ring.push(base + k);
        nodes.push((base + k, cx + 0.0007 * a.cos(), cy + 0.0005 * a.sin()));
    }
    ring.push(node_id(59, 49));
    way(ring, vec![t("highway", "secondary"), t("junction", "roundabout")]);
    // footway and private road: must be ignored
    nodes.push((800_001, LON0 + 0.0003, LAT0 - 0.0010));
    nodes.push((800_002, LON0 + 0.0006, LAT0 - 0.0010));
    nodes.push((800_003, LON0 + 0.0009, LAT0 - 0.0014));
    way(vec![node_id(0, 0), 800_001, 800_002], vec![t("highway", "footway")]);
    way(vec![node_id(0, 0), 800_003], vec![t("highway", "residential"), t("access", "private")]);
    // one-way spur leaving the grid: reachable but a dead end (outside the SCC)
    nodes.push((700_001, LON0 - 0.0015, LAT0 + 0.0020));
    way(vec![node_id(0, 2), 700_001], vec![t("highway", "residential"), t("oneway", "yes")]);
    // island: two streets, disconnected from the city
    for k in 0..3 {
        nodes.push((600_001 + k, LON0 + 0.2 + k as f64 * 0.001, LAT0 + 0.2));
    }
    way(vec![600_001, 600_002, 600_003], vec![t("highway", "residential")]);
    Osm { nodes, ways }
}
