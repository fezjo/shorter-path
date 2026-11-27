//! Disk cache for preprocessing (ALT landmarks, Contraction Hierarchies) of road graphs, so the GUI
//! starts quickly after the first run. Files live in `<cache>/pre/` and are keyed by a fingerprint of
//! the graph (size and current costs) and of the build parameters: a changed graph or parameter
//! never loads a stale file, it just misses.
use crate::alt::{Alt, LandmarkStrategy};
use crate::cch::Cch;
use crate::ch::{Ch, ChBuildStats, ChEdge, ChParams};
use crate::graph::{Cost, CsrGraph, Graph};
use crate::roadnet::cache_dir;
use std::io::{self, Read, Write};
use std::path::PathBuf;

fn fnv(h: &mut u64, x: u64) {
    for b in x.to_le_bytes() {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x100_0000_01b3);
    }
}

/// Fingerprint of a graph: vertex count, edge count, every edge head and current cost.
pub fn fingerprint(g: &CsrGraph) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    fnv(&mut h, g.num_vertices() as u64);
    fnv(&mut h, g.num_edges() as u64);
    for e in 0..g.num_edges() {
        fnv(&mut h, g.edge_head(e) as u64);
        fnv(&mut h, g.cost(e));
    }
    h
}

fn path(name: &str, what: &str) -> PathBuf {
    cache_dir().join("pre").join(format!("{name}-{what}.bin"))
}

struct W(Vec<u8>);
impl W {
    fn u64(&mut self, x: u64) {
        self.0.extend_from_slice(&x.to_le_bytes());
    }
    fn u32(&mut self, x: u32) {
        self.0.extend_from_slice(&x.to_le_bytes());
    }
    fn f64(&mut self, x: f64) {
        self.u64(x.to_bits());
    }
}
struct R<'a>(&'a [u8]);
impl R<'_> {
    fn bytes(&mut self, n: usize) -> io::Result<&[u8]> {
        if self.0.len() < n {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> io::Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }
    /// A length that cannot exceed what is left to read (guards against corrupt files).
    fn len(&mut self, min_item: usize) -> io::Result<usize> {
        let n = self.u64()? as usize;
        if n.saturating_mul(min_item) > self.0.len() {
            return Err(io::ErrorKind::InvalidData.into());
        }
        Ok(n)
    }
}

fn write_file(p: PathBuf, w: W) -> io::Result<()> {
    std::fs::create_dir_all(p.parent().unwrap())?;
    let tmp = p.with_extension("tmp");
    std::fs::File::create(&tmp)?.write_all(&w.0)?;
    std::fs::rename(tmp, p)
}

fn read_file(p: PathBuf) -> Option<Vec<u8>> {
    let mut v = Vec::new();
    std::fs::File::open(p).ok()?.read_to_end(&mut v).ok()?;
    Some(v)
}

const MAGIC_ALT: u64 = 0x414c_5430_0001;
const MAGIC_CCH: u64 = 0x4343_4830_0001;
const MAGIC_CH: u64 = 0x4348_3030_0001;

pub fn save_alt(name: &str, g: &CsrGraph, alt: &Alt) -> io::Result<()> {
    let mut w = W(Vec::new());
    w.u64(MAGIC_ALT);
    w.u64(fingerprint(g));
    w.u64(alt.preprocessing_us);
    w.u64(matches!(alt.strategy, LandmarkStrategy::Planar) as u64);
    w.u64(alt.landmarks.len() as u64);
    for &l in &alt.landmarks {
        w.u32(l);
    }
    let (from, to) = alt.tables();
    w.u64(to.is_some() as u64);
    w.u64(g.num_vertices() as u64);
    for t in from.iter().chain(to.into_iter().flatten()) {
        for &d in t {
            w.u64(d);
        }
    }
    write_file(path(name, &format!("alt{}", alt.landmarks.len())), w)
}

pub fn load_alt(name: &str, g: &CsrGraph, k: usize) -> Option<Alt> {
    let data = read_file(path(name, &format!("alt{k}")))?;
    let mut r = R(&data);
    (|| -> io::Result<Option<Alt>> {
        if r.u64()? != MAGIC_ALT || r.u64()? != fingerprint(g) {
            return Ok(None);
        }
        let us = r.u64()?;
        let strategy = if r.u64()? == 1 { LandmarkStrategy::Planar } else { LandmarkStrategy::Farthest };
        let nl = r.len(4)?;
        let landmarks: Vec<u32> = (0..nl).map(|_| r.u32()).collect::<io::Result<_>>()?;
        let has_to = r.u64()? == 1;
        let n = r.u64()? as usize;
        if n != g.num_vertices() || n.saturating_mul(nl).saturating_mul(8) > r.0.len() {
            return Ok(None);
        }
        let table = |r: &mut R| -> io::Result<Vec<Vec<Cost>>> { (0..nl).map(|_| (0..n).map(|_| r.u64()).collect()).collect() };
        let from = table(&mut r)?;
        let to = if has_to { Some(table(&mut r)?) } else { None };
        Ok(Some(Alt::from_parts(landmarks, from, to, us, strategy)))
    })()
    .ok()
    .flatten()
}

fn params_key(p: &ChParams) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    fnv(&mut h, p.settle_limit as u64);
    fnv(&mut h, p.hop_limit as u64);
    fnv(&mut h, p.edge_diff_weight.to_bits());
    fnv(&mut h, p.contracted_neighbors_weight.to_bits());
    h
}

pub fn save_ch(name: &str, g: &CsrGraph, ch: &Ch) -> io::Result<()> {
    let mut w = W(Vec::new());
    w.u64(MAGIC_CH);
    w.u64(fingerprint(g));
    w.u64(params_key(&ch.params));
    w.u64(ch.params.settle_limit as u64);
    w.u64(ch.params.hop_limit as u64);
    w.f64(ch.params.edge_diff_weight);
    w.f64(ch.params.contracted_neighbors_weight);
    let b = &ch.build;
    for x in [b.vertices as u64, b.original_edges as u64, b.shortcuts as u64, b.upward_edges as u64, b.witness_searches, b.max_up_degree as u64] {
        w.u64(x);
    }
    w.f64(b.contraction_ms);
    w.u64(ch.n as u64);
    for &r in &ch.rank {
        w.u32(r);
    }
    for lists in [&ch.up_out, &ch.up_in] {
        for l in lists.iter() {
            w.u32(l.len() as u32);
            for e in l {
                w.u32(e.to);
                w.u64(e.cost);
                w.u32(e.mid);
            }
        }
    }
    w.u64(ch.shortcuts.len() as u64);
    for &(a, b, m) in &ch.shortcuts {
        w.u32(a);
        w.u32(b);
        w.u32(m);
    }
    write_file(path(name, "ch"), w)
}

pub fn load_ch(name: &str, g: &CsrGraph, params: &ChParams) -> Option<Ch> {
    let data = read_file(path(name, "ch"))?;
    let mut r = R(&data);
    (|| -> io::Result<Option<Ch>> {
        if r.u64()? != MAGIC_CH || r.u64()? != fingerprint(g) || r.u64()? != params_key(params) {
            return Ok(None);
        }
        let p = ChParams { settle_limit: r.u64()? as usize, hop_limit: r.u64()? as usize, edge_diff_weight: r.f64()?, contracted_neighbors_weight: r.f64()? };
        let build = ChBuildStats {
            vertices: r.u64()? as usize,
            original_edges: r.u64()? as usize,
            shortcuts: r.u64()? as usize,
            upward_edges: r.u64()? as usize,
            witness_searches: r.u64()?,
            max_up_degree: r.u64()? as usize,
            contraction_ms: r.f64()?,
        };
        let n = r.len(4)?;
        if n != g.num_vertices() {
            return Ok(None);
        }
        let rank: Vec<u32> = (0..n).map(|_| r.u32()).collect::<io::Result<_>>()?;
        let mut sides: Vec<Vec<Vec<ChEdge>>> = Vec::new();
        for _ in 0..2 {
            let mut lists = Vec::with_capacity(n);
            for _ in 0..n {
                let k = r.u32()? as usize;
                if k.saturating_mul(16) > r.0.len() {
                    return Err(io::ErrorKind::InvalidData.into());
                }
                let mut l = Vec::with_capacity(k);
                for _ in 0..k {
                    l.push(ChEdge { to: r.u32()?, cost: r.u64()?, mid: r.u32()? });
                }
                lists.push(l);
            }
            sides.push(lists);
        }
        let ns = r.len(12)?;
        let shortcuts: Vec<(u32, u32, u32)> = (0..ns).map(|_| Ok((r.u32()?, r.u32()?, r.u32()?))).collect::<io::Result<_>>()?;
        let up_in = sides.pop().unwrap();
        let up_out = sides.pop().unwrap();
        Ok(Some(Ch { n, rank, up_out, up_in, shortcuts, build, params: p }))
    })()
    .ok()
    .flatten()
}

/// Fingerprint of the topology and the vertex coordinates only (no costs): the Customizable CH
/// structure does not depend on the metric, so traffic changes must not invalidate it.
pub fn topology_fingerprint(g: &CsrGraph) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    fnv(&mut h, g.num_vertices() as u64);
    fnv(&mut h, g.num_edges() as u64);
    for e in 0..g.num_edges() {
        fnv(&mut h, g.edge_head(e) as u64);
    }
    for v in 0..g.num_vertices() as u32 {
        if let Some((x, y)) = g.coord(v) {
            fnv(&mut h, x.to_bits());
            fnv(&mut h, y.to_bits());
        }
    }
    h
}

/// Save the metric-independent part of a Customizable CH (order and upward structure).
pub fn save_cch(name: &str, g: &CsrGraph, cch: &Cch) -> io::Result<()> {
    let (order, up_first, up_to) = cch.structure_parts();
    let mut w = W(Vec::new());
    w.u64(MAGIC_CCH);
    w.u64(topology_fingerprint(g));
    w.f64(cch.stats.order_ms + cch.stats.structure_ms);
    for part in [order, up_first, up_to] {
        w.u64(part.len() as u64);
        for &x in part {
            w.u32(x);
        }
    }
    write_file(path(name, "cch"), w)
}

/// Load a cached structure; the result still needs `customize`. The second value is the time the
/// original build took (ms).
pub fn load_cch(name: &str, g: &CsrGraph) -> Option<(Cch, f64)> {
    let data = read_file(path(name, "cch"))?;
    let mut r = R(&data);
    (|| -> io::Result<Option<(Cch, f64)>> {
        if r.u64()? != MAGIC_CCH || r.u64()? != topology_fingerprint(g) {
            return Ok(None);
        }
        let ms = r.f64()?;
        let mut parts: Vec<Vec<u32>> = Vec::new();
        for _ in 0..3 {
            let k = r.len(4)?;
            parts.push((0..k).map(|_| r.u32()).collect::<io::Result<_>>()?);
        }
        let up_to = parts.pop().unwrap();
        let up_first = parts.pop().unwrap();
        let order = parts.pop().unwrap();
        let n = g.num_vertices();
        if order.len() != n || up_first.len() != n + 1 || up_first.last().copied() != Some(up_to.len() as u32) {
            return Ok(None);
        }
        Ok(Some((Cch::from_structure(g, order, up_first, up_to), ms)))
    })()
    .ok()
    .flatten()
}
