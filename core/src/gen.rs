//! Seeded random map generators (more in a later milestone).
use crate::grid::*;
use crate::rng::Rng;

/// Random terrain mix with `wall_pct` percent walls.
pub fn random_map(w: usize, h: usize, seed: u64, wall_pct: usize) -> Grid {
    let mut rng = Rng::new(seed);
    let mut g = Grid::new(w, h, GRASS);
    for c in g.cells.iter_mut() {
        *c = if rng.below(100) < wall_pct {
            WALL
        } else {
            [ROAD, GRASS, GRASS, FOREST, SWAMP][rng.below(5)]
        };
    }
    g
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapKind {
    RandomWalls,
    Rooms,
    Noise,
    RoadsOverGrass,
}

impl MapKind {
    pub const ALL: [(MapKind, &'static str); 4] = [
        (MapKind::RandomWalls, "random walls"),
        (MapKind::Rooms, "rooms with doors"),
        (MapKind::Noise, "smooth noise terrain"),
        (MapKind::RoadsOverGrass, "roads over grass"),
    ];
    pub fn parse(s: &str) -> Option<MapKind> {
        match s {
            "random" | "walls" => Some(MapKind::RandomWalls),
            "rooms" => Some(MapKind::Rooms),
            "noise" => Some(MapKind::Noise),
            "roads" => Some(MapKind::RoadsOverGrass),
            _ => None,
        }
    }
}

/// `wall_pct` is only used by `RandomWalls`.
pub fn generate(kind: MapKind, w: usize, h: usize, seed: u64, wall_pct: usize) -> Grid {
    match kind {
        MapKind::RandomWalls => random_map(w, h, seed, wall_pct),
        MapKind::Rooms => rooms(w, h, seed),
        MapKind::Noise => noise_terrain(w, h, seed),
        MapKind::RoadsOverGrass => roads_over_grass(w, h, seed),
    }
}

/// Recursive division: walls with doors split the map into rooms; a little forest and swamp inside.
pub fn rooms(w: usize, h: usize, seed: u64) -> Grid {
    let mut rng = Rng::new(seed);
    let mut g = Grid::new(w, h, GRASS);
    let mut doors = vec![false; w * h];
    let mut stack = vec![(0usize, 0usize, w, h)];
    while let Some((x0, y0, x1, y1)) = stack.pop() {
        let (rw, rh) = (x1 - x0, y1 - y0);
        if rw < 10 && rh < 10 {
            continue;
        }
        let vertical = if rw >= 10 && rh >= 10 { if rw == rh { rng.chance(0.5) } else { rw > rh } } else { rw >= 10 };
        if vertical {
            let wx = x0 + 4 + rng.below(rw - 8);
            let ndoors = 1 + rh / 14;
            let door_rows: Vec<usize> = (0..ndoors).map(|_| y0 + rng.below(rh)).collect();
            let prev = doors.clone(); // doors of earlier walls only
            for y in y0..y1 {
                // keep a gap next to doors of earlier walls so passages stay open
                let near_door = (y > 0 && prev[(y - 1) * w + wx]) || (y + 1 < h && prev[(y + 1) * w + wx]);
                if door_rows.contains(&y) || near_door {
                    doors[y * w + wx] = true;
                } else {
                    g.set(wx, y, WALL);
                }
            }
            stack.push((x0, y0, wx, y1));
            stack.push((wx + 1, y0, x1, y1));
        } else {
            let wy = y0 + 4 + rng.below(rh - 8);
            let ndoors = 1 + rw / 14;
            let door_cols: Vec<usize> = (0..ndoors).map(|_| x0 + rng.below(rw)).collect();
            let prev = doors.clone();
            for x in x0..x1 {
                let near_door = (x > 0 && prev[wy * w + x - 1]) || (x + 1 < w && prev[wy * w + x + 1]);
                if door_cols.contains(&x) || near_door {
                    doors[wy * w + x] = true;
                } else {
                    g.set(x, wy, WALL);
                }
            }
            stack.push((x0, y0, x1, wy));
            stack.push((x0, wy + 1, x1, y1));
        }
    }
    for i in 0..w * h {
        if g.cells[i] == GRASS {
            let r = rng.below(100);
            g.cells[i] = if r < 8 { FOREST } else if r < 12 { SWAMP } else { GRASS };
        }
    }
    g
}

/// Multi-octave value noise in 0..1.
fn value_noise(w: usize, h: usize, rng: &mut Rng, scales: &[(usize, f32)]) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    let total: f32 = scales.iter().map(|s| s.1).sum();
    for &(scale, weight) in scales {
        let (lw, lh) = (w / scale + 2, h / scale + 2);
        let lat: Vec<f32> = (0..lw * lh).map(|_| rng.f64() as f32).collect();
        for y in 0..h {
            for x in 0..w {
                let (fx, fy) = (x as f32 / scale as f32, y as f32 / scale as f32);
                let (ix, iy) = (fx as usize, fy as usize);
                let sm = |t: f32| t * t * (3.0 - 2.0 * t);
                let (tx, ty) = (sm(fx - ix as f32), sm(fy - iy as f32));
                let v00 = lat[iy * lw + ix];
                let v10 = lat[iy * lw + ix + 1];
                let v01 = lat[(iy + 1) * lw + ix];
                let v11 = lat[(iy + 1) * lw + ix + 1];
                let v = (v00 * (1.0 - tx) + v10 * tx) * (1.0 - ty) + (v01 * (1.0 - tx) + v11 * tx) * ty;
                out[y * w + x] += v * weight / total;
            }
        }
    }
    out
}

/// Smooth terrain: swamp in the lows, grass, forest on the highs, rare wall ridges.
pub fn noise_terrain(w: usize, h: usize, seed: u64) -> Grid {
    let mut rng = Rng::new(seed);
    let v = value_noise(w, h, &mut rng, &[(16, 0.6), (8, 0.3), (4, 0.1)]);
    let mut g = Grid::new(w, h, GRASS);
    for (c, &x) in g.cells.iter_mut().zip(&v) {
        *c = if x < 0.38 { SWAMP } else if x < 0.55 { GRASS } else if x < 0.72 { FOREST } else if x < 0.76 { GRASS } else { WALL };
    }
    g
}

fn draw_line(g: &mut Grid, (x0, y0): (i32, i32), (x1, y1): (i32, i32), t: u16) {
    let (dx, dy) = ((x1 - x0).abs(), -(y1 - y0).abs());
    let (sx, sy) = (if x0 < x1 { 1 } else { -1 }, if y0 < y1 { 1 } else { -1 });
    let (mut x, mut y, mut err) = (x0, y0, dx + dy);
    loop {
        if x >= 0 && y >= 0 && (x as usize) < g.w && (y as usize) < g.h {
            g.set(x as usize, y as usize, t);
        }
        if x == x1 && y == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
}

/// Grass with forest/swamp patches, a few lakes, and long roads that cross the whole map
/// (roads win over lakes, so they act as bridges).
pub fn roads_over_grass(w: usize, h: usize, seed: u64) -> Grid {
    let mut rng = Rng::new(seed);
    let mut g = Grid::new(w, h, GRASS);
    let blob = |g: &mut Grid, rng: &mut Rng, t: u16, r_lo: usize, r_hi: usize| {
        let (cx, cy) = (rng.below(w) as i32, rng.below(h) as i32);
        let r = (r_lo + rng.below(r_hi - r_lo + 1)) as i32;
        for y in (cy - r).max(0)..(cy + r + 1).min(h as i32) {
            for x in (cx - r).max(0)..(cx + r + 1).min(w as i32) {
                if (x - cx).pow(2) + (y - cy).pow(2) <= r * r {
                    g.set(x as usize, y as usize, t);
                }
            }
        }
    };
    for _ in 0..(w * h / 500).max(2) {
        let t = if rng.chance(0.65) { FOREST } else { SWAMP };
        blob(&mut g, &mut rng, t, 3, 8);
    }
    for _ in 0..(w * h / 3000).max(1) {
        blob(&mut g, &mut rng, WALL, 3, 6);
    }
    let roads = ((w + h) / 40).max(3);
    for i in 0..roads {
        let horizontal = i % 2 == 0;
        let n_way = 2 + rng.below(3);
        let mut pts = Vec::new();
        for k in 0..=n_way + 1 {
            let f = k as f64 / (n_way + 1) as f64;
            let (along, across) = if horizontal { (f * (w - 1) as f64, rng.below(h) as f64) } else { (f * (h - 1) as f64, rng.below(w) as f64) };
            pts.push(if horizontal { (along as i32, across as i32) } else { (across as i32, along as i32) });
        }
        for p in pts.windows(2) {
            draw_line(&mut g, p[0], p[1], ROAD);
        }
    }
    g
}
