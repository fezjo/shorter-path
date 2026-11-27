//! Plain-text map format.
//!
//! ```text
//! shortest-path-map 1
//! size 96 64
//! start 12 32
//! goal 83 32
//! corner_cutting 0
//! palette =:50 .:100 f:200 ~:400 #:wall
//! <one line per row, one character per cell>
//! ```
//! The palette line maps characters to terrain costs in hundredths (`wall` = impassable).
//! Costs below `T_MIN` are rejected, since the heuristics assume `T_MIN` is the minimum.
use crate::grid::*;

pub struct MapFile {
    pub grid: Grid,
    pub start: u32,
    pub goal: u32,
}

const DEFAULT_CHARS: [(char, u16); 5] = [('=', ROAD), ('.', GRASS), ('f', FOREST), ('~', SWAMP), ('#', WALL)];

pub fn save(grid: &Grid, start: u32, goal: u32) -> String {
    let (sx, sy) = grid.xy(start);
    let (gx, gy) = grid.xy(goal);
    let mut s = String::new();
    s.push_str("shortest-path-map 1\n");
    s.push_str(&format!("size {} {}\nstart {sx} {sy}\ngoal {gx} {gy}\n", grid.w, grid.h));
    s.push_str(&format!("corner_cutting {}\n", grid.corner_cutting as u8));
    s.push_str("palette");
    for (c, t) in DEFAULT_CHARS {
        if t == WALL {
            s.push_str(&format!(" {c}:wall"));
        } else {
            s.push_str(&format!(" {c}:{t}"));
        }
    }
    s.push('\n');
    for y in 0..grid.h {
        for x in 0..grid.w {
            let t = grid.cells[y * grid.w + x];
            s.push(DEFAULT_CHARS.iter().find(|d| d.1 == t).map_or('?', |d| d.0));
        }
        s.push('\n');
    }
    s
}

pub fn load(text: &str) -> Result<MapFile, String> {
    let mut lines = text.lines();
    if lines.next().map(str::trim) != Some("shortest-path-map 1") {
        return Err("not a shortest-path-map v1 file".into());
    }
    let (mut size, mut start, mut goal, mut cc) = (None, None, None, false);
    let mut palette: Vec<(char, u16)> = Vec::new();
    let mut rows: Vec<&str> = Vec::new();
    for line in lines {
        let mut it = line.split_whitespace();
        match it.next() {
            Some("size") if rows.is_empty() => {
                let v: Vec<usize> = it.filter_map(|x| x.parse().ok()).collect();
                if v.len() != 2 {
                    return Err("bad size line".into());
                }
                size = Some((v[0], v[1]));
            }
            Some(k @ ("start" | "goal")) if rows.is_empty() => {
                let v: Vec<usize> = it.filter_map(|x| x.parse().ok()).collect();
                if v.len() != 2 {
                    return Err(format!("bad {k} line"));
                }
                if k == "start" {
                    start = Some((v[0], v[1]));
                } else {
                    goal = Some((v[0], v[1]));
                }
            }
            Some("corner_cutting") if rows.is_empty() => cc = it.next() == Some("1"),
            Some("palette") if rows.is_empty() => {
                for tok in it {
                    let mut ch = tok.chars();
                    let c = ch.next().ok_or("empty palette entry")?;
                    if ch.next() != Some(':') {
                        return Err(format!("bad palette entry `{tok}`"));
                    }
                    let rest: String = ch.collect();
                    let cost = if rest == "wall" { WALL } else { rest.parse::<u16>().map_err(|_| format!("bad cost in `{tok}`"))? };
                    if cost != WALL && (cost as u64) < T_MIN {
                        return Err(format!("terrain cost {cost} is below the minimum {T_MIN}"));
                    }
                    palette.push((c, cost));
                }
            }
            _ => rows.push(line),
        }
    }
    let (w, h) = size.ok_or("missing size")?;
    if w == 0 || h == 0 || w * h > 4096 * 4096 {
        return Err("unreasonable size".into());
    }
    if palette.is_empty() {
        palette = DEFAULT_CHARS.to_vec();
    }
    if rows.len() < h {
        return Err(format!("expected {h} rows, found {}", rows.len()));
    }
    let mut grid = Grid::new(w, h, GRASS);
    grid.corner_cutting = cc;
    for (y, row) in rows.iter().take(h).enumerate() {
        let chars: Vec<char> = row.chars().collect();
        if chars.len() != w {
            return Err(format!("row {y} has {} cells, expected {w}", chars.len()));
        }
        for (x, c) in chars.into_iter().enumerate() {
            let t = palette.iter().find(|p| p.0 == c).ok_or(format!("unknown character `{c}` in row {y}"))?.1;
            grid.set(x, y, t);
        }
    }
    let inside = |p: (usize, usize)| p.0 < w && p.1 < h;
    let (s, g) = (start.ok_or("missing start")?, goal.ok_or("missing goal")?);
    if !inside(s) || !inside(g) {
        return Err("start or goal outside the map".into());
    }
    Ok(MapFile { start: grid.id(s.0, s.1), goal: grid.id(g.0, g.1), grid })
}
