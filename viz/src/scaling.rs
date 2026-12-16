//! Scaling view (demo 2): the same random queries on every imported city and country, one table and
//! a log-scale chart of average `expanded` per algorithm. Runs as a background job, cached on disk.
use crate::roads::{fmt_us, Job};
use eframe::egui::{self, Color32, Pos2, Rect, Stroke, Vec2};
use spcore::roadnet::{available_graphs, load_graph};
use spcore::scaling::{load, measure, save, ScalingRow, ALGO_NAMES};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

const COLOURS: [[u8; 3]; 5] = [[60, 120, 255], [60, 200, 90], [255, 140, 30], [220, 70, 200], [240, 60, 60]];

pub struct ScalingPanel {
    rows: Vec<ScalingRow>,
    queries: usize,
    job: Option<Job<Vec<ScalingRow>>>,
    msg: String,
}

impl ScalingPanel {
    pub fn new() -> Self {
        ScalingPanel { rows: load(), queries: 300, job: None, msg: String::new() }
    }

    fn start(&mut self) {
        let names = available_graphs();
        let queries = self.queries;
        let progress = Arc::new(AtomicUsize::new(0));
        let pr = progress.clone();
        let total = names.len() * queries;
        let handle = std::thread::spawn(move || {
            let mut rows = Vec::new();
            for (i, name) in names.iter().enumerate() {
                let Ok(rg) = load_graph(name) else { continue };
                rows.push(measure(name, &rg, queries, 1, |d| pr.store(i * queries + d, Ordering::Relaxed)));
            }
            rows.sort_by_key(|r| r.vertices);
            let _ = save(&rows);
            rows
        });
        self.job = Some(Job { handle, progress, total: total.max(1) });
    }

    pub fn start_demo(&mut self, queries: usize) {
        self.queries = queries;
        self.start();
    }

    pub fn tick(&mut self, ctx: &egui::Context) {
        if self.job.as_ref().is_some_and(|j| j.handle.is_finished()) {
            match self.job.take().unwrap().handle.join() {
                Ok(rows) => {
                    self.msg = format!("measured {} graphs", rows.len());
                    self.rows = rows;
                }
                Err(_) => self.msg = "measurement failed (algorithms disagreed?)".into(),
            }
        }
        if self.job.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(200));
        }
    }

    pub fn side(&mut self, ui: &mut egui::Ui) {
        ui.strong("Scaling across cities");
        ui.label("Same random queries, every imported graph. Dijkstra's work grows with the graph; CH's search space barely does.");
        ui.add(egui::Slider::new(&mut self.queries, 20..=2000).logarithmic(true).text("queries per graph"));
        ui.horizontal(|ui| {
            if ui.add_enabled(self.job.is_none(), egui::Button::new("Run for all cities")).on_hover_text("builds ALT and CH for every graph (Slovakia: seconds); results are cached").clicked() {
                self.start();
            }
            if let Some(j) = &self.job {
                let d = j.progress.load(Ordering::Relaxed);
                ui.add(egui::ProgressBar::new(d as f32 / j.total as f32).text(format!("{d} / {}", j.total)));
            }
        });
        ui.label(&self.msg);
        if self.rows.is_empty() {
            ui.label("No results yet.");
            return;
        }
        chart(ui, &self.rows);
        egui::Grid::new("scale_tbl").striped(true).show(ui, |ui| {
            for h in ["graph", "vertices", "edges", "queries"] {
                ui.strong(h);
            }
            ui.end_row();
            for r in &self.rows {
                ui.label(&r.name);
                ui.monospace(r.vertices.to_string());
                ui.monospace(r.edges.to_string());
                ui.monospace(r.queries.to_string());
                ui.end_row();
            }
        });
        ui.label("Average expanded vertices per query:");
        table(ui, "scale_exp", &self.rows, |r, i| fmt_f(r.expanded[i]));
        ui.label("Average query time:");
        table(ui, "scale_us", &self.rows, |r, i| if r.us[i].is_nan() { "skipped".into() } else { fmt_us(r.us[i] as u64) });
        ui.label("Preprocessing (time, memory):");
        egui::Grid::new("scale_pre").striped(true).show(ui, |ui| {
            for h in ["graph", "ALT16", "CH"] {
                ui.strong(h);
            }
            ui.end_row();
            for r in &self.rows {
                ui.label(&r.name);
                ui.monospace(format!("{:.0} ms, {:.0} MB", r.alt_ms, r.alt_mb));
                ui.monospace(if r.ch_ms.is_nan() { format!("skipped: too large ({} vertices)", r.vertices) } else { format!("{:.0} ms, {:.1} MB", r.ch_ms, r.ch_mb) });
                ui.end_row();
            }
        });
    }
}

fn fmt_f(x: f64) -> String {
    if x.is_nan() { "skipped".into() } else { format!("{x:.0}") }
}

fn table(ui: &mut egui::Ui, id: &str, rows: &[ScalingRow], cell: impl Fn(&ScalingRow, usize) -> String) {
    egui::Grid::new(id).striped(true).show(ui, |ui| {
        ui.strong("graph");
        for (i, n) in ALGO_NAMES.iter().enumerate() {
            crate::explain(ui.colored_label(Color32::from_rgb(COLOURS[i][0], COLOURS[i][1], COLOURS[i][2]), *n), n);
        }
        ui.end_row();
        for r in rows {
            ui.label(&r.name);
            for i in 0..5 {
                ui.monospace(cell(r, i));
            }
            ui.end_row();
        }
    });
}

/// Grouped bars, one group per graph (sorted by size), log10 axis of average expanded vertices.
fn chart(ui: &mut egui::Ui, rows: &[ScalingRow]) {
    let (resp, p) = ui.allocate_painter(Vec2::new(ui.available_width().min(520.0), 240.0), egui::Sense::hover());
    let r = resp.rect;
    p.rect_filled(r, 4.0, Color32::from_gray(30));
    let plot = Rect::from_min_max(r.min + Vec2::new(34.0, 8.0), r.max - Vec2::new(8.0, 36.0));
    let max = rows.iter().flat_map(|r| r.expanded).filter(|x| x.is_finite()).fold(10.0f64, f64::max);
    let top = max.log10().ceil().max(2.0);
    let y = |v: f64| plot.bottom() - (v.max(1.0).log10() / top) as f32 * plot.height();
    for e in 0..=top as i32 {
        let yy = y(10f64.powi(e));
        p.line_segment([Pos2::new(plot.left(), yy), Pos2::new(plot.right(), yy)], Stroke::new(1.0, Color32::from_gray(60)));
        p.text(Pos2::new(plot.left() - 4.0, yy), egui::Align2::RIGHT_CENTER, format!("1e{e}"), egui::FontId::proportional(10.0), Color32::from_gray(180));
    }
    let gw = plot.width() / rows.len() as f32;
    for (g, row) in rows.iter().enumerate() {
        let x0 = plot.left() + g as f32 * gw + gw * 0.1;
        let bw = gw * 0.8 / 5.0;
        for (i, (&v, c)) in row.expanded.iter().zip(COLOURS.iter()).enumerate() {
            if !v.is_finite() {
                continue;
            }
            let bar = Rect::from_min_max(Pos2::new(x0 + i as f32 * bw, y(v)), Pos2::new(x0 + (i + 1) as f32 * bw - 1.0, plot.bottom()));
            p.rect_filled(bar, 0.0, Color32::from_rgb(c[0], c[1], c[2]));
        }
        p.text(Pos2::new(plot.left() + (g as f32 + 0.5) * gw, plot.bottom() + 4.0), egui::Align2::CENTER_TOP, format!("{}\n{}k v", row.name, row.vertices / 1000), egui::FontId::proportional(11.0), Color32::from_gray(210));
    }
}
