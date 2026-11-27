//! Headless scaling run: `bench_scaling [queries]` measures every imported graph and writes the
//! same cache the GUI's Scaling tab reads (`<cache>/scaling.tsv`).
use spcore::graph::Graph;
use spcore::roadnet::{available_graphs, load_graph};
use spcore::scaling::{measure, save, ALGO_NAMES};

fn main() {
    let queries: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(300);
    let mut rows = Vec::new();
    for name in available_graphs() {
        let Ok(rg) = load_graph(&name) else { continue };
        eprintln!("{name}: {} vertices ...", rg.graph.num_vertices());
        rows.push(measure(&name, &rg, queries, 1, |_| {}));
    }
    rows.sort_by_key(|r| r.vertices);
    for r in &rows {
        println!("{:<11} {:>7} v {:>7} e", r.name, r.vertices, r.edges);
        for (i, a) in ALGO_NAMES.iter().enumerate() {
            println!("   {a:<16} expanded {:>9.0}  {:>9.0} us", r.expanded[i], r.us[i]);
        }
        println!("   ALT {:.0} ms / {:.1} MB, CH {:.0} ms / {:.1} MB", r.alt_ms, r.alt_mb, r.ch_ms, r.ch_mb);
    }
    if let Err(e) = save(&rows) {
        eprintln!("cannot save: {e}");
    }
}
