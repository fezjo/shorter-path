//! `osm-import [--config cities.toml] (--all | <city>...)`: build `.sprn` road graphs from extracts.
use osm_import::*;
use std::time::Instant;

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut config_path = "cities.toml".to_string();
    if let Some(i) = args.iter().position(|a| a == "--config") {
        config_path = args.get(i + 1).cloned().unwrap_or(config_path);
        args.drain(i..(i + 2).min(args.len()));
    }
    let all = args.iter().any(|a| a == "--all");
    let names: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    let cfg = match load_config(&config_path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    if !all && names.is_empty() {
        eprintln!("usage: osm-import [--config cities.toml] (--all | <city>...)\ncities: {}", cfg.city.iter().map(|c| c.name.as_str()).collect::<Vec<_>>().join(", "));
        std::process::exit(2);
    }
    let cache = cache_dir();
    std::fs::create_dir_all(cache.join("graphs")).expect("cannot create cache dir");
    let mut failed = false;
    for c in &cfg.city {
        if !all && !names.iter().any(|n| n.eq_ignore_ascii_case(&c.name)) {
            continue;
        }
        let src = cache.join(&c.source);
        if !src.exists() {
            let msg = format!("{}: extract {} not found in {}; download it from {}", c.name, c.source, cache.display(), c.url);
            if all {
                eprintln!("skipping {msg}");
                continue;
            }
            eprintln!("{msg}");
            failed = true;
            continue;
        }
        let t0 = Instant::now();
        eprintln!("importing {} from {}", c.name, src.display());
        match import_pbf(src.to_str().unwrap(), &c.name, c.bbox(), &ImportOptions::default(), |m| eprintln!("  {m}")) {
            Ok(g) => {
                let out = graph_path(&c.name);
                let mut f = std::io::BufWriter::new(std::fs::File::create(&out).expect("cannot write output"));
                g.save(&mut f).expect("write failed");
                use spcore::graph::Graph;
                eprintln!(
                    "  {}: {} vertices, {} edges, {} segments, vmax {:.0} km/h -> {} ({:.1} s)",
                    c.name,
                    g.graph.num_vertices(),
                    g.graph.num_edges(),
                    g.num_geoms(),
                    g.vmax_mps * 3.6,
                    out.display(),
                    t0.elapsed().as_secs_f64()
                );
            }
            Err(e) => {
                eprintln!("{}: import failed: {e}", c.name);
                failed = true;
            }
        }
    }
    if failed {
        std::process::exit(1);
    }
}
