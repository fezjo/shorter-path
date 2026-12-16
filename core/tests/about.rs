use spcore::about::{lookup, ABOUT};

/// Every label the GUI shows for an algorithm resolves to the right explanation.
#[test]
fn gui_labels_resolve() {
    let cases = [
        ("Dijkstra", "Dijkstra"),
        ("Dijkstra from each of 10 sources", "Dijkstra"),
        ("Bidirectional", "Bidirectional Dijkstra"),
        ("bidirectional", "Bidirectional Dijkstra"),
        ("A*", "A*"),
        ("A* (geographic)", "A*"),
        ("A* rerun", "A*"),
        ("ALT", "ALT"),
        ("ALT16", "ALT"),
        ("CH", "Contraction Hierarchies"),
        ("CH buckets", "CH buckets"),
        ("100 CH point-to-point queries (search time only)", "Contraction Hierarchies"),
        ("ARA*", "ARA*"),
        ("Adaptive A*", "Adaptive A*"),
        ("PHAST / RPHAST", "PHAST"),
        ("RPHAST (selection 5 us, 3 of 9 vertices)", "RPHAST"),
        ("Hub labels", "Hub labels"),
        ("HPA*", "HPA*"),
        ("JPS (uniform)", "Jump Point Search"),
        ("Even-Shiloach (uniform)", "Even-Shiloach tree"),
        ("Customizable CH", "Customizable CH"),
        ("CCH", "Customizable CH"),
        ("Ramalingam-Reps (all cells)", "Ramalingam-Reps"),
        ("R-R", "Ramalingam-Reps"),
        ("LPA*", "LPA*"),
        ("D* Lite", "D* Lite"),
        ("D* Lite (vehicle)", "D* Lite"),
    ];
    for (label, want) in cases {
        assert_eq!(lookup(label).map(|a| a.name), Some(want), "{label}");
    }
    for label in ["graph", "expanded", "event", "Chart", "estimate"] {
        assert!(lookup(label).is_none(), "{label}");
    }
}

#[test]
fn names_unique_and_texts_present() {
    for (i, a) in ABOUT.iter().enumerate() {
        assert!(a.idea.len() > 100, "{}", a.name);
        assert!(ABOUT[i + 1..].iter().all(|b| b.name != a.name), "{}", a.name);
    }
}

/// docs/GUIDE.md, section "Algorithms", has exactly these paragraphs in this order.
#[test]
fn guide_matches() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../docs/GUIDE.md");
    let guide = std::fs::read_to_string(path).unwrap();
    let start = guide.find("## Algorithms\n").expect("guide has an Algorithms section");
    let section = &guide[start..];
    let section = &section[..section[3..].find("\n## ").map_or(section.len(), |i| i + 3)];
    let mut want = String::new();
    for a in ABOUT {
        want += &format!("### {}\n\n{}\n\n", a.name, a.idea);
    }
    let got = &section[section.find("### ").unwrap()..];
    assert_eq!(got.trim_end(), want.trim_end(), "regenerate the Algorithms section of docs/GUIDE.md from core/src/about.rs");
}
