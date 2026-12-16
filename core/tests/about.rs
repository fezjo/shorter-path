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
