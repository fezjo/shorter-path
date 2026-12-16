//! A short explanation of the idea behind each algorithm, for tooltips and documentation.
//!
//! [`ABOUT`] lists every algorithm once; [`lookup`] finds the entry for a label as the GUI shows it
//! ("ALT16", "A* (geographic)", "JPS (uniform)", ...).

pub struct About {
    /// The name used in the UI.
    pub name: &'static str,
    /// Lower-case label prefixes that refer to this algorithm; the longest matching prefix wins.
    pub aliases: &'static [&'static str],
    /// One paragraph: the idea, what it costs, when it pays off.
    pub idea: &'static str,
}

pub const ABOUT: &[About] = &[
    About {
        name: "Dijkstra",
        aliases: &["dijkstra"],
        idea: "Settles vertices in order of distance from the start, using a priority queue. Every vertex \
               closer than the goal gets expanded, so the search grows as a disc (or a blob shaped by the \
               costs) around the start. Needs no preprocessing and no heuristic; it is the baseline everything \
               else is measured against.",
    },
    About {
        name: "A*",
        aliases: &["a*", "astar", "a* rerun", "a* from scratch"],
        idea: "Dijkstra ordered by g + h instead of g, where h is a lower bound on the remaining distance \
               (here the straight-line or octile distance times the cheapest cost per unit). The search leans \
               towards the goal and skips vertices that cannot be on a shorter route. With an admissible, \
               consistent h the answer stays exact; multiplying h by a weight > 1 expands fewer vertices but \
               the route can be longer by up to that factor.",
    },
    About {
        name: "Bidirectional Dijkstra",
        aliases: &["bidirectional", "bidir"],
        idea: "Runs Dijkstra forward from the start and backward from the goal at the same time and keeps \
               the best route seen where the two searches touch. It can stop once the two queue minima add up \
               to at least that best route. Two discs of half the radius cover roughly half the area of one big \
               disc, and the same idea is what makes the CH query work.",
    },
    About {
        name: "ALT",
        aliases: &["alt"],
        idea: "A* with landmarks and the triangle inequality. Precompute exact distances from and to a few \
               landmark vertices placed on the edge of the map; then for any vertex v, d(v, goal) >= \
               |d(L, goal) - d(L, v)| for every landmark L, and the best of these is a much tighter heuristic \
               than straight-line distance. Costs memory per landmark per vertex. Stays exact when edge costs \
               rise, but a cost that drops can make the bound too high and the answer wrong until recomputed.",
    },
    About {
        name: "Contraction Hierarchies",
        aliases: &["ch", "contraction hierarchies"],
        idea: "Preprocessing ranks the vertices by importance and removes them one by one, from least to most \
               important, adding a shortcut edge whenever a removed vertex was the only shortest connection \
               between two of its neighbours. A query is a bidirectional Dijkstra that only follows edges to \
               more important vertices, so it climbs to the important part of the graph and meets in the \
               middle after a few hundred vertices even on a country. Any change to edge costs invalidates \
               the shortcuts.",
    },
    About {
        name: "CH buckets",
        aliases: &["ch buckets", "buckets"],
        idea: "Many-to-many distances with a contraction hierarchy. Run the backward upward search from each \
               target once and leave (target, distance) in a bucket at every vertex it reaches; then the \
               forward upward search from each source scans those buckets. A k x k table costs 2k small \
               searches instead of k^2 queries.",
    },
    About {
        name: "PHAST",
        aliases: &["phast", "phast / rphast", "isochrones"],
        idea: "One-to-all distances with a contraction hierarchy. An upward search from the source finds \
               distances to the important vertices, then a single linear sweep over all vertices from most to \
               least important relaxes the downward edges. The sweep has no priority queue and reads memory in \
               order, so it beats Dijkstra on the same task by an order of magnitude.",
    },
    About {
        name: "RPHAST",
        aliases: &["rphast"],
        idea: "PHAST restricted to a set of targets: first collect only the vertices whose downward edges can \
               lead to a target, then sweep just that subset. Selecting the subset is paid once per target \
               set, after which each source costs a tiny sweep; good for distance tables.",
    },
    About {
        name: "Hub labels",
        aliases: &["hub labels", "hub", "pruned landmark labeling"],
        idea: "Store at every vertex a list of hubs with their distances, chosen so that for any two vertices \
               some shortest route passes through a hub both lists share. A query only merges two sorted \
               lists, which takes microseconds. Labels are built by pruned Dijkstra searches from vertices in \
               order of importance (here CH order), skipping anything the existing labels already explain; \
               the price is memory.",
    },
    About {
        name: "D* Lite",
        aliases: &["d* lite", "dstar"],
        idea: "Search for a robot that moves and discovers changes on the way. It searches backward from the \
               goal and keeps the result: g holds the old distance and rhs a one-step lookahead, and a vertex \
               whose two values disagree is put back in the queue. After an edit only the vertices whose \
               distance really changed are re-expanded, and the robot's moving start is handled by a key \
               offset instead of a rebuild. Local changes are cheap; a change that reroutes everything costs \
               about as much as a new A*.",
    },
    About {
        name: "LPA*",
        aliases: &["lpa*", "lpa"],
        idea: "Lifelong Planning A*, the incremental core of D* Lite with a fixed start. It keeps g and rhs \
               (a one-step lookahead) for every vertex it touched; an edge change only marks its endpoint \
               inconsistent, and the next search repairs exactly the vertices whose distance changed, ordered \
               by an A*-style key, instead of starting over.",
    },
    About {
        name: "Customizable CH",
        aliases: &["customizable ch", "cch"],
        idea: "Contraction hierarchies split into a part that depends only on the graph's shape and a part that \
               depends on the costs. The order comes from nested dissection (cut the graph with small \
               separators, contract the separators last), and the shortcut structure is built once. When costs \
               change, only the customization runs: a bottom-up pass that computes the shortcut weights, in \
               milliseconds rather than the seconds a CH rebuild takes.",
    },
    About {
        name: "Ramalingam-Reps",
        aliases: &["ramalingam-reps", "r-r", "rr"],
        idea: "Keeps the distances from one source to all vertices up to date as edges change. An increase \
               first finds the vertices that lost their only shortest route, then fixes them with a small \
               Dijkstra seeded from their unaffected neighbours; a decrease runs Dijkstra from the improved \
               edge. The work is proportional to the vertices whose distance actually changed.",
    },
    About {
        name: "ARA*",
        aliases: &["ara*", "ara"],
        idea: "Anytime Repairing A*: run weighted A* with a large weight to get some route quickly, then lower \
               the weight step by step down to 1, reusing the previous search instead of restarting. Every \
               intermediate route comes with a proven bound on how far it can be from optimal, so you can stop \
               whenever time runs out.",
    },
    About {
        name: "Adaptive A*",
        aliases: &["adaptive a*", "adaptive"],
        idea: "For repeated searches to the same goal. After a search, every expanded vertex v learns the \
               better heuristic h(v) = g(goal) - g(v), which is still a lower bound. The next search, after \
               walls were added or the start moved, uses the learned values and expands fewer vertices. If a \
               cost drops the learned values may overestimate and must be thrown away.",
    },
    About {
        name: "HPA*",
        aliases: &["hpa*", "hpa"],
        idea: "Hierarchical path-finding: cut the grid into square clusters, place transition nodes on the \
               cluster borders and precompute the distances between them inside each cluster. A query \
               connects start and goal to their cluster's border, searches the small abstract graph and expands \
               the result back to cells. Fast and edits only recompute the affected clusters, but the route is \
               slightly longer than optimal.",
    },
    About {
        name: "Jump Point Search",
        aliases: &["jps", "jump point search"],
        idea: "A* for grids where every passable cell costs the same. Many routes of equal length are just \
               reorderings of the same moves, so JPS keeps going straight and only stops at jump points: cells \
               next to an obstacle where a turn could be necessary. The queue holds only those, often a tiny \
               fraction of what A* expands, with the same exact answer.",
    },
    About {
        name: "Even-Shiloach tree",
        aliases: &["even-shiloach", "es"],
        idea: "Maintains BFS levels (distances in steps) from one source while edges are deleted, for graphs \
               with unit costs. A vertex that loses its last neighbour on the level above drops one level, which \
               can make its children drop too; levels only ever grow, so the total work over all deletions is \
               bounded. Painting a wall shows the cascade of level changes.",
    },
];

/// The explanation for a label as the GUI shows it, or None.
pub fn lookup(label: &str) -> Option<&'static About> {
    // "100 CH point-to-point queries" -> "ch point-to-point queries"
    let l = label.trim().to_lowercase();
    let l = l.trim_start_matches(|c: char| c.is_ascii_digit() || c == ' ');
    let mut best: Option<(&About, usize)> = None;
    for a in ABOUT {
        for &alias in a.aliases {
            let matches = l.starts_with(alias)
                && l[alias.len()..].chars().next().is_none_or(|c| !c.is_alphabetic() && c != '*');
            if matches && best.is_none_or(|(_, n)| alias.len() > n) {
                best = Some((a, alias.len()));
            }
        }
    }
    best.map(|(a, _)| a)
}

/// `lookup(label)`'s idea, or None.
pub fn idea(label: &str) -> Option<&'static str> {
    lookup(label).map(|a| a.idea)
}
