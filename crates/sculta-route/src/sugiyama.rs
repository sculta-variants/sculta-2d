//! Deterministic Sugiyama layered graph layout seeder.
//!
//! Assigns dense `(rank, order_in_rank)` coordinates to a directed graph via:
//! 1. Deterministic DFS back-edge reversal in sorted node-ID order.
//! 2. Longest-path topological layering with source span tightening.
//! 3. Virtual dummy node insertion for multi-rank edges.
//! 4. Alternating downward/upward barycenter crossing-reduction sweeps with
//!    adjacent-exchange micro-polish, keeping the lowest-crossing layout.

use std::collections::{BTreeMap, BTreeSet};

use crate::SugiyamaSeeder;

/// Deterministic Sugiyama hierarchical rank and within-rank order seeder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayeredSugiyamaSeeder {
    /// Maximum number of alternating downward/upward barycenter sweeps.
    pub max_sweeps: usize,
}

impl Default for LayeredSugiyamaSeeder {
    fn default() -> Self {
        Self { max_sweeps: 8 }
    }
}

impl LayeredSugiyamaSeeder {
    /// Assigns dense `(rank, order_in_rank)` coordinates for `node_ids` given directed
    /// `(source, target)` edges.
    ///
    /// - Empty inputs return an empty map.
    /// - Self-loops and edges referencing unknown node IDs are ignored.
    /// - Parallel duplicate edges are aggregated cleanly.
    /// - Cycles are broken deterministically via DFS back-edge reversal in sorted node-ID order.
    /// - Output is independent of input node and edge ordering.
    #[must_use]
    pub fn assign_layers(
        &self,
        node_ids: &[String],
        edges: &[(String, String)],
    ) -> BTreeMap<String, (usize, usize)> {
        // 1. Canonicalize unique node IDs in sorted lexicographical order.
        let unique_nodes: BTreeSet<&str> = node_ids.iter().map(String::as_str).collect();
        let nodes: Vec<&str> = unique_nodes.into_iter().collect();
        let n = nodes.len();
        if n == 0 {
            return BTreeMap::new();
        }
        if n == 1 {
            let mut single = BTreeMap::new();
            single.insert(nodes[0].to_owned(), (0, 0));
            return single;
        }

        let id_to_idx: BTreeMap<&str, usize> = nodes
            .iter()
            .enumerate()
            .map(|(idx, &id)| (id, idx))
            .collect();

        // 2. Deduplicate and weight directed edges (ignoring unknown endpoints and self-loops).
        let mut raw_edges: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        for (src, dst) in edges {
            if let (Some(&u), Some(&v)) = (id_to_idx.get(src.as_str()), id_to_idx.get(dst.as_str()))
                && u != v
            {
                let entry = raw_edges.entry((u, v)).or_insert(0);
                *entry = entry.saturating_add(1);
            }
        }

        // 3. Cycle breaking via iterative DFS back-edge reversal in sorted node-ID order.
        let dag_edges = break_cycles_dfs(n, &raw_edges);

        // 4. Longest-path topological layering + source span tightening.
        let ranks = assign_tight_ranks(n, &dag_edges);
        let max_rank = ranks.iter().copied().max().unwrap_or(0);

        if max_rank == 0 {
            return nodes
                .into_iter()
                .enumerate()
                .map(|(order, id)| (id.to_owned(), (0, order)))
                .collect();
        }

        // 5. Insert virtual dummy nodes for edges spanning > 1 rank.
        let layered = build_layered_graph(n, &ranks, &dag_edges, max_rank);

        // 6. Alternating downward/upward barycenter crossing reduction.
        let best_layers = reduce_crossings(&layered, self.max_sweeps);

        // 7. Strip dummy nodes and compact per-rank order indices to dense `0..k`.
        let mut result = BTreeMap::new();
        for (rank, layer) in best_layers.into_iter().enumerate() {
            let mut order = 0usize;
            for node_idx in layer {
                if node_idx < n {
                    result.insert(nodes[node_idx].to_owned(), (rank, order));
                    order += 1;
                }
            }
        }
        result
    }
}

impl SugiyamaSeeder for LayeredSugiyamaSeeder {
    fn assign_ranks(
        &self,
        node_ids: &[String],
        edges: &[(String, String)],
    ) -> BTreeMap<String, usize> {
        self.assign_layers(node_ids, edges)
            .into_iter()
            .map(|(id, (rank, _order))| (id, rank))
            .collect()
    }

    fn assign_layers(
        &self,
        node_ids: &[String],
        edges: &[(String, String)],
    ) -> BTreeMap<String, (usize, usize)> {
        LayeredSugiyamaSeeder::assign_layers(self, node_ids, edges)
    }
}

/// Reverses DFS back-edges deterministically starting from nodes in ascending index order.
///
/// Reversing all DFS back-edges ensures every resulting edge strictly decreases DFS finish
/// time, guaranteeing a valid DAG even in the presence of arbitrary overlapping cycles.
fn break_cycles_dfs(
    n: usize,
    raw_edges: &BTreeMap<(usize, usize), usize>,
) -> BTreeMap<(usize, usize), usize> {
    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    for (&(u, v), &w) in raw_edges {
        adj[u].push((v, w));
    }

    // 0 = unvisited, 1 = on current DFS stack, 2 = finished
    let mut state = vec![0u8; n];
    let mut dag_edges: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut stack: Vec<(usize, usize)> = Vec::new();

    for start in 0..n {
        if state[start] != 0 {
            continue;
        }
        state[start] = 1;
        stack.push((start, 0));

        while let Some((u, edge_pos)) = stack.last_mut() {
            let u_idx = *u;
            if *edge_pos < adj[u_idx].len() {
                let (v, w) = adj[u_idx][*edge_pos];
                *edge_pos += 1;
                match state[v] {
                    0 => {
                        let entry = dag_edges.entry((u_idx, v)).or_insert(0);
                        *entry = entry.saturating_add(w);
                        state[v] = 1;
                        stack.push((v, 0));
                    }
                    1 => {
                        // Back-edge: reverse `(u_idx, v)` to `(v, u_idx)`.
                        let entry = dag_edges.entry((v, u_idx)).or_insert(0);
                        *entry = entry.saturating_add(w);
                    }
                    _ => {
                        // Forward or cross edge: already strictly decreasing finish time.
                        let entry = dag_edges.entry((u_idx, v)).or_insert(0);
                        *entry = entry.saturating_add(w);
                    }
                }
            } else {
                state[u_idx] = 2;
                stack.pop();
            }
        }
    }

    dag_edges
}

/// Computes longest-path topological ranks and tightens source nodes toward their earliest
/// successor while strictly preserving `rank[u] < rank[v]` on every DAG edge.
fn assign_tight_ranks(n: usize, dag_edges: &BTreeMap<(usize, usize), usize>) -> Vec<usize> {
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut in_degree = vec![0usize; n];

    for &(u, v) in dag_edges.keys() {
        succs[u].push(v);
        in_degree[v] += 1;
    }

    let orig_in_degree = in_degree.clone();

    // Kahn's topological sort with deterministic BTreeSet queue.
    let mut ready: BTreeSet<usize> = BTreeSet::new();
    for (u, &deg) in in_degree.iter().enumerate() {
        if deg == 0 {
            ready.insert(u);
        }
    }

    let mut topo = Vec::with_capacity(n);
    while let Some(u) = ready.pop_first() {
        topo.push(u);
        for &v in &succs[u] {
            in_degree[v] = in_degree[v].saturating_sub(1);
            if in_degree[v] == 0 {
                ready.insert(v);
            }
        }
    }

    // Longest-path layering.
    let mut ranks = vec![0usize; n];
    for &u in &topo {
        let next_rank = ranks[u] + 1;
        for &v in &succs[u] {
            if ranks[v] < next_rank {
                ranks[v] = next_rank;
            }
        }
    }

    // Source tightening: push source nodes (no predecessors) down toward `min(rank[succ]) - 1`.
    for u in 0..n {
        if orig_in_degree[u] == 0
            && let Some(min_succ_rank) = succs[u].iter().map(|&v| ranks[v]).min()
        {
            ranks[u] = min_succ_rank.saturating_sub(1);
        }
    }

    // Normalize so minimum rank is 0.
    let min_rank = ranks.iter().copied().min().unwrap_or(0);
    if min_rank > 0 {
        for r in &mut ranks {
            *r -= min_rank;
        }
    }

    ranks
}

struct LayeredGraph {
    total_nodes: usize,
    layers: Vec<Vec<usize>>,
    /// Adjacent downward edges `u -> (v, weight)` where `rank[v] == rank[u] + 1`.
    down: Vec<Vec<(usize, usize)>>,
    /// Adjacent upward edges `v -> (u, weight)` where `rank[u] == rank[v] - 1`.
    up: Vec<Vec<(usize, usize)>>,
}

/// Inserts virtual dummy nodes for edges spanning more than one rank so every edge connects
/// adjacent layers.
fn build_layered_graph(
    real_count: usize,
    ranks: &[usize],
    dag_edges: &BTreeMap<(usize, usize), usize>,
    max_rank: usize,
) -> LayeredGraph {
    let mut layers: Vec<Vec<usize>> = vec![Vec::new(); max_rank + 1];
    for (u, &r) in ranks.iter().enumerate() {
        layers[r].push(u);
    }

    let mut total_nodes = real_count;
    let mut down: Vec<Vec<(usize, usize)>> = vec![Vec::new(); real_count];
    let mut up: Vec<Vec<(usize, usize)>> = vec![Vec::new(); real_count];

    for (&(u, v), &w) in dag_edges {
        let ru = ranks[u];
        let rv = ranks[v];
        if rv <= ru {
            continue;
        }
        let mut prev = u;
        for layer in &mut layers[(ru + 1)..rv] {
            let dummy = total_nodes;
            total_nodes += 1;
            layer.push(dummy);
            down.push(Vec::new());
            up.push(Vec::new());
            down[prev].push((dummy, w));
            up[dummy].push((prev, w));
            prev = dummy;
        }
        down[prev].push((v, w));
        up[v].push((prev, w));
    }

    LayeredGraph {
        total_nodes,
        layers,
        down,
        up,
    }
}

/// Runs alternating downward and upward barycenter sweeps with adjacent-swap micro-polish,
/// retaining the layout with the smallest total bipartite crossing count.
fn reduce_crossings(graph: &LayeredGraph, max_sweeps: usize) -> Vec<Vec<usize>> {
    let mut layers = graph.layers.clone();
    let num_layers = layers.len();
    if num_layers < 2 || max_sweeps == 0 {
        return layers;
    }

    let mut pos = vec![0usize; graph.total_nodes];
    refresh_positions(&layers, &mut pos);

    let mut best_layers = layers.clone();
    let mut best_crossings = total_crossings(&layers, &graph.down, &pos);
    if best_crossings == 0 {
        return best_layers;
    }

    for _sweep in 0..max_sweeps {
        // Downward barycenter sweep (layers 1..num_layers).
        for layer in &mut layers[1..] {
            sort_layer_by_barycenter(layer, &graph.up, &pos);
            update_layer_positions(layer, &mut pos);
            transpose_layer_adjacent(layer, &graph.up, &graph.down, &mut pos);
        }

        let down_crossings = total_crossings(&layers, &graph.down, &pos);
        if down_crossings < best_crossings {
            best_crossings = down_crossings;
            best_layers = layers.clone();
            if best_crossings == 0 {
                break;
            }
        }

        // Upward barycenter sweep (layers (0..num_layers-1).rev()).
        for r in (0..(num_layers - 1)).rev() {
            sort_layer_by_barycenter(&mut layers[r], &graph.down, &pos);
            update_layer_positions(&layers[r], &mut pos);
            transpose_layer_adjacent(&mut layers[r], &graph.up, &graph.down, &mut pos);
        }

        let up_crossings = total_crossings(&layers, &graph.down, &pos);
        if up_crossings < best_crossings {
            best_crossings = up_crossings;
            best_layers = layers.clone();
            if best_crossings == 0 {
                break;
            }
        }
    }

    best_layers
}

fn refresh_positions(layers: &[Vec<usize>], pos: &mut [usize]) {
    for layer in layers {
        update_layer_positions(layer, pos);
    }
}

fn update_layer_positions(layer: &[usize], pos: &mut [usize]) {
    for (idx, &node) in layer.iter().enumerate() {
        pos[node] = idx;
    }
}

/// Sorts `layer` deterministically by exact rational barycenter of its neighbors in the
/// reference adjacent layer, tie-breaking by previous position then node index.
fn sort_layer_by_barycenter(layer: &mut [usize], neighbors: &[Vec<(usize, usize)>], pos: &[usize]) {
    if layer.len() <= 1 {
        return;
    }

    // Store (node_idx, prev_pos, bary_num, bary_den) using exact u128 arithmetic.
    let mut entries: Vec<(usize, usize, u128, u128)> = layer
        .iter()
        .enumerate()
        .map(|(prev_pos, &node)| {
            let mut num = 0u128;
            let mut den = 0u128;
            for &(nbr, w) in &neighbors[node] {
                num = num.saturating_add((pos[nbr] as u128).saturating_mul(w as u128));
                den = den.saturating_add(w as u128);
            }
            if den == 0 {
                // Keep unattached nodes anchored at their previous position.
                (node, prev_pos, prev_pos as u128, 1u128)
            } else {
                (node, prev_pos, num, den)
            }
        })
        .collect();

    entries.sort_by(|a, b| {
        let lhs = a.2.saturating_mul(b.3);
        let rhs = b.2.saturating_mul(a.3);
        lhs.cmp(&rhs)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.0.cmp(&b.0))
    });

    for (slot, entry) in layer.iter_mut().zip(entries) {
        *slot = entry.0;
    }
}

/// Deterministic single-pass adjacent-exchange polish on `layer`: swaps adjacent nodes
/// `(u, v)` only if doing so strictly reduces crossings with both adjacent layers.
fn transpose_layer_adjacent(
    layer: &mut [usize],
    up: &[Vec<(usize, usize)>],
    down: &[Vec<(usize, usize)>],
    pos: &mut [usize],
) {
    if layer.len() < 2 {
        return;
    }

    for i in 0..(layer.len() - 1) {
        let u = layer[i];
        let v = layer[i + 1];
        let current = pair_crossings(u, v, &up[u], &up[v], pos)
            .saturating_add(pair_crossings(u, v, &down[u], &down[v], pos));
        let swapped = pair_crossings(v, u, &up[v], &up[u], pos)
            .saturating_add(pair_crossings(v, u, &down[v], &down[u], pos));
        if swapped < current {
            layer.swap(i, i + 1);
            pos[v] = i;
            pos[u] = i + 1;
        }
    }
}

/// Counts weighted crossings between edges incident to `left_node` and `right_node`
/// assuming `left_node` precedes `right_node` in their shared layer.
fn pair_crossings(
    _left_node: usize,
    _right_node: usize,
    left_nbrs: &[(usize, usize)],
    right_nbrs: &[(usize, usize)],
    pos: &[usize],
) -> usize {
    let mut crossings = 0usize;
    for &(ln, lw) in left_nbrs {
        let lp = pos[ln];
        for &(rn, rw) in right_nbrs {
            if lp > pos[rn] {
                crossings = crossings.saturating_add(lw.saturating_mul(rw));
            }
        }
    }
    crossings
}

/// Computes total weighted bipartite crossings across all adjacent layer pairs.
fn total_crossings(layers: &[Vec<usize>], down: &[Vec<(usize, usize)>], pos: &[usize]) -> usize {
    let mut total = 0usize;
    for r in 0..layers.len().saturating_sub(1) {
        total = total.saturating_add(bipartite_crossings(
            &layers[r],
            layers[r + 1].len(),
            down,
            pos,
        ));
    }
    total
}

/// Counts weighted crossings between `upper_layer` and the next layer using a Fenwick tree
/// in `O(E log V)` time.
fn bipartite_crossings(
    upper_layer: &[usize],
    lower_len: usize,
    down: &[Vec<(usize, usize)>],
    pos: &[usize],
) -> usize {
    if upper_layer.len() < 2 || lower_len < 2 {
        return 0;
    }

    // Collect (upper_pos, lower_pos, weight) sorted by (upper_pos, lower_pos).
    let mut edges: Vec<(usize, usize, usize)> = Vec::new();
    for (u_pos, &u) in upper_layer.iter().enumerate() {
        for &(v, w) in &down[u] {
            edges.push((u_pos, pos[v], w));
        }
    }
    if edges.len() < 2 {
        return 0;
    }
    edges.sort_unstable_by_key(|&(u_pos, v_pos, _)| (u_pos, v_pos));

    // Count weighted inversions where u1 < u2 and v1 > v2.
    // Process edges grouped by equal `u_pos` so edges sharing the same upper node never
    // count as crossing each other.
    let mut bit = vec![0usize; lower_len + 1];
    let mut total_inserted = 0usize;
    let mut crossings = 0usize;

    let mut i = 0;
    while i < edges.len() {
        let cur_u = edges[i].0;
        let mut j = i;
        while j < edges.len() && edges[j].0 == cur_u {
            let v_pos = edges[j].1;
            let w = edges[j].2;
            let le_count = bit_prefix_sum(&bit, v_pos + 1);
            let gt_count = total_inserted.saturating_sub(le_count);
            crossings = crossings.saturating_add(gt_count.saturating_mul(w));
            j += 1;
        }
        for &(_, v_pos, w) in &edges[i..j] {
            bit_add(&mut bit, v_pos + 1, w);
            total_inserted = total_inserted.saturating_add(w);
        }
        i = j;
    }

    crossings
}

fn bit_add(bit: &mut [usize], mut idx: usize, delta: usize) {
    while idx < bit.len() {
        bit[idx] = bit[idx].saturating_add(delta);
        idx += idx & idx.wrapping_neg();
    }
}

fn bit_prefix_sum(bit: &[usize], mut idx: usize) -> usize {
    let mut sum = 0usize;
    while idx > 0 {
        sum = sum.saturating_add(bit[idx]);
        idx &= idx - 1;
    }
    sum
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use crate::SugiyamaSeeder;
    use crate::sugiyama::LayeredSugiyamaSeeder;

    fn nodes(ids: &[&str]) -> Vec<String> {
        ids.iter().map(|s| (*s).to_owned()).collect()
    }

    fn edges(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(a, b)| ((*a).to_owned(), (*b).to_owned()))
            .collect()
    }

    fn assert_dense_orders(layers: &BTreeMap<String, (usize, usize)>) {
        let mut by_rank: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &(rank, order) in layers.values() {
            by_rank.entry(rank).or_default().push(order);
        }
        for (rank, mut orders) in by_rank {
            orders.sort_unstable();
            let expected: Vec<usize> = (0..orders.len()).collect();
            assert_eq!(
                orders, expected,
                "rank {rank} orders must be dense 0..k, got {orders:?}"
            );
        }
    }

    fn count_adjacent_crossings(
        layers: &BTreeMap<String, (usize, usize)>,
        edge_list: &[(String, String)],
    ) -> usize {
        let mut by_rank: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
        for (u, v) in edge_list {
            let (ru, ou) = layers[u];
            let (rv, ov) = layers[v];
            if rv == ru + 1 {
                by_rank.entry(ru).or_default().push((ou, ov));
            }
        }
        let mut crossings = 0;
        for segs in by_rank.values() {
            for i in 0..segs.len() {
                for j in (i + 1)..segs.len() {
                    let (u1, v1) = segs[i];
                    let (u2, v2) = segs[j];
                    if (u1 < u2 && v1 > v2) || (u1 > u2 && v1 < v2) {
                        crossings += 1;
                    }
                }
            }
        }
        crossings
    }

    #[test]
    fn empty_and_single_node_graphs() {
        let seeder = LayeredSugiyamaSeeder::default();
        assert_eq!(seeder.max_sweeps, 8);
        assert!(seeder.assign_layers(&[], &[]).is_empty());
        assert!(seeder.assign_ranks(&[], &[]).is_empty());

        let single = seeder.assign_layers(&nodes(&["solo"]), &edges(&[("solo", "solo")]));
        assert_eq!(single.len(), 1);
        assert_eq!(single.get("solo"), Some(&(0, 0)));
        assert_eq!(
            seeder.assign_ranks(&nodes(&["solo"]), &[]).get("solo"),
            Some(&0)
        );
    }

    #[test]
    fn dag_layering_preserves_strict_order_and_tightens_sources() {
        let seeder = LayeredSugiyamaSeeder::default();
        let ns = nodes(&["a", "b", "c", "d", "src_late"]);
        let es = edges(&[
            ("a", "b"),
            ("b", "c"),
            ("c", "d"),
            ("src_late", "d"), // should tighten to rank 2, directly before `d` (rank 3)
        ]);

        let layers = seeder.assign_layers(&ns, &es);
        assert_eq!(layers.len(), ns.len());
        assert_dense_orders(&layers);

        for (u, v) in &es {
            assert!(
                layers[u].0 < layers[v].0,
                "expected rank({u}) < rank({v}), got {:?} vs {:?}",
                layers[u],
                layers[v]
            );
        }
        assert_eq!(layers["a"].0, 0);
        assert_eq!(layers["b"].0, 1);
        assert_eq!(layers["c"].0, 2);
        assert_eq!(layers["d"].0, 3);
        assert_eq!(
            layers["src_late"].0, 2,
            "source tightening should place src_late at min(succ) - 1 = 2"
        );

        let ranks = SugiyamaSeeder::assign_ranks(&seeder, &ns, &es);
        for (id, (rank, _)) in &layers {
            assert_eq!(ranks.get(id), Some(rank));
        }
    }

    #[test]
    fn cyclic_graph_terminates_with_all_nodes_and_dense_ranks() {
        let seeder = LayeredSugiyamaSeeder::default();
        let ns = nodes(&["a", "b", "c", "d"]);
        let es = edges(&[
            ("a", "b"),
            ("b", "c"),
            ("c", "a"), // 3-cycle
            ("b", "d"),
            ("d", "b"), // 2-cycle
            ("a", "a"), // self-loop (ignored)
            ("a", "b"), // duplicate edge
            ("a", "ghost"),
        ]);

        let layers = seeder.assign_layers(&ns, &es);
        assert_eq!(layers.len(), 4);
        assert_dense_orders(&layers);

        let distinct_ranks: BTreeSet<usize> = layers.values().map(|&(r, _)| r).collect();
        assert!(distinct_ranks.contains(&0));
        let max_r = *distinct_ranks.iter().next_back().expect("non-empty ranks");
        assert_eq!(distinct_ranks.len(), max_r + 1, "ranks should be dense");
    }

    #[test]
    fn disconnected_components_all_placed_with_valid_ranks() {
        let seeder = LayeredSugiyamaSeeder::default();
        let ns = nodes(&["c1_a", "c1_b", "c2_x", "c2_y", "c2_z", "iso"]);
        let es = edges(&[("c1_a", "c1_b"), ("c2_x", "c2_y"), ("c2_y", "c2_z")]);

        let layers = seeder.assign_layers(&ns, &es);
        assert_eq!(layers.len(), 6);
        assert_dense_orders(&layers);
        for (u, v) in &es {
            assert!(layers[u].0 < layers[v].0);
        }
        assert_eq!(layers["iso"].0, 0);
    }

    #[test]
    fn crossing_reduction_untangles_crossed_bipartite_and_diamond() {
        let seeder = LayeredSugiyamaSeeder::default();

        // Crossed 2x2 matching: alphabetically layer 0 = [a, b], layer 1 = [c, d],
        // with edges a -> d and b -> c (1 initial crossing, untangles to 0).
        let ns_bi = nodes(&["a", "b", "c", "d"]);
        let es_bi = edges(&[("a", "d"), ("b", "c")]);
        let layers_bi = seeder.assign_layers(&ns_bi, &es_bi);
        assert_dense_orders(&layers_bi);
        assert_eq!(
            count_adjacent_crossings(&layers_bi, &es_bi),
            0,
            "crossed 2x2 matching should untangle to 0 crossings: {layers_bi:?}"
        );

        // Crossed multi-layer diamond with long skip edge (dummy node):
        // top -> {a, b}, a -> d, b -> c, {c, d} -> bot, plus top -> d (skip).
        let ns_dia = nodes(&["top", "a", "b", "c", "d", "bot"]);
        let es_dia = edges(&[
            ("top", "a"),
            ("top", "b"),
            ("a", "d"),
            ("b", "c"),
            ("c", "bot"),
            ("d", "bot"),
            ("top", "d"),
        ]);
        let layers_dia = seeder.assign_layers(&ns_dia, &es_dia);
        assert_dense_orders(&layers_dia);
        assert_eq!(
            count_adjacent_crossings(&layers_dia, &es_dia),
            0,
            "crossed diamond should untangle to 0 crossings: {layers_dia:?}"
        );
    }

    #[test]
    fn deterministic_across_node_and_edge_permutations() {
        let seeder = LayeredSugiyamaSeeder::default();
        let ns1 = nodes(&["n0", "n1", "n2", "n3", "n4", "n5"]);
        let ns2 = nodes(&["n5", "n2", "n0", "n4", "n1", "n3"]);

        let es1 = edges(&[
            ("n0", "n3"),
            ("n1", "n2"),
            ("n0", "n4"),
            ("n2", "n5"),
            ("n3", "n5"),
            ("n4", "n1"),
            ("n5", "n0"), // cycle edge
        ]);
        let mut es2 = es1.clone();
        es2.reverse();

        let out1 = seeder.assign_layers(&ns1, &es1);
        let out2 = seeder.assign_layers(&ns2, &es2);
        assert_eq!(out1, out2);
    }

    #[test]
    fn zero_sweeps_and_duplicate_node_ids_stay_valid() {
        let seeder = LayeredSugiyamaSeeder { max_sweeps: 0 };
        let ns = nodes(&["b", "a", "b", "c", "a"]);
        let es = edges(&[("a", "b"), ("b", "c"), ("a", "c")]);

        let layers = seeder.assign_layers(&ns, &es);
        assert_eq!(layers.len(), 3);
        assert_dense_orders(&layers);
        assert_eq!(layers["a"].0, 0);
        assert_eq!(layers["b"].0, 1);
        assert_eq!(layers["c"].0, 2);
    }

    #[test]
    fn crossing_counts_saturate_without_overflow() {
        use crate::sugiyama::{bipartite_crossings, pair_crossings, total_crossings};

        let pos = [0usize, 1, 0, 1];
        let p = pair_crossings(0, 1, &[(3, usize::MAX)], &[(2, usize::MAX)], &pos);
        assert_eq!(p, usize::MAX);

        let down = vec![
            vec![(3, usize::MAX)],
            vec![(2, usize::MAX)],
            Vec::new(),
            Vec::new(),
        ];
        let b = bipartite_crossings(&[0, 1], 2, &down, &pos);
        assert_eq!(b, usize::MAX);

        let layers = vec![vec![0, 1], vec![2, 3]];
        assert_eq!(total_crossings(&layers, &down, &pos), usize::MAX);
    }
}
