//! Unconditional `O(V + E + B)` exact canonical graph codec and ordered-root document digester
//! (`CANON_VERSION = 4`).
//!
//! Design invariants:
//! - Every `(object, policy_context)` pair is captured into the arena at most once.
//! - Iterative Tarjan SCC decomposition, DAG Merkle hashing, and cyclic-document DFS preorder use
//!   explicit heap stacks only (zero host recursion, zero sorting, safe on depth 100,000+).
//! - Pure acyclic subgraphs (`!reaches_cycle[u]`) hash bottom-up by content alone (`dew.canon.dag.v4`),
//!   preserving exact acyclic value-sharing semantics (aliased and equal copied subgraphs hash identically).
//! - Cyclic-reaching roots share ONE single iterative DFS preorder document (`dew.canon.cyc_doc.v4`)
//!   ordered by the caller's deterministic root sequence (program occurrence order), assigning exact
//!   canonical local ordinals `0..C-1` and encoding exact ordered backreferences alongside acyclic
//!   Merkle digests. Standalone `finalize(root)` is a one-root document; multi-root `finalize_many`
//!   produces document-scoped entry references (`dew.canon.cyc_doc_root.v4`) in unconditional
//!   `O(V + E + B)` time and encoded bytes, exact up to rooted ordered-graph isomorphism.

use std::collections::HashMap;

use thiserror::Error;

use crate::cert::{BatchCanonResult, GraphView, canonicalize_graph, canonicalize_graph_many};
use crate::framing::to_hex;

/// Versioned persisted identity format for exact `O(V + E + B)` ordered-root documents.
pub const CANON_VERSION: u32 = 4;

/// Compact handle to a node inside a `CanonArena`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub u32);

/// Single source of truth for every canonical graph [`NodeKind`] variant, exported so both
/// `rime-canon` and `rime-py` (`_rime.CanonNodeKinds`) expand from one declaration.
#[macro_export]
macro_rules! for_each_canon_node_kind {
    ($mac:ident) => {
        $mac! {
            Null => (NULL, "NULL", 0),
            Bool => (BOOL, "BOOL", 1),
            Int => (INT, "INT", 2),
            FloatBits => (FLOAT_BITS, "FLOAT_BITS", 3),
            ComplexBits => (COMPLEX_BITS, "COMPLEX_BITS", 4),
            Str => (STR, "STR", 5),
            Bytes => (BYTES, "BYTES", 6),
            DType => (DTYPE, "DTYPE", 7),
            ScalarArray => (SCALAR_ARRAY, "SCALAR_ARRAY", 8),
            NdArray => (ND_ARRAY, "ND_ARRAY", 9),
            JaxArray => (JAX_ARRAY, "JAX_ARRAY", 10),
            Sequence => (SEQUENCE, "SEQUENCE", 11),
            Set => (SET, "SET", 12),
            Map => (MAP, "MAP", 13),
            MapEntry => (MAP_ENTRY, "MAP_ENTRY", 14),
            Record => (RECORD, "RECORD", 15),
            NamedField => (NAMED_FIELD, "NAMED_FIELD", 16),
            Named => (NAMED, "NAMED", 17),
            Class => (CLASS, "CLASS", 18),
            Own => (OWN, "OWN", 19),
            ClassDef => (CLASS_DEF, "CLASS_DEF", 20),
            GeneratedField => (GENERATED_FIELD, "GENERATED_FIELD", 21),
            Function => (FUNCTION, "FUNCTION", 22),
            FunctionReads => (FUNCTION_READS, "FUNCTION_READS", 23),
            Module => (MODULE, "MODULE", 24),
            Logger => (LOGGER, "LOGGER", 25),
            Partial => (PARTIAL, "PARTIAL", 26),
            Method => (METHOD, "METHOD", 27),
            Jit => (JIT, "JIT", 28),
            OuterProgram => (OUTER_PROGRAM, "OUTER_PROGRAM", 29),
            Native => (NATIVE, "NATIVE", 30),
            Stateless => (STATELESS, "STATELESS", 31),
            MadeClass => (MADE_CLASS, "MADE_CLASS", 32),
            Object => (OBJECT, "OBJECT", 33),
            Format => (FORMAT, "FORMAT", 34),
            LayoutAuto => (LAYOUT_AUTO, "LAYOUT_AUTO", 35),
            Device => (DEVICE, "DEVICE", 36),
            DeviceSharding => (DEVICE_SHARDING, "DEVICE_SHARDING", 37),
            Traceback => (TRACEBACK, "TRACEBACK", 38),
            TreeNode => (TREE_NODE, "TREE_NODE", 39),
            TreeLeaf => (TREE_LEAF, "TREE_LEAF", 40),
            TreeNone => (TREE_NONE, "TREE_NONE", 41),
            Converter => (CONVERTER, "CONVERTER", 42),
            LibrarySentinel => (LIBRARY_SENTINEL, "LIBRARY_SENTINEL", 43),
            CustomRule => (CUSTOM_RULE, "CUSTOM_RULE", 44),
            KnownOverride => (KNOWN_OVERRIDE, "KNOWN_OVERRIDE", 45),
            Missing => (MISSING, "MISSING", 46),
            Unspecified => (UNSPECIFIED, "UNSPECIFIED", 47),
            UnorderedSet => (UNORDERED_SET, "UNORDERED_SET", 48),
            UnorderedMap => (UNORDERED_MAP, "UNORDERED_MAP", 49),
            EnumValue => (ENUM_VALUE, "ENUM_VALUE", 50),
            Layout => (LAYOUT, "LAYOUT", 51),
            Mesh => (MESH, "MESH", 52),
            AbstractMesh => (ABSTRACT_MESH, "ABSTRACT_MESH", 53),
            NamedSharding => (NAMED_SHARDING, "NAMED_SHARDING", 54),
            PartitionSpec => (PARTITION_SPEC, "PARTITION_SPEC", 55),
            ShapedArray => (SHAPED_ARRAY, "SHAPED_ARRAY", 56),
            Jaxpr => (JAXPR, "JAXPR", 57),
            JaxprVar => (JAXPR_VAR, "JAXPR_VAR", 58),
            JaxprEqn => (JAXPR_EQN, "JAXPR_EQN", 59),
            JaxprLiteral => (JAXPR_LITERAL, "JAXPR_LITERAL", 60),
            Primitive => (PRIMITIVE, "PRIMITIVE", 61),
            EqnContext => (EQN_CONTEXT, "EQN_CONTEXT", 62),
            Effect => (EFFECT, "EFFECT", 63),
            HiPrimitive => (HI_PRIMITIVE, "HI_PRIMITIVE", 64),
            OpaqueRef => (OPAQUE_REF, "OPAQUE_REF", 65),
        }
    };
}

macro_rules! define_node_kinds {
    ( $( $variant:ident => ($const_name:ident, $name:literal, $tag:literal) ),* $(,)? ) => {
        /// Semantic tag for every canonical graph node kind.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[repr(u8)]
        pub enum NodeKind {
            $( $variant = $tag ),*
        }

        impl NodeKind {
            /// Canonical `(NAME, tag)` table exported once to Python encoders (`dew._stated` and
            /// `dew._rime.capture`) so `NodeKind` numeric tags have a single Rust owner.
            pub const ALL_TAGS: &'static [(&'static str, u8)] = &[
                $( ($name, Self::$variant as u8) ),*
            ];

            pub const fn from_u8(raw: u8) -> Option<Self> {
                match raw {
                    $( $tag => Some(Self::$variant), )*
                    _ => None,
                }
            }
        }
    };
}

for_each_canon_node_kind!(define_node_kinds);

const _: () = {
    // Compile-time guarantee that `NodeKind::ALL_TAGS` covers every tag `0..ALL_TAGS.len()` densely
    // and that every tag round-trips through `NodeKind::from_u8` back to the exact same tag.
    let mut idx = 0usize;
    while idx < NodeKind::ALL_TAGS.len() {
        let (_, tag) = NodeKind::ALL_TAGS[idx];
        assert!(tag as usize == idx);
        match NodeKind::from_u8(tag) {
            Some(kind) => assert!(kind as u8 == tag),
            None => panic!("missing NodeKind::from_u8 variant"),
        }
        idx += 1;
    }
    assert!(NodeKind::from_u8(NodeKind::ALL_TAGS.len() as u8).is_none());
};

#[derive(Debug, Error, PartialEq, Eq)]
pub enum CanonError {
    #[error("node id {0} out of bounds for arena of {1} nodes")]
    InvalidNode(u32, usize),
    #[error("unknown node kind tag {0}")]
    UnknownNodeKind(u8),
    #[error("node {0} children were already finalized")]
    ChildrenAlreadySet(u32),
    #[error("graph too large to canonicalize: {0}")]
    TooLarge(&'static str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CanonStats {
    pub nodes_visited: usize,
    pub edges_visited: usize,
    pub acyclic_nodes: usize,
    pub cyclic_nodes: usize,
    pub encoded_bytes: u64,
    pub sort_comparisons: usize,
    pub unordered_cyclic_tie: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CanonDigest {
    pub version: u32,
    pub digest: [u8; 32],
    pub stats: CanonStats,
}

impl CanonDigest {
    /// Versioned persisted string form (`canon:v2:<64-hex>`).
    pub fn to_versioned_string(&self) -> String {
        format!("canon:v{}:{}", self.version, to_hex(&self.digest))
    }
}

/// Arena capturing one canonicalization session's graph in `O(V + E + B)`.
///
/// Stores node metadata in flat CSR arrays so `finalize` hands a zero-copy `GraphView` straight to
/// the Aeneas-extractable pure sequential certifying core (`cert::canonicalize_graph`).
#[derive(Default)]
pub struct CanonArena {
    kinds: Vec<u8>,
    payload_starts: Vec<usize>,
    payload_ends: Vec<usize>,
    edge_starts: Vec<usize>,
    edge_ends: Vec<usize>,
    edges_set: Vec<bool>,
    payloads: Vec<u8>,
    edges: Vec<u32>,
    /// Keyed by `(object_identity_key, policy_context_key)` so no object is ever aliased across
    /// distinct policy contexts (`installed`, `_ENTRY`, `known`).
    interned: HashMap<(u64, u64), NodeId>,
}

impl CanonArena {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn node_count(&self) -> usize {
        self.kinds.len()
    }

    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Looks up `(obj_key, policy_ctx)` or allocates a new node if unseen in this context.
    /// Returns `(node_id, is_new)`.
    pub fn intern_or_alloc(
        &mut self,
        obj_key: u64,
        policy_ctx: u64,
        kind: NodeKind,
        payload: &[u8],
    ) -> Result<(NodeId, bool), CanonError> {
        if let Some(&existing) = self.interned.get(&(obj_key, policy_ctx)) {
            return Ok((existing, false));
        }
        let id = self.alloc_node(kind, payload)?;
        self.interned.insert((obj_key, policy_ctx), id);
        Ok((id, true))
    }

    /// The node `intern_or_alloc` made for `(obj_key, policy_ctx)`, if any: what a walk asks before it
    /// reads an object it may have met, so it reads none twice.
    pub fn interned(&self, obj_key: u64, policy_ctx: u64) -> Option<NodeId> {
        self.interned.get(&(obj_key, policy_ctx)).copied()
    }

    /// Allocates an uninterned node (for immutable value leaves or synthetic structural wrappers):
    /// `TooLarge` past `u32::MAX` nodes, whose ids `u32::MAX` (canonicalization's "unvisited") and
    /// beyond cannot name.
    pub fn alloc_node(&mut self, kind: NodeKind, payload: &[u8]) -> Result<NodeId, CanonError> {
        let id = match u32::try_from(self.kinds.len()) {
            Ok(id) if id < u32::MAX => NodeId(id),
            _ => return Err(CanonError::TooLarge("more than u32::MAX nodes")),
        };
        let payload_start = self.payloads.len();
        self.payloads.extend_from_slice(payload);
        let payload_end = self.payloads.len();
        self.kinds.push(kind as u8);
        self.payload_starts.push(payload_start);
        self.payload_ends.push(payload_end);
        self.edge_starts.push(0);
        self.edge_ends.push(0);
        self.edges_set.push(false);
        Ok(id)
    }

    /// Replaces the payload of a node previously created by `intern_or_alloc` (used when
    /// reflection determines the exact tag/payload after reserving the node id for cycle safety).
    pub fn set_node_meta(
        &mut self,
        node: NodeId,
        kind: NodeKind,
        payload: &[u8],
    ) -> Result<(), CanonError> {
        let idx = node.0 as usize;
        let len = self.kinds.len();
        if idx >= len {
            return Err(CanonError::InvalidNode(node.0, len));
        }
        let payload_start = self.payloads.len();
        self.payloads.extend_from_slice(payload);
        let payload_end = self.payloads.len();
        self.kinds[idx] = kind as u8;
        self.payload_starts[idx] = payload_start;
        self.payload_ends[idx] = payload_end;
        Ok(())
    }

    /// Attaches the ordered outgoing child edges for `node` once.
    pub fn set_children(&mut self, node: NodeId, children: &[NodeId]) -> Result<(), CanonError> {
        let len = self.kinds.len();
        let idx = node.0 as usize;
        if idx >= len {
            return Err(CanonError::InvalidNode(node.0, len));
        }
        for &child in children {
            if (child.0 as usize) >= len {
                return Err(CanonError::InvalidNode(child.0, len));
            }
        }
        if self.edges_set[idx] {
            return Err(CanonError::ChildrenAlreadySet(node.0));
        }
        let edges_start = self.edges.len();
        for &child in children {
            self.edges.push(child.0);
        }
        let edges_end = self.edges.len();
        self.edge_starts[idx] = edges_start;
        self.edge_ends[idx] = edges_end;
        self.edges_set[idx] = true;
        Ok(())
    }

    /// Computes the canonical `O(V + E + B)` versioned digest rooted at `root` via the pure
    /// sequential certifying core (`cert::canonicalize_graph`).
    pub fn finalize(&self, root: NodeId) -> Result<CanonDigest, CanonError> {
        let view = GraphView {
            kinds: &self.kinds,
            payload_starts: &self.payload_starts,
            payload_ends: &self.payload_ends,
            payloads: &self.payloads,
            edge_starts: &self.edge_starts,
            edge_ends: &self.edge_ends,
            edges: &self.edges,
        };
        canonicalize_graph(&view, root.0 as usize)
    }

    /// Bulk-canonicalizes `roots` in ONE `O(V + E + B)` pass over the arena (no per-root full-arena
    /// validation or reallocation).
    pub fn finalize_many(&self, roots: &[NodeId]) -> Result<BatchCanonResult, CanonError> {
        let view = GraphView {
            kinds: &self.kinds,
            payload_starts: &self.payload_starts,
            payload_ends: &self.payload_ends,
            payloads: &self.payloads,
            edge_starts: &self.edge_starts,
            edge_ends: &self.edge_ends,
            edges: &self.edges,
        };
        let root_indices: Vec<usize> = roots.iter().map(|r| r.0 as usize).collect();
        canonicalize_graph_many(&view, &root_indices)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a `k`-diamond cyclic ladder:
    /// `k` ordered diamonds with distinct arm labels (`L_i`, `R_i`) and a final back-edge
    /// returning to the root (`3k + 1` vertices, `4k + 1` edges in ONE SCC, `2^k` root-return paths).
    fn build_cyclic_ladder(k: usize, flip_arm_at: Option<usize>) -> (CanonArena, NodeId) {
        let mut arena = CanonArena::new();
        let mut spine = Vec::with_capacity(k + 1);
        for i in 0..=k {
            spine.push(arena.alloc_node(NodeKind::Sequence, format!("spine:{i}").as_bytes()).unwrap());
        }
        for i in 0..k {
            let (left_lbl, right_lbl) = if flip_arm_at == Some(i) {
                (format!("R:{i}"), format!("L:{i}"))
            } else {
                (format!("L:{i}"), format!("R:{i}"))
            };
            let left = arena.alloc_node(NodeKind::NamedField, left_lbl.as_bytes()).unwrap();
            let right = arena.alloc_node(NodeKind::NamedField, right_lbl.as_bytes()).unwrap();
            arena.set_children(left, &[spine[i + 1]]).unwrap();
            arena.set_children(right, &[spine[i + 1]]).unwrap();
            arena.set_children(spine[i], &[left, right]).unwrap();
        }
        // Final edge back to root closes all `3k + 1` vertices into ONE SCC with `2^k` cycles.
        arena.set_children(spine[k], &[spine[0]]).unwrap();
        (arena, spine[0])
    }

    #[test]
    fn cyclic_ladder_scales_linearly_in_v_plus_e() {
        let mut prev_bytes = 0u64;
        for &k in &[10usize, 50, 500] {
            let (arena, root) = build_cyclic_ladder(k, None);
            let res = arena.finalize(root).unwrap();
            let v = 3 * k + 1;
            let e = 4 * k + 1;
            assert_eq!(res.version, CANON_VERSION);
            // Honest total visits across Tarjan + SCC local hash + SCC quotient encode (`3*V`, `3*E`).
            assert_eq!(res.stats.nodes_visited, 3 * v);
            assert_eq!(res.stats.edges_visited, 3 * e);
            assert_eq!(res.stats.cyclic_nodes, v);
            assert_eq!(res.stats.acyclic_nodes, 0);
            if prev_bytes > 0 {
                // `k` grows by 5x then 10x; encoded bytes must stay strictly linear (< 15x).
                assert!(
                    res.stats.encoded_bytes < prev_bytes * 15,
                    "encoded bytes grew superlinearly: prev={prev_bytes}, cur={}",
                    res.stats.encoded_bytes
                );
            }
            prev_bytes = res.stats.encoded_bytes;
        }

        // Flipping a single arm label changes the digest.
        let (a1, r1) = build_cyclic_ladder(64, None);
        let (a2, r2) = build_cyclic_ladder(64, Some(37));
        assert_ne!(a1.finalize(r1).unwrap().digest, a2.finalize(r2).unwrap().digest);
    }

    #[test]
    fn deep_chain_20k_does_not_overflow_stack() {
        let depth = 20_000usize;
        let mut arena = CanonArena::new();
        let mut prev = arena.alloc_node(NodeKind::Int, b"0").unwrap();
        for i in 1..=depth {
            let cur = arena.alloc_node(NodeKind::Sequence, &i.to_le_bytes()).unwrap();
            arena.set_children(cur, &[prev]).unwrap();
            prev = cur;
        }
        let res = arena.finalize(prev).unwrap();
        // Tarjan + DAG hash visit each node and edge once each (`2*(depth+1)`, `2*depth`).
        assert_eq!(res.stats.nodes_visited, 2 * (depth + 1));
        assert_eq!(res.stats.edges_visited, 2 * depth);
        assert_eq!(res.stats.acyclic_nodes, depth + 1);
        assert_eq!(res.stats.cyclic_nodes, 0);
    }

    #[test]
    fn acyclic_value_sharing_matches_expanded_copy() {
        // Shared diamond of depth 6 vs unshared binary tree with identical values.
        let mut shared = CanonArena::new();
        let mut cur = shared.alloc_node(NodeKind::Str, b"leaf").unwrap();
        for i in 0..6u32 {
            let next = shared.alloc_node(NodeKind::Sequence, &i.to_le_bytes()).unwrap();
            shared.set_children(next, &[cur, cur]).unwrap();
            cur = next;
        }

        fn build_expanded(arena: &mut CanonArena, depth: u32) -> NodeId {
            if depth == 0 {
                return arena.alloc_node(NodeKind::Str, b"leaf").unwrap();
            }
            let l = build_expanded(arena, depth - 1);
            let r = build_expanded(arena, depth - 1);
            let node = arena.alloc_node(NodeKind::Sequence, &(depth - 1).to_le_bytes()).unwrap();
            arena.set_children(node, &[l, r]).unwrap();
            node
        }

        let mut expanded = CanonArena::new();
        let exp_root = build_expanded(&mut expanded, 6);

        let shared_res = shared.finalize(cur).unwrap();
        let expanded_res = expanded.finalize(exp_root).unwrap();
        assert_eq!(shared_res.digest, expanded_res.digest);
        assert_eq!(shared_res.stats.nodes_visited, 14);
        assert_eq!(expanded_res.stats.nodes_visited, 254);
    }

    #[test]
    fn multi_entry_cyclic_scc_is_linear_and_order_sensitive() {
        let n = 500usize;
        let mut arena = CanonArena::new();
        let mut cycle = Vec::with_capacity(n);
        for i in 0..n {
            cycle.push(arena.alloc_node(NodeKind::Map, &i.to_le_bytes()).unwrap());
        }
        for i in 0..n {
            arena.set_children(cycle[i], &[cycle[(i + 1) % n]]).unwrap();
        }
        let root = arena.alloc_node(NodeKind::Sequence, b"root").unwrap();
        arena.set_children(root, &cycle).unwrap();

        let res = arena.finalize(root).unwrap();
        // Tarjan + cyclic DFS preorder + cyclic doc encode visit each node and edge once each (`3*V`, `3*E`).
        assert_eq!(res.stats.nodes_visited, 3 * (n + 1));
        assert_eq!(res.stats.edges_visited, 3 * (2 * n));
        assert_eq!(res.stats.cyclic_nodes, n + 1);
    }

    #[test]
    fn policy_context_isolates_same_object_id() {
        let mut arena = CanonArena::new();
        let (a, new_a) = arena.intern_or_alloc(0xdeadbeef, 1, NodeKind::Class, b"A").unwrap();
        let (b, new_b) = arena.intern_or_alloc(0xdeadbeef, 2, NodeKind::Class, b"B").unwrap();
        let (a2, new_a2) = arena.intern_or_alloc(0xdeadbeef, 1, NodeKind::Class, b"ignored").unwrap();
        assert!(new_a);
        assert!(new_b);
        assert!(!new_a2);
        assert_eq!(a, a2);
        assert_ne!(a, b);
    }

    #[test]
    fn finalize_many_bulk_scales_linearly_and_acyclic_matches_single_root() {
        let mut arena = CanonArena::new();
        let mut roots = Vec::new();
        // 2,000 tiny distinct params sharing one common leaf plus two small cycles.
        let shared_leaf = arena.alloc_node(NodeKind::Str, b"shared_leaf").unwrap();
        for i in 0..2000usize {
            let leaf = arena.alloc_node(NodeKind::Int, &i.to_le_bytes()).unwrap();
            let pair = arena.alloc_node(NodeKind::Sequence, b"pair").unwrap();
            arena.set_children(pair, &[leaf, shared_leaf]).unwrap();
            roots.push(pair);
        }
        for tag in [b"cycA", b"cycB"] {
            let u = arena.alloc_node(NodeKind::Sequence, tag).unwrap();
            let v = arena.alloc_node(NodeKind::Str, tag).unwrap();
            arena.set_children(u, &[v]).unwrap();
            arena.set_children(v, &[u]).unwrap();
            roots.push(u);
        }

        let batch = arena.finalize_many(&roots).unwrap();
        assert_eq!(batch.digests.len(), roots.len());
        assert_eq!(batch.stats.acyclic_nodes, 1 + 2000 * 2);
        assert_eq!(batch.stats.cyclic_nodes, 4);
        assert!(batch.stats.nodes_visited <= 3 * (1 + 2000 * 2 + 4));
        assert!(batch.stats.edges_visited <= 3 * (2000 * 2 + 4));

        // Acyclic roots ALWAYS match standalone single-root finalize bit-for-bit.
        for &idx in &[0usize, 1, 999, 1999] {
            let single = arena.finalize(roots[idx]).unwrap();
            assert_eq!(batch.digests[idx], single.digest);
        }
        // Cyclic roots carry distinct document-scoped entry references.
        assert_ne!(batch.digests[2000], batch.digests[2001]);
    }

    #[test]
    fn overlapping_cyclic_roots_and_high_degree_star_scale_strictly_linearly() {
        // (a) N = 1,000 distinct roots entering ALL N vertices of ONE N-node single-anchor ring:
        //     strictly O(N) visits & encoded bytes (zero per-root re-traversal, zero sorting).
        let n = 1000usize;
        let mut arena = CanonArena::new();
        let mut ring = Vec::with_capacity(n);
        for i in 0..n {
            let lbl = if i == 0 { b"anchor".as_slice() } else { b"".as_slice() };
            ring.push(arena.alloc_node(NodeKind::Sequence, lbl).unwrap());
        }
        for i in 0..n {
            arena.set_children(ring[i], &[ring[(i + 1) % n]]).unwrap();
        }
        let batch = arena.finalize_many(&ring).unwrap();
        assert_eq!(batch.digests.len(), n);
        let unique: std::collections::HashSet<[u8; 32]> = batch.digests.iter().copied().collect();
        assert_eq!(unique.len(), n);
        assert_eq!(batch.stats.nodes_visited, 3 * n);
        assert_eq!(batch.stats.edges_visited, 3 * n);
        assert!(
            batch.stats.encoded_bytes < 256 * (n as u64),
            "expected O(N) encoded bytes for 1000-root ring, got {}",
            batch.stats.encoded_bytes
        );

        // (b) High-degree V = 3, E = 2D + 2 cyclic star (no Omega(D log D) sorting):
        //     two same-tag nodes each have D ordered edges to a differently tagged hub pointing back.
        let d = 2000usize;
        let mut star = CanonArena::new();
        let u0 = star.alloc_node(NodeKind::Sequence, b"same").unwrap();
        let u1 = star.alloc_node(NodeKind::Sequence, b"same").unwrap();
        let hub = star.alloc_node(NodeKind::Sequence, b"hub").unwrap();
        let edges_d = vec![hub; d];
        star.set_children(u0, &edges_d).unwrap();
        star.set_children(u1, &edges_d).unwrap();
        star.set_children(hub, &[u0, u1]).unwrap();
        let sres = star.finalize(hub).unwrap();
        assert_eq!(sres.stats.nodes_visited, 9);
        assert_eq!(sres.stats.edges_visited, 3 * (2 * d + 2));
    }

    #[test]
    fn exact_cyclic_topology_distinguishes_cayley_counterexample_and_is_alloc_order_invariant() {
        // Concrete 4-list bisimulation-collision counterexample (indices mod 4):
        //   A[i] = [A[i+1], A[i+2]]  (root[1] is root[0][0] == True)
        //   B[i] = [B[i+1], B[i+3]]  (root[1] is root[0][0] == False)
        // Both have 1 bisimulation class of size 4, yet distinct rooted graph topology!
        fn build_cayley4(step2: usize, perm: [usize; 4]) -> (CanonArena, NodeId) {
            let mut arena = CanonArena::new();
            let mut slots = [NodeId(0); 4];
            for &logical in &perm {
                slots[logical] = arena.alloc_node(NodeKind::Sequence, b"").unwrap();
            }
            for i in 0..4 {
                arena
                    .set_children(slots[i], &[slots[(i + 1) % 4], slots[(i + step2) % 4]])
                    .unwrap();
            }
            (arena, slots[0])
        }

        let (a_fwd, ra_fwd) = build_cayley4(2, [0, 1, 2, 3]);
        let (a_perm, ra_perm) = build_cayley4(2, [3, 1, 0, 2]);
        let (b_fwd, rb_fwd) = build_cayley4(3, [0, 1, 2, 3]);
        let (b_perm, rb_perm) = build_cayley4(3, [2, 0, 3, 1]);

        let da_fwd = a_fwd.finalize(ra_fwd).unwrap().digest;
        let da_perm = a_perm.finalize(ra_perm).unwrap().digest;
        let db_fwd = b_fwd.finalize(rb_fwd).unwrap().digest;
        let db_perm = b_perm.finalize(rb_perm).unwrap().digest;

        assert_eq!(da_fwd, da_perm, "A must be allocation-order invariant");
        assert_eq!(db_fwd, db_perm, "B must be allocation-order invariant");
        assert_ne!(
            da_fwd, db_fwd,
            "A[i]=[A[i+1],A[i+2]] and B[i]=[B[i+1],B[i+3]] MUST NOT collide"
        );

        // 1-cycle vs 2-cycle vs 3-cycle of identical nodes MUST produce 3 distinct digests.
        let mut a1 = CanonArena::new();
        let n0 = a1.alloc_node(NodeKind::Sequence, b"").unwrap();
        a1.set_children(n0, &[n0]).unwrap();
        let d1 = a1.finalize(n0).unwrap().digest;

        let mut a2 = CanonArena::new();
        let x0 = a2.alloc_node(NodeKind::Sequence, b"").unwrap();
        let x1 = a2.alloc_node(NodeKind::Sequence, b"").unwrap();
        a2.set_children(x0, &[x1]).unwrap();
        a2.set_children(x1, &[x0]).unwrap();
        let d2 = a2.finalize(x0).unwrap().digest;
        assert_eq!(d2, a2.finalize(x1).unwrap().digest);

        let mut a3 = CanonArena::new();
        let y0 = a3.alloc_node(NodeKind::Sequence, b"").unwrap();
        let y1 = a3.alloc_node(NodeKind::Sequence, b"").unwrap();
        let y2 = a3.alloc_node(NodeKind::Sequence, b"").unwrap();
        a3.set_children(y0, &[y1]).unwrap();
        a3.set_children(y1, &[y2]).unwrap();
        a3.set_children(y2, &[y0]).unwrap();
        let d3 = a3.finalize(y0).unwrap().digest;
        assert_ne!(d1, d2);
        assert_ne!(d2, d3);
        assert_ne!(d1, d3);

        // Self-loop vs cross-edge position ordering MUST be distinguished.
        let mut s_first = CanonArena::new();
        let sf0 = s_first.alloc_node(NodeKind::Sequence, b"").unwrap();
        let sf1 = s_first.alloc_node(NodeKind::Sequence, b"").unwrap();
        s_first.set_children(sf0, &[sf0, sf1]).unwrap();
        s_first.set_children(sf1, &[sf1, sf0]).unwrap();

        let mut c_first = CanonArena::new();
        let cf0 = c_first.alloc_node(NodeKind::Sequence, b"").unwrap();
        let cf1 = c_first.alloc_node(NodeKind::Sequence, b"").unwrap();
        c_first.set_children(cf0, &[cf1, cf0]).unwrap();
        c_first.set_children(cf1, &[cf0, cf1]).unwrap();
        assert_ne!(
            s_first.finalize(sf0).unwrap().digest,
            c_first.finalize(cf0).unwrap().digest
        );
    }

    #[test]
    fn nested_unordered_set_diamond_is_linear_and_order_invariant() {
        // S[0] = frozenset(); S[i+1] = frozenset(((0, S[i]), (1, S[i]))) for d = 40:
        // 3 objects per level, 2^40 expanded leaves; reversing arm insertion order must match.
        fn build_set_diamond(depth: usize, reverse_order: bool) -> (CanonArena, NodeId) {
            let mut arena = CanonArena::new();
            let k0 = arena.alloc_node(NodeKind::Int, b"0").unwrap();
            let k1 = arena.alloc_node(NodeKind::Int, b"1").unwrap();
            let mut cur = arena.alloc_node(NodeKind::UnorderedSet, b"frozenset").unwrap();
            arena.set_children(cur, &[]).unwrap();
            for _ in 0..depth {
                let p0 = arena.alloc_node(NodeKind::Sequence, b"tuple").unwrap();
                arena.set_children(p0, &[k0, cur]).unwrap();
                let p1 = arena.alloc_node(NodeKind::Sequence, b"tuple").unwrap();
                arena.set_children(p1, &[k1, cur]).unwrap();
                let next = arena.alloc_node(NodeKind::UnorderedSet, b"frozenset").unwrap();
                if reverse_order {
                    arena.set_children(next, &[p1, p0]).unwrap();
                } else {
                    arena.set_children(next, &[p0, p1]).unwrap();
                }
                cur = next;
            }
            (arena, cur)
        }

        let d = 40usize;
        let (a_fwd, r_fwd) = build_set_diamond(d, false);
        let (a_rev, r_rev) = build_set_diamond(d, true);
        let res_fwd = a_fwd.finalize(r_fwd).unwrap();
        let res_rev = a_rev.finalize(r_rev).unwrap();
        assert_eq!(res_fwd.digest, res_rev.digest);
        assert_eq!(res_fwd.stats.acyclic_nodes, 3 * d + 3);
        assert_eq!(res_fwd.stats.nodes_visited, 2 * (3 * d + 3));

        // Unordered map with cyclic values and acyclic compound keys orders strictly by cached key
        // digests regardless of map insertion order.
        fn build_cyclic_unordered_map(reverse_keys: bool) -> (CanonArena, NodeId) {
            let mut arena = CanonArena::new();
            let m = arena.alloc_node(NodeKind::UnorderedMap, b"dict").unwrap();
            let ka = arena.alloc_node(NodeKind::Str, b"alpha").unwrap();
            let kb = arena.alloc_node(NodeKind::Str, b"beta").unwrap();
            let ea = arena.alloc_node(NodeKind::MapEntry, b"").unwrap();
            let eb = arena.alloc_node(NodeKind::MapEntry, b"").unwrap();
            arena.set_children(ea, &[ka, m]).unwrap();
            arena.set_children(eb, &[kb, ka]).unwrap();
            if reverse_keys {
                arena.set_children(m, &[eb, ea]).unwrap();
            } else {
                arena.set_children(m, &[ea, eb]).unwrap();
            }
            (arena, m)
        }

        let (m1, rm1) = build_cyclic_unordered_map(false);
        let (m2, rm2) = build_cyclic_unordered_map(true);
        let r1 = m1.finalize(rm1).unwrap();
        let r2 = m2.finalize(rm2).unwrap();
        assert_eq!(r1.digest, r2.digest);
        assert!(r1.stats.sort_comparisons > 0);
        assert!(!r1.stats.unordered_cyclic_tie);

        // Two cyclic dataclass-like keys with distinct acyclic label fields and self-loop list
        // fields (`K("a", cyc)` vs `K("b", cyc)`, both mapping to 0): 1-hop acyclic child
        // discrimination resolves order portably with zero tie regardless of insertion order.
        fn build_dc_cyclic_key_map(reverse: bool) -> (CanonArena, NodeId) {
            let mut arena = CanonArena::new();
            let zero = arena.alloc_node(NodeKind::Int, b"0").unwrap();
            let mut make_key = |label: &[u8]| -> NodeId {
                let rec = arena.alloc_node(NodeKind::Record, b"dc:Key").unwrap();
                let f_lbl = arena.alloc_node(NodeKind::NamedField, b"label").unwrap();
                let lbl = arena.alloc_node(NodeKind::Str, label).unwrap();
                let f_cyc = arena.alloc_node(NodeKind::NamedField, b"cyc").unwrap();
                let cyc = arena.alloc_node(NodeKind::Sequence, b"list").unwrap();
                arena.set_children(lbl, &[]).unwrap();
                arena.set_children(f_lbl, &[lbl]).unwrap();
                arena.set_children(cyc, &[cyc]).unwrap();
                arena.set_children(f_cyc, &[cyc]).unwrap();
                arena.set_children(rec, &[f_lbl, f_cyc]).unwrap();
                rec
            };
            let ka = make_key(b"a");
            let kb = make_key(b"b");
            let ea = arena.alloc_node(NodeKind::MapEntry, b"").unwrap();
            let eb = arena.alloc_node(NodeKind::MapEntry, b"").unwrap();
            arena.set_children(ea, &[ka, zero]).unwrap();
            arena.set_children(eb, &[kb, zero]).unwrap();
            let map = arena.alloc_node(NodeKind::UnorderedMap, b"dict").unwrap();
            if reverse {
                arena.set_children(map, &[eb, ea]).unwrap();
            } else {
                arena.set_children(map, &[ea, eb]).unwrap();
            }
            (arena, map)
        }

        let (dm1, rdm1) = build_dc_cyclic_key_map(false);
        let (dm2, rdm2) = build_dc_cyclic_key_map(true);
        let dr1 = dm1.finalize(rdm1).unwrap();
        let dr2 = dm2.finalize(rdm2).unwrap();
        assert!(!dr1.stats.unordered_cyclic_tie);
        assert_eq!(dr1.digest, dr2.digest);

        // Symmetric cyclic keys that tie at 1-hop MUST report `unordered_cyclic_tie = true`
        // rather than silently promoting iteration order into a portable digest.
        let mut sym = CanonArena::new();
        let z = sym.alloc_node(NodeKind::Int, b"0").unwrap();
        let mut make_sym_key = |inner_lbl: &[u8]| -> NodeId {
            let rec = sym.alloc_node(NodeKind::Record, b"dc:DeepKey").unwrap();
            let cyc = sym.alloc_node(NodeKind::Sequence, b"list").unwrap();
            let lbl = sym.alloc_node(NodeKind::Str, inner_lbl).unwrap();
            sym.set_children(lbl, &[]).unwrap();
            sym.set_children(cyc, &[lbl, cyc]).unwrap();
            sym.set_children(rec, &[cyc]).unwrap();
            rec
        };
        let sk1 = make_sym_key(b"a");
        let sk2 = make_sym_key(b"b");
        let se1 = sym.alloc_node(NodeKind::MapEntry, b"").unwrap();
        let se2 = sym.alloc_node(NodeKind::MapEntry, b"").unwrap();
        sym.set_children(se1, &[sk1, z]).unwrap();
        sym.set_children(se2, &[sk2, z]).unwrap();
        let smap = sym.alloc_node(NodeKind::UnorderedMap, b"dict").unwrap();
        sym.set_children(smap, &[se1, se2]).unwrap();
        let sres = sym.finalize(smap).unwrap();
        assert!(sres.stats.unordered_cyclic_tie);

        // Nested unordered cyclic frozenset keys (`F_a={0, K_a}`, `F_b={0, K_b}`): raw child
        // order `[0, K_a]/[K_b, 0]` vs `[K_a, 0]/[0, K_b]` MUST normalize order-independently
        // and BOTH trigger `unordered_cyclic_tie = true` (never silently portable!).
        for flip_raw in [false, true] {
            let mut na = CanonArena::new();
            let zero = na.alloc_node(NodeKind::Int, b"0").unwrap();
            let mut mk_deep = |lbl_b: &[u8]| -> NodeId {
                let rec = na.alloc_node(NodeKind::Record, b"dc:DeepKey").unwrap();
                let cyc = na.alloc_node(NodeKind::Sequence, b"list").unwrap();
                let lbl = na.alloc_node(NodeKind::Str, lbl_b).unwrap();
                na.set_children(lbl, &[]).unwrap();
                na.set_children(cyc, &[lbl, cyc]).unwrap();
                na.set_children(rec, &[cyc]).unwrap();
                rec
            };
            let ka = mk_deep(b"a");
            let kb = mk_deep(b"b");
            let fa = na.alloc_node(NodeKind::UnorderedSet, b"frozenset").unwrap();
            let fb = na.alloc_node(NodeKind::UnorderedSet, b"frozenset").unwrap();
            if flip_raw {
                na.set_children(fa, &[ka, zero]).unwrap();
                na.set_children(fb, &[zero, kb]).unwrap();
            } else {
                na.set_children(fa, &[zero, ka]).unwrap();
                na.set_children(fb, &[kb, zero]).unwrap();
            }
            let entry_a = na.alloc_node(NodeKind::MapEntry, b"").unwrap();
            let entry_b = na.alloc_node(NodeKind::MapEntry, b"").unwrap();
            na.set_children(entry_a, &[fa, zero]).unwrap();
            na.set_children(entry_b, &[fb, zero]).unwrap();
            let outer = na.alloc_node(NodeKind::UnorderedMap, b"dict").unwrap();
            na.set_children(outer, &[entry_a, entry_b]).unwrap();
            let nres = na.finalize(outer).unwrap();
            assert!(nres.stats.unordered_cyclic_tie);
        }

        // Equal acyclic keys (e.g. two distinct `float("nan")` dict keys) paired with cyclic
        // values whose 1-hop discriminators coincide MUST also trigger `unordered_cyclic_tie`.
        let mut nan_a = CanonArena::new();
        let nan1 = nan_a.alloc_node(NodeKind::FloatBits, b"nan").unwrap();
        let nan2 = nan_a.alloc_node(NodeKind::FloatBits, b"nan").unwrap();
        let mut mk_val = |lbl_b: &[u8]| -> NodeId {
            let outer = nan_a.alloc_node(NodeKind::Sequence, b"list").unwrap();
            let inner = nan_a.alloc_node(NodeKind::Sequence, b"list").unwrap();
            let lbl = nan_a.alloc_node(NodeKind::Str, lbl_b).unwrap();
            nan_a.set_children(lbl, &[]).unwrap();
            nan_a.set_children(inner, &[lbl, outer]).unwrap();
            nan_a.set_children(outer, &[inner]).unwrap();
            outer
        };
        let va = mk_val(b"a");
        let vb = mk_val(b"b");
        let ne1 = nan_a.alloc_node(NodeKind::MapEntry, b"").unwrap();
        let ne2 = nan_a.alloc_node(NodeKind::MapEntry, b"").unwrap();
        nan_a.set_children(ne1, &[nan1, va]).unwrap();
        nan_a.set_children(ne2, &[nan2, vb]).unwrap();
        let nmap = nan_a.alloc_node(NodeKind::UnorderedMap, b"dict").unwrap();
        nan_a.set_children(nmap, &[ne1, ne2]).unwrap();
        assert!(nan_a.finalize(nmap).unwrap().stats.unordered_cyclic_tie);

        // N distinct acyclic keys all sharing ONE degree-N cyclic list value MUST scale as
        // O(V + E + N log N) via memoized per-vertex discriminators (NOT Theta(N^2)).
        let n_keys = 500usize;
        let mut lin = CanonArena::new();
        let zero = lin.alloc_node(NodeKind::Int, b"0").unwrap();
        let shared = lin.alloc_node(NodeKind::Sequence, b"list").unwrap();
        let mut shared_children = Vec::with_capacity(n_keys + 1);
        shared_children.push(shared);
        for _ in 0..n_keys {
            shared_children.push(zero);
        }
        lin.set_children(shared, &shared_children).unwrap();
        let mut entries = Vec::with_capacity(n_keys);
        for i in 0..n_keys {
            let k = lin.alloc_node(NodeKind::Str, format!("k{i}").as_bytes()).unwrap();
            let e = lin.alloc_node(NodeKind::MapEntry, b"").unwrap();
            lin.set_children(e, &[k, shared]).unwrap();
            entries.push(e);
        }
        let lmap = lin.alloc_node(NodeKind::UnorderedMap, b"dict").unwrap();
        lin.set_children(lmap, &entries).unwrap();
        let lres = lin.finalize(lmap).unwrap();
        assert!(!lres.stats.unordered_cyclic_tie);
        assert!(
            lres.stats.edges_visited < 20 * n_keys,
            "shared cyclic value discriminator regressed to quadratic: {:?}",
            lres.stats
        );
    }
}
