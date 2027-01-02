//! The bytes a fitted calibrator is kept as ([`ResidualCalibrator::to_bytes`]): its numbers
//! little-endian in their widths, floats as their bits, names and lists after their counts.
//!
//! This module is extracted to Lean, which proves that what is written reads back as itself
//! (`rust/lean/Rime/Facts/Bytes.lean`). That nothing else is read is `from_bytes`' to hold: it takes
//! only the bytes the calibrator it read is written as.
//!
//! [`ResidualCalibrator::to_bytes`]: crate::bounds::ResidualCalibrator::to_bytes

use crate::gbdt::{GbdtEnsemble, GbdtMember, RegressionTree, TreeNode};

/// The format, first of the bytes: `rimecal1`, little-endian.
const FORMAT: u64 = 0x316c_6163_656d_6972;

/// One fitted cell. A SKU's or a family's own cell leaves the other name empty; a feature count has
/// neither bias nor variance.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Row {
    pub sku: Vec<u8>,
    pub family: Vec<u8>,
    pub bias: f64,
    pub variance: f64,
    pub count: u64,
}

/// A calibrator's fitted state beside its ensemble, each list in its names' order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Fitted {
    pub global_bias: f64,
    pub global_var: f64,
    pub global_count: u64,
    pub min_log_residual: f64,
    pub max_log_residual: f64,
    pub min_gbdt_cell_rows: u64,
    pub skus: Vec<Row>,
    pub families: Vec<Row>,
    pub pairs: Vec<Row>,
    pub feature_counts: Vec<Row>,
}

fn put_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

pub(crate) fn put_f64(out: &mut Vec<u8>, value: f64) {
    put_u64(out, value.to_bits());
}

fn put_text(out: &mut Vec<u8>, text: &[u8]) {
    put_u64(out, text.len() as u64);
    out.extend_from_slice(text);
}

fn put_row(out: &mut Vec<u8>, row: &Row) {
    put_text(out, &row.sku);
    put_text(out, &row.family);
    put_f64(out, row.bias);
    put_f64(out, row.variance);
    put_u64(out, row.count);
}

fn put_rows(out: &mut Vec<u8>, rows: &[Row]) {
    put_u64(out, rows.len() as u64);
    let mut i = 0usize;
    while i < rows.len() {
        put_row(out, &rows[i]);
        i += 1;
    }
}

fn put_node(out: &mut Vec<u8>, node: TreeNode) {
    put_u16(out, node.feature);
    put_u16(out, node.left);
    put_u16(out, node.right);
    put_f64(out, node.value);
}

fn put_tree(out: &mut Vec<u8>, tree: &RegressionTree) {
    put_u64(out, tree.nodes.len() as u64);
    let mut i = 0usize;
    while i < tree.nodes.len() {
        put_node(out, tree.nodes[i]);
        i += 1;
    }
}

fn put_member(out: &mut Vec<u8>, member: &GbdtMember) {
    put_f64(out, member.base_score);
    put_u64(out, member.trees.len() as u64);
    let mut i = 0usize;
    while i < member.trees.len() {
        put_tree(out, &member.trees[i]);
        i += 1;
    }
}

fn put_ensemble(out: &mut Vec<u8>, ensemble: &GbdtEnsemble) {
    put_u64(out, ensemble.feature_dim as u64);
    put_f64(out, ensemble.oob_var);
    put_f64(out, ensemble.min_target);
    put_f64(out, ensemble.max_target);
    put_u64(out, ensemble.members.len() as u64);
    let mut i = 0usize;
    while i < ensemble.members.len() {
        put_member(out, &ensemble.members[i]);
        i += 1;
    }
}

/// The bytes of a fitted calibrator.
pub(crate) fn encode(fitted: &Fitted, ensemble: Option<&GbdtEnsemble>) -> Vec<u8> {
    let mut out = Vec::new();
    put_u64(&mut out, FORMAT);
    put_f64(&mut out, fitted.global_bias);
    put_f64(&mut out, fitted.global_var);
    put_u64(&mut out, fitted.global_count);
    put_f64(&mut out, fitted.min_log_residual);
    put_f64(&mut out, fitted.max_log_residual);
    put_u64(&mut out, fitted.min_gbdt_cell_rows);
    put_rows(&mut out, &fitted.skus);
    put_rows(&mut out, &fitted.families);
    put_rows(&mut out, &fitted.pairs);
    put_rows(&mut out, &fitted.feature_counts);
    match ensemble {
        Some(ensemble) => {
            put_u64(&mut out, 1);
            put_ensemble(&mut out, ensemble);
        }
        None => put_u64(&mut out, 0),
    }
    out
}

// Each reader below takes the place it reads from and returns the value there and the place after
// it, or `None` where the bytes end first.

fn read_u16(bytes: &[u8], at: usize) -> Option<(u16, usize)> {
    if bytes.len() - at < 2 {
        return None;
    }
    Some((u16::from_le_bytes([bytes[at], bytes[at + 1]]), at + 2))
}

fn read_u64(bytes: &[u8], at: usize) -> Option<(u64, usize)> {
    if bytes.len() - at < 8 {
        return None;
    }
    let value = u64::from_le_bytes([
        bytes[at],
        bytes[at + 1],
        bytes[at + 2],
        bytes[at + 3],
        bytes[at + 4],
        bytes[at + 5],
        bytes[at + 6],
        bytes[at + 7],
    ]);
    Some((value, at + 8))
}

pub(crate) fn read_f64(bytes: &[u8], at: usize) -> Option<(f64, usize)> {
    let (bits, at) = read_u64(bytes, at)?;
    Some((f64::from_bits(bits), at))
}

/// Dimensions and output bound of the graph residual. The existing
/// `rimerk1\0` wire stores these before the first matrix, with the matrix
/// extents (and therefore the weight count) determined by the dimensions.
const RANKER_FORMAT: u64 = 0x0031_6b72_656d_6972;

pub(crate) struct RankerHeader {
    pub nodes: u64,
    pub globals: u64,
    pub hidden: u64,
    pub layers: u64,
    pub bound: f64,
}

pub(crate) fn put_header(out: &mut Vec<u8>, header: &RankerHeader) {
    put_u64(out, RANKER_FORMAT);
    put_u64(out, header.nodes);
    put_u64(out, header.globals);
    put_u64(out, header.hidden);
    put_u64(out, header.layers);
    put_f64(out, header.bound);
}

pub(crate) fn put_weights(out: &mut Vec<u8>, values: &[f64]) {
    let mut index = 0usize;
    while index < values.len() {
        put_f64(out, values[index]);
        index += 1;
    }
}

pub(crate) fn read_header(bytes: &[u8]) -> Option<(RankerHeader, usize)> {
    let (format, at) = read_u64(bytes, 0)?;
    if format != RANKER_FORMAT {
        return None;
    }
    let (nodes, at) = read_u64(bytes, at)?;
    let (globals, at) = read_u64(bytes, at)?;
    let (hidden, at) = read_u64(bytes, at)?;
    let (layers, at) = read_u64(bytes, at)?;
    let (bound, at) = read_f64(bytes, at)?;
    Some((RankerHeader { nodes, globals, hidden, layers, bound }, at))
}

pub(crate) fn read_weights(bytes: &[u8], mut at: usize, count: u64) -> Option<(Vec<f64>, usize)> {
    let mut values = Vec::new();
    let mut index = 0u64;
    while index < count {
        match read_f64(bytes, at) {
            Some((value, next)) => {
                values.push(value);
                at = next;
            }
            None => return None,
        }
        index += 1;
    }
    Some((values, at))
}

fn read_text(bytes: &[u8], at: usize) -> Option<(Vec<u8>, usize)> {
    let (len, at) = read_u64(bytes, at)?;
    if len > (bytes.len() - at) as u64 {
        return None;
    }
    let end = at + len as usize;
    Some((bytes[at..end].to_vec(), end))
}

fn read_row(bytes: &[u8], at: usize) -> Option<(Row, usize)> {
    let (sku, at) = read_text(bytes, at)?;
    let (family, at) = read_text(bytes, at)?;
    let (bias, at) = read_f64(bytes, at)?;
    let (variance, at) = read_f64(bytes, at)?;
    let (count, at) = read_u64(bytes, at)?;
    Some((
        Row {
            sku,
            family,
            bias,
            variance,
            count,
        },
        at,
    ))
}

fn read_rows(bytes: &[u8], at: usize) -> Option<(Vec<Row>, usize)> {
    let (len, mut at) = read_u64(bytes, at)?;
    let mut rows = Vec::new();
    let mut i = 0u64;
    while i < len {
        match read_row(bytes, at) {
            Some((row, next)) => {
                rows.push(row);
                at = next;
            }
            None => return None,
        }
        i += 1;
    }
    Some((rows, at))
}

fn read_node(bytes: &[u8], at: usize) -> Option<(TreeNode, usize)> {
    let (feature, at) = read_u16(bytes, at)?;
    let (left, at) = read_u16(bytes, at)?;
    let (right, at) = read_u16(bytes, at)?;
    let (value, at) = read_f64(bytes, at)?;
    Some((
        TreeNode {
            feature,
            left,
            right,
            value,
        },
        at,
    ))
}

fn read_tree(bytes: &[u8], at: usize) -> Option<(RegressionTree, usize)> {
    let (len, mut at) = read_u64(bytes, at)?;
    let mut nodes = Vec::new();
    let mut i = 0u64;
    while i < len {
        match read_node(bytes, at) {
            Some((node, next)) => {
                nodes.push(node);
                at = next;
            }
            None => return None,
        }
        i += 1;
    }
    Some((RegressionTree { nodes }, at))
}

fn read_member(bytes: &[u8], at: usize) -> Option<(GbdtMember, usize)> {
    let (base_score, at) = read_f64(bytes, at)?;
    let (len, mut at) = read_u64(bytes, at)?;
    let mut trees = Vec::new();
    let mut i = 0u64;
    while i < len {
        match read_tree(bytes, at) {
            Some((tree, next)) => {
                trees.push(tree);
                at = next;
            }
            None => return None,
        }
        i += 1;
    }
    Some((GbdtMember { base_score, trees }, at))
}

fn read_ensemble(bytes: &[u8], at: usize) -> Option<(GbdtEnsemble, usize)> {
    let (feature_dim, at) = read_u64(bytes, at)?;
    if feature_dim > u64::from(u16::MAX) {
        return None;
    }
    let (oob_var, at) = read_f64(bytes, at)?;
    let (min_target, at) = read_f64(bytes, at)?;
    let (max_target, at) = read_f64(bytes, at)?;
    let (len, mut at) = read_u64(bytes, at)?;
    let mut members = Vec::new();
    let mut i = 0u64;
    while i < len {
        match read_member(bytes, at) {
            Some((member, next)) => {
                members.push(member);
                at = next;
            }
            None => return None,
        }
        i += 1;
    }
    Some((
        GbdtEnsemble {
            feature_dim: feature_dim as usize,
            oob_var,
            min_target,
            max_target,
            members,
        },
        at,
    ))
}

fn read_fitted(bytes: &[u8], at: usize) -> Option<(Fitted, usize)> {
    let (global_bias, at) = read_f64(bytes, at)?;
    let (global_var, at) = read_f64(bytes, at)?;
    let (global_count, at) = read_u64(bytes, at)?;
    let (min_log_residual, at) = read_f64(bytes, at)?;
    let (max_log_residual, at) = read_f64(bytes, at)?;
    let (min_gbdt_cell_rows, at) = read_u64(bytes, at)?;
    let (skus, at) = read_rows(bytes, at)?;
    let (families, at) = read_rows(bytes, at)?;
    let (pairs, at) = read_rows(bytes, at)?;
    let (feature_counts, at) = read_rows(bytes, at)?;
    Some((
        Fitted {
            global_bias,
            global_var,
            global_count,
            min_log_residual,
            max_log_residual,
            min_gbdt_cell_rows,
            skus,
            families,
            pairs,
            feature_counts,
        },
        at,
    ))
}

fn read_optional_ensemble(bytes: &[u8], at: usize) -> Option<(Option<GbdtEnsemble>, usize)> {
    let (given, at) = read_u64(bytes, at)?;
    if given == 0 {
        Some((None, at))
    } else {
        let (ensemble, at) = read_ensemble(bytes, at)?;
        Some((Some(ensemble), at))
    }
}

/// What [`encode`] wrote, where `bytes` are all of it.
pub(crate) fn decode(bytes: &[u8]) -> Option<(Fitted, Option<GbdtEnsemble>)> {
    let (format, at) = read_u64(bytes, 0)?;
    if format != FORMAT {
        return None;
    }
    let (fitted, at) = read_fitted(bytes, at)?;
    let (ensemble, at) = read_optional_ensemble(bytes, at)?;
    if at == bytes.len() {
        Some((fitted, ensemble))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bounds::{FitConfig, ResidualCalibrator, ResidualObservation};
    use crate::gbdt::{GbdtConfig, RESIDUAL_FEATURE_COUNT, RIME_PRICED_FEATURE_IDX};

    /// Two SKUs and families, one cell deep enough to learn splits in.
    fn fitted(trees: usize) -> ResidualCalibrator {
        let observations: Vec<ResidualObservation> = (0..24)
            .map(|row| {
                let slow = row % 2 == 1;
                let mut features = vec![0.0f64; RESIDUAL_FEATURE_COUNT];
                features[13] = if slow { 0.92 } else { 0.15 };
                features[10] = f64::from(row) * 0.01;
                features[RIME_PRICED_FEATURE_IDX] = 1.0;
                ResidualObservation {
                    sku: if row < 20 { "b200" } else { "h100" }.into(),
                    family: if row % 5 == 0 { "norm" } else { "gemm" }.into(),
                    physics_seconds: 1.0e-4,
                    observed_seconds: if slow { 1.65e-4 } else { 0.85e-4 } + f64::from(row) * 1e-7,
                    features: Some(features),
                    base_is_rime: true,
                    group_id: Some(format!("shape_{}", row / 2)),
                }
            })
            .collect();
        let gbdt = GbdtConfig {
            num_members: 2,
            max_trees: trees,
            min_samples_leaf: 2,
            ..GbdtConfig::default()
        };
        let config = FitConfig {
            gbdt,
            ..FitConfig::default()
        };
        ResidualCalibrator::fit(&observations, &config).unwrap()
    }

    #[test]
    fn a_calibrator_reads_back_from_its_bytes() {
        let calibrator = fitted(40);
        assert!(calibrator.has_learned_gbdt() && calibrator.pair_cells_len() == 4);
        for calibrator in [calibrator, ResidualCalibrator::pure_physics()] {
            let bytes = calibrator.to_bytes();
            let read = ResidualCalibrator::from_bytes(&bytes).unwrap();
            assert_eq!(read, calibrator);
            assert_eq!(read.to_bytes(), bytes);
            // Where no cell was fitted, what is predicted rests on what is derived from those that were.
            for sku in [None, Some("b200"), Some("unseen")] {
                for family in [None, Some("gemm"), Some("unseen")] {
                    assert_eq!(
                        read.predict(1e-4, sku, family).unwrap(),
                        calibrator.predict(1e-4, sku, family).unwrap()
                    );
                }
            }
        }
    }

    #[test]
    fn no_other_bytes_are_read() {
        let bytes = fitted(1).to_bytes();
        for end in 0..bytes.len() {
            assert!(ResidualCalibrator::from_bytes(&bytes[..end]).is_err(), "{end} bytes");
        }
        assert!(ResidualCalibrator::from_bytes(&[bytes.as_slice(), &[0]].concat()).is_err());
        // A changed byte is refused, or is another calibrator's.
        for at in 0..bytes.len() {
            let mut changed = bytes.clone();
            changed[at] ^= 0x81;
            if let Ok(read) = ResidualCalibrator::from_bytes(&changed) {
                assert_eq!(read.to_bytes(), changed, "byte {at}");
            }
        }

        let (state, ensemble) = decode(&bytes).unwrap();
        let refuses = |change: &dyn Fn(&mut Fitted)| {
            let mut state = state.clone();
            change(&mut state);
            ResidualCalibrator::from_bytes(&encode(&state, ensemble.as_ref())).is_err()
        };
        assert!(!refuses(&|_| ()));
        assert!(refuses(&|state| state.pairs.reverse()));
        assert!(refuses(&|state| state.skus.push(state.skus[0].clone())));
        assert!(refuses(&|state| state.skus[0].family = b"gemm".into()));
        assert!(refuses(&|state| state.feature_counts[0].bias = 1.0));
        assert!(refuses(&|state| state.skus[0].sku = vec![0xff]));
        assert!(refuses(&|state| state.global_var = -1.0));
        // An ensemble that learned no split is not kept, so none is written.
        let leaves = GbdtEnsemble {
            members: vec![GbdtMember {
                base_score: 0.5,
                trees: Vec::new(),
            }],
            ..ensemble.clone().unwrap()
        };
        assert!(ResidualCalibrator::from_bytes(&encode(&state, Some(&leaves))).is_err());
    }
}
