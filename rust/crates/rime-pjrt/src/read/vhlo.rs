//! The VHLO dialect's operations, attributes and types as its bytecode stores them, from StableHLO 1.27.3
//! (`VhloOps.td`, `VhloEnums.td`, `VhloBytecode.cpp`). StableHLO never changes a version of an operation, only
//! adds newer ones, so what is here stays true.

/// The properties of each operation that has some, in the order they are stored: that of their names.
const PROPERTIES: &[(&str, &[&str])] = &[
    ("all_gather_v1", &["all_gather_dim", "channel_id", "replica_groups", "use_global_device_ids"]),
    ("all_gather_v2", &["all_gather_dim", "channel_id", "replica_groups", "use_global_device_ids"]),
    ("all_reduce_v1", &["channel_id", "replica_groups", "use_global_device_ids"]),
    ("all_reduce_v2", &["channel_id", "replica_groups", "use_global_device_ids"]),
    ("all_to_all_v1", &[
        "channel_id", "concat_dimension", "replica_groups", "split_count", "split_dimension",
    ]),
    ("all_to_all_v2", &[
        "channel_id", "concat_dimension", "replica_groups", "split_count", "split_dimension",
    ]),
    ("batch_norm_grad_v1", &["epsilon", "feature_index"]),
    ("batch_norm_inference_v1", &["epsilon", "feature_index"]),
    ("batch_norm_training_v1", &["epsilon", "feature_index"]),
    ("broadcast_in_dim_v1", &["broadcast_dimensions"]),
    ("broadcast_v1", &["broadcast_sizes"]),
    ("call_v1", &["callee"]),
    ("cbrt_v2", &["result_accuracy"]),
    ("cholesky_v1", &["lower"]),
    ("collective_broadcast_v1", &["channel_id", "replica_groups"]),
    ("collective_broadcast_v2", &["channel_id", "has_dynamic_root", "replica_groups"]),
    ("collective_permute_v1", &["channel_id", "source_target_pairs"]),
    ("collective_reduce_v1", &["channel_id", "has_dynamic_root", "replica_groups", "use_global_device_ids"]),
    ("compare_v1", &["compare_type", "comparison_direction"]),
    ("composite_v1", &["composite_attributes", "decomposition", "name", "version"]),
    ("composite_v2", &["composite_attributes", "decomposition", "name", "version"]),
    ("concatenate_v1", &["dimension"]),
    ("constant_v1", &["value"]),
    ("convolution_v1", &[
        "batch_group_count", "feature_group_count", "input_batch_dimension", "input_feature_dimension",
        "input_spatial_dimensions", "kernel_input_feature_dimension", "kernel_output_feature_dimension",
        "kernel_spatial_dimensions", "lhs_dilation", "output_batch_dimension", "output_feature_dimension",
        "output_spatial_dimensions", "padding", "precision_config", "rhs_dilation", "window_reversal",
        "window_strides",
    ]),
    ("cosine_v2", &["result_accuracy"]),
    ("custom_call_v1", &[
        "api_version", "backend_config", "call_target_name", "called_computations", "has_side_effect",
        "operand_layouts", "output_operand_aliases", "result_layouts",
    ]),
    ("custom_call_v2", &[
        "api_version", "backend_config", "call_target_name", "called_computations", "has_side_effect",
        "operand_layouts", "output_operand_aliases", "result_layouts", "result_tilings",
    ]),
    ("dot_general_v1", &[
        "lhs_batching_dimensions", "lhs_contracting_dimensions", "precision_config",
        "rhs_batching_dimensions", "rhs_contracting_dimensions",
    ]),
    ("dot_general_v2", &[
        "accumulation_type", "allow_imprecise_accumulation", "lhs_batching_dimensions",
        "lhs_component_count", "lhs_contracting_dimensions", "lhs_precision_type",
        "num_primitive_operations", "precision_config", "rhs_batching_dimensions", "rhs_component_count",
        "rhs_contracting_dimensions", "rhs_precision_type",
    ]),
    ("dot_general_v3", &[
        "accumulation_type", "allow_imprecise_accumulation", "block_scaling_config",
        "lhs_batching_dimensions", "lhs_component_count", "lhs_contracting_dimensions",
        "lhs_precision_type", "num_primitive_operations", "precision_config", "rhs_batching_dimensions",
        "rhs_component_count", "rhs_contracting_dimensions", "rhs_precision_type", "sparsity_config",
    ]),
    ("dot_v1", &["precision_config"]),
    ("dynamic_broadcast_in_dim_v1", &[
        "broadcast_dimensions", "known_expanding_dimensions", "known_nonexpanding_dimensions",
    ]),
    ("dynamic_conv_v1", &[
        "batch_group_count", "feature_group_count", "input_batch_dimension", "input_feature_dimension",
        "input_spatial_dimensions", "kernel_input_feature_dimension", "kernel_output_feature_dimension",
        "kernel_spatial_dimensions", "lhs_dilation", "output_batch_dimension", "output_feature_dimension",
        "output_spatial_dimensions", "padding", "precision_config", "rhs_dilation", "window_reversal",
        "window_strides",
    ]),
    ("dynamic_conv_v2", &[
        "batch_group_count", "feature_group_count", "input_batch_dimension", "input_feature_dimension",
        "input_spatial_dimensions", "kernel_input_feature_dimension", "kernel_output_feature_dimension",
        "kernel_spatial_dimensions", "lhs_dilation", "output_batch_dimension", "output_feature_dimension",
        "output_spatial_dimensions", "precision_config", "rhs_dilation", "window_reversal",
        "window_strides",
    ]),
    ("dynamic_gather_v1", &[
        "collapsed_slice_dims", "index_vector_dim", "indices_are_sorted", "offset_dims", "start_index_map",
    ]),
    ("dynamic_gather_v2", &[
        "collapsed_slice_dims", "index_vector_dim", "indices_are_sorted", "offset_dims",
        "operand_batching_dims", "start_index_map", "start_indices_batching_dims",
    ]),
    ("dynamic_iota_v1", &["iota_dimension"]),
    ("dynamic_slice_v1", &["slice_sizes"]),
    ("einsum_v1", &["einsum_config"]),
    ("exp2_v1", &["result_accuracy"]),
    ("exponential_minus_one_v2", &["result_accuracy"]),
    ("exponential_v2", &["result_accuracy"]),
    ("fft_v1", &["fft_length", "fft_type"]),
    ("func_v1", &["arg_attrs", "function_type", "res_attrs", "sym_name", "sym_visibility"]),
    ("gather_v1", &[
        "collapsed_slice_dims", "index_vector_dim", "indices_are_sorted", "offset_dims", "slice_sizes",
        "start_index_map",
    ]),
    ("gather_v2", &[
        "collapsed_slice_dims", "index_vector_dim", "indices_are_sorted", "offset_dims",
        "operand_batching_dims", "slice_sizes", "start_index_map", "start_indices_batching_dims",
    ]),
    ("get_dimension_size_v1", &["dimension"]),
    ("get_tuple_element_v1", &["index"]),
    ("infeed_v1", &["infeed_config", "layout"]),
    ("iota_v1", &["iota_dimension"]),
    ("log2_v1", &["result_accuracy"]),
    ("log_plus_one_v2", &["result_accuracy"]),
    ("log_v2", &["result_accuracy"]),
    ("logistic_v2", &["result_accuracy"]),
    ("map_v1", &["dimensions"]),
    ("outfeed_v1", &["outfeed_config"]),
    ("pad_v1", &["edge_padding_high", "edge_padding_low", "interior_padding"]),
    ("recv_v1", &["channel_id", "channel_type", "is_host_transfer"]),
    ("recv_v2", &["channel_id", "channel_type", "is_host_transfer", "source_target_pairs"]),
    ("reduce_precision_v1", &["exponent_bits", "mantissa_bits"]),
    ("reduce_scatter_v1", &["channel_id", "replica_groups", "scatter_dimension", "use_global_device_ids"]),
    ("reduce_v1", &["dimensions"]),
    ("reduce_window_v1", &[
        "base_dilations", "padding", "window_dilations", "window_dimensions", "window_strides",
    ]),
    ("reverse_v1", &["dimensions"]),
    ("rng_bit_generator_v1", &["rng_algorithm"]),
    ("rng_v1", &["rng_distribution"]),
    ("rsqrt_v2", &["result_accuracy"]),
    ("scatter_v1", &[
        "index_vector_dim", "indices_are_sorted", "inserted_window_dims", "scatter_dims_to_operand_dims",
        "unique_indices", "update_window_dims",
    ]),
    ("scatter_v2", &[
        "index_vector_dim", "indices_are_sorted", "input_batching_dims", "inserted_window_dims",
        "scatter_dims_to_operand_dims", "scatter_indices_batching_dims", "unique_indices",
        "update_window_dims",
    ]),
    ("select_and_scatter_v1", &["padding", "window_dimensions", "window_strides"]),
    ("send_v1", &["channel_id", "channel_type", "is_host_transfer"]),
    ("send_v2", &["channel_id", "channel_type", "is_host_transfer", "source_target_pairs"]),
    ("set_dimension_size_v1", &["dimension"]),
    ("sine_v2", &["result_accuracy"]),
    ("slice_v1", &["limit_indices", "start_indices", "strides"]),
    ("sort_v1", &["dimension", "is_stable"]),
    ("sqrt_v2", &["result_accuracy"]),
    ("tan_v2", &["result_accuracy"]),
    ("tanh_v2", &["result_accuracy"]),
    ("torch_index_select_v1", &["batch_dims", "dim"]),
    ("transpose_v1", &["permutation"]),
    ("triangular_solve_v1", &["left_side", "lower", "transpose_a", "unit_diagonal"]),
    ("unary_einsum_v1", &["einsum_config"]),
];

/// The names of the properties that VHLO operation `name` stores.
pub(super) fn properties(name: &str) -> Option<&'static [&'static str]> {
    let at = PROPERTIES.binary_search_by(|(known, _)| known.cmp(&name)).ok()?;
    Some(PROPERTIES[at].1)
}

/// `name` without its version, and that version.
pub(super) fn unversioned(name: &str) -> Option<(&str, u32)> {
    let (name, version) = name.rsplit_once("_v")?;
    Some((name, version.parse().ok()?))
}

/// An attribute's cases, in the order of their numbers from `first`.
struct Enumeration {
    first: u64,
    cases: &'static [&'static str],
}

/// The enumeration that attributes of code `code` choose from.
const fn enumeration(code: u64) -> Option<Enumeration> {
    let (first, cases): (u64, &[&str]) = match code {
        3 => (0, &["EQ", "NE", "GE", "GT", "LE", "LT"]),
        4 => (0, &["NOTYPE", "FLOAT", "TOTALORDER", "SIGNED", "UNSIGNED", "WEAKORDER"]),
        5 => (0, &[
            "API_VERSION_UNSPECIFIED", "API_VERSION_ORIGINAL", "API_VERSION_STATUS_RETURNING",
            "API_VERSION_STATUS_RETURNING_UNIFIED", "API_VERSION_TYPED_FFI",
        ]),
        7 => (0, &["FFT", "IFFT", "RFFT", "IRFFT"]),
        11 => (0, &["DEFAULT", "HIGH", "HIGHEST"]),
        12 => (0, &["DEFAULT", "THREE_FRY", "PHILOX"]),
        13 => (1, &["UNIFORM", "NORMAL"]),
        16 => (0, &["TRANSPOSE_INVALID", "NO_TRANSPOSE", "TRANSPOSE", "ADJOINT"]),
        19 => (0, &["DEFAULT", "HIGHEST", "TOLERANCE"]),
        _ => return None,
    };
    Some(Enumeration { first, cases })
}

/// Whether attributes of code `code` are a case of an enumeration.
pub(super) const fn is_enumeration(code: u64) -> bool {
    enumeration(code).is_some()
}

/// Case `val` of the enumeration that attributes of code `code` choose from.
pub(super) fn case(code: u64, val: u64) -> Option<&'static str> {
    let Enumeration { first, cases } = enumeration(code)?;
    cases.get(usize::try_from(val.checked_sub(first)?).ok()?).copied()
}

/// The element type of code `code`, by its MLIR name.
pub(super) const fn element(code: u64) -> Option<&'static str> {
    Some(match code {
        0 => "i1",
        2 => "bf16",
        3 => "f16",
        4 => "f32",
        5 => "f64",
        6 => "f8E4M3FN",
        7 => "f8E5M2",
        9 => "index",
        10 => "i4",
        11 => "i8",
        12 => "i16",
        13 => "i32",
        14 => "i64",
        15 => "ui4",
        16 => "ui8",
        17 => "ui16",
        18 => "ui32",
        19 => "ui64",
        27 => "f8E4M3FNUZ",
        28 => "f8E5M2FNUZ",
        29 => "f8E4M3B11FNUZ",
        31 => "i2",
        32 => "ui2",
        34 => "tf32",
        35 => "f8E4M3",
        36 => "f8E3M4",
        37 => "f4E2M1FN",
        38 => "f6E2M3FN",
        39 => "f6E3M2FN",
        40 => "f8E8M0FNU",
        43 => "f8E5M3FNU",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_is_in_order() {
        assert!(PROPERTIES.is_sorted_by(|(a, _), (b, _)| a < b));
        assert!(PROPERTIES.iter().all(|(_, stored)| stored.is_sorted_by(|a, b| a < b)));
        assert!(PROPERTIES.iter().all(|(name, _)| unversioned(name).is_some()));
    }
}
