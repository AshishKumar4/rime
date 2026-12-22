"builtin.module"() <{sym_name = "jit_composite"}> ({
  "func.func"() <{arg_attrs = [{}, {}], function_type = (tensor<16x19xbf16>, tensor<19x32xbf16>) -> tensor<16x32xbf16>, res_attrs = [{jax.result_info = "result"}], sym_name = "main", sym_visibility = "public"}> ({
  ^bb0(%arg2: tensor<16x19xbf16>, %arg3: tensor<19x32xbf16>):
    %1 = "stablehlo.composite"(%arg2, %arg3) <{composite_attributes = {transpose_a = false, transpose_b = false}, decomposition = @rime.gemm_bf16_leaf, name = "rime.gemm_bf16_leaf", version = 1 : i32}> : (tensor<16x19xbf16>, tensor<19x32xbf16>) -> tensor<16x32xbf16>
    "func.return"(%1) : (tensor<16x32xbf16>) -> ()
  }) : () -> ()
  "func.func"() <{function_type = (tensor<16x19xbf16>, tensor<19x32xbf16>) -> tensor<16x32xbf16>, res_attrs = [{}], sym_name = "rime.gemm_bf16_leaf", sym_visibility = "private"}> ({
  ^bb0(%arg0: tensor<16x19xbf16>, %arg1: tensor<19x32xbf16>):
    %0 = "stablehlo.dot_general"(%arg0, %arg1) <{dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]}> : (tensor<16x19xbf16>, tensor<19x32xbf16>) -> tensor<16x32xbf16>
    "func.return"(%0) : (tensor<16x32xbf16>) -> ()
  }) : () -> ()
}) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()
