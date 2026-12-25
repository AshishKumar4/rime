"builtin.module"() <{sym_name = "jit_offload"}> ({
  "func.func"() <{arg_attrs = [{}, {}], function_type = (tensor<4x16x16xf32>, tensor<8x16xf32>) -> tensor<4x16x16xf32>, res_attrs = [{jax.result_info = "result", mhlo.memory_kind = "device"}], sym_name = "main", sym_visibility = "public"}> ({
  ^bb0(%arg15: tensor<4x16x16xf32>, %arg16: tensor<8x16xf32>):
    %24 = "stablehlo.constant"() <{value = dense<0.000000e+00> : tensor<f32>}> : () -> tensor<f32>
    %25 = "stablehlo.broadcast_in_dim"(%24) <{broadcast_dimensions = array<i64>}> : (tensor<f32>) -> tensor<4x8x16xf32>
    %26 = "stablehlo.constant"() <{value = dense<0.000000e+00> : tensor<f32>}> : () -> tensor<f32>
    %27 = "stablehlo.broadcast_in_dim"(%26) <{broadcast_dimensions = array<i64>}> : (tensor<f32>) -> tensor<4x8x16xf32>
    %28 = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
    %29:5 = "stablehlo.while"(%arg15, %28, %arg16, %25, %27) ({
    ^bb0(%arg34: tensor<4x16x16xf32>, %arg35: tensor<i32>, %arg36: tensor<8x16xf32>, %arg37: tensor<4x8x16xf32>, %arg38: tensor<4x8x16xf32>):
      %81 = "stablehlo.constant"() <{value = dense<4> : tensor<i32>}> : () -> tensor<i32>
      %82 = "stablehlo.compare"(%arg35, %81) <{compare_type = #stablehlo<comparison_type SIGNED>, comparison_direction = #stablehlo<comparison_direction LT>}> : (tensor<i32>, tensor<i32>) -> tensor<i1>
      "stablehlo.return"(%82) : (tensor<i1>) -> ()
    }, {
    ^bb0(%arg29: tensor<4x16x16xf32>, %arg30: tensor<i32>, %arg31: tensor<8x16xf32>, %arg32: tensor<4x8x16xf32>, %arg33: tensor<4x8x16xf32>):
      %70 = "func.call"(%arg29, %arg30) <{callee = @dynamic_index_in_dim}> : (tensor<4x16x16xf32>, tensor<i32>) -> tensor<16x16xf32>
      %71 = "stablehlo.dot_general"(%arg31, %70) <{dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]}> : (tensor<8x16xf32>, tensor<16x16xf32>) -> tensor<8x16xf32>
      %72 = "stablehlo.tanh"(%71) : (tensor<8x16xf32>) -> tensor<8x16xf32>
      %73 = "stablehlo.reduce_precision"(%72) <{exponent_bits = 8 : i32, mantissa_bits = 23 : i32}> {mhlo.frontend_attributes = {checkpoint_name.0.kept = ""}} : (tensor<8x16xf32>) -> tensor<8x16xf32>
      %74 = "stablehlo.custom_call"(%73) <{api_version = 1 : i32, backend_config = "", call_target_name = "annotate_device_placement", called_computations = [], has_side_effect = true}> {mhlo.frontend_attributes = {_xla_buffer_placement = "pinned_host"}} : (tensor<8x16xf32>) -> tensor<8x16xf32>
      %75 = "stablehlo.dot_general"(%73, %70) <{dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]}> : (tensor<8x16xf32>, tensor<16x16xf32>) -> tensor<8x16xf32>
      %76 = "stablehlo.sine"(%75) : (tensor<8x16xf32>) -> tensor<8x16xf32>
      %77 = "func.call"(%arg32, %74, %arg30) <{callee = @dynamic_update_index_in_dim}> : (tensor<4x8x16xf32>, tensor<8x16xf32>, tensor<i32>) -> tensor<4x8x16xf32>
      %78 = "func.call"(%arg33, %arg31, %arg30) <{callee = @dynamic_update_index_in_dim_0}> : (tensor<4x8x16xf32>, tensor<8x16xf32>, tensor<i32>) -> tensor<4x8x16xf32>
      %79 = "stablehlo.constant"() <{value = dense<1> : tensor<i32>}> : () -> tensor<i32>
      %80 = "stablehlo.add"(%arg30, %79) : (tensor<i32>, tensor<i32>) -> tensor<i32>
      "stablehlo.return"(%arg29, %80, %76, %77, %78) : (tensor<4x16x16xf32>, tensor<i32>, tensor<8x16xf32>, tensor<4x8x16xf32>, tensor<4x8x16xf32>) -> ()
    }) : (tensor<4x16x16xf32>, tensor<i32>, tensor<8x16xf32>, tensor<4x8x16xf32>, tensor<4x8x16xf32>) -> (tensor<4x16x16xf32>, tensor<i32>, tensor<8x16xf32>, tensor<4x8x16xf32>, tensor<4x8x16xf32>)
    %30 = "stablehlo.constant"() <{value = dense<1.000000e+00> : tensor<f32>}> : () -> tensor<f32>
    %31 = "stablehlo.broadcast_in_dim"(%30) <{broadcast_dimensions = array<i64>}> : (tensor<f32>) -> tensor<8x16xf32>
    %32 = "stablehlo.constant"() <{value = dense<0.000000e+00> : tensor<f32>}> : () -> tensor<f32>
    %33 = "stablehlo.broadcast_in_dim"(%32) <{broadcast_dimensions = array<i64>}> : (tensor<f32>) -> tensor<4x16x16xf32>
    %34 = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
    %35:6 = "stablehlo.while"(%29#3, %29#4, %arg15, %34, %31, %33) ({
    ^bb0(%arg23: tensor<4x8x16xf32>, %arg24: tensor<4x8x16xf32>, %arg25: tensor<4x16x16xf32>, %arg26: tensor<i32>, %arg27: tensor<8x16xf32>, %arg28: tensor<4x16x16xf32>):
      %68 = "stablehlo.constant"() <{value = dense<4> : tensor<i32>}> : () -> tensor<i32>
      %69 = "stablehlo.compare"(%arg26, %68) <{compare_type = #stablehlo<comparison_type SIGNED>, comparison_direction = #stablehlo<comparison_direction LT>}> : (tensor<i32>, tensor<i32>) -> tensor<i1>
      "stablehlo.return"(%69) : (tensor<i1>) -> ()
    }, {
    ^bb0(%arg17: tensor<4x8x16xf32>, %arg18: tensor<4x8x16xf32>, %arg19: tensor<4x16x16xf32>, %arg20: tensor<i32>, %arg21: tensor<8x16xf32>, %arg22: tensor<4x16x16xf32>):
      %36 = "stablehlo.constant"() <{value = dense<4> : tensor<i32>}> : () -> tensor<i32>
      %37 = "stablehlo.subtract"(%36, %arg20) : (tensor<i32>, tensor<i32>) -> tensor<i32>
      %38 = "stablehlo.constant"() <{value = dense<1> : tensor<i32>}> : () -> tensor<i32>
      %39 = "stablehlo.subtract"(%37, %38) : (tensor<i32>, tensor<i32>) -> tensor<i32>
      %40 = "func.call"(%arg17, %39) <{callee = @dynamic_index_in_dim_1}> : (tensor<4x8x16xf32>, tensor<i32>) -> tensor<8x16xf32>
      %41 = "func.call"(%arg18, %39) <{callee = @dynamic_index_in_dim_2}> : (tensor<4x8x16xf32>, tensor<i32>) -> tensor<8x16xf32>
      %42 = "func.call"(%arg19, %39) <{callee = @dynamic_index_in_dim}> : (tensor<4x16x16xf32>, tensor<i32>) -> tensor<16x16xf32>
      %43:4 = "stablehlo.optimization_barrier"(%40, %41, %42, %arg21) : (tensor<8x16xf32>, tensor<8x16xf32>, tensor<16x16xf32>, tensor<8x16xf32>) -> (tensor<8x16xf32>, tensor<8x16xf32>, tensor<16x16xf32>, tensor<8x16xf32>)
      %44 = "stablehlo.dot_general"(%43#1, %43#2) <{dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]}> : (tensor<8x16xf32>, tensor<16x16xf32>) -> tensor<8x16xf32>
      %45 = "stablehlo.tanh"(%44) : (tensor<8x16xf32>) -> tensor<8x16xf32>
      %46 = "stablehlo.constant"() <{value = dense<1.000000e+00> : tensor<f32>}> : () -> tensor<f32>
      %47 = "stablehlo.broadcast_in_dim"(%46) <{broadcast_dimensions = array<i64>}> : (tensor<f32>) -> tensor<8x16xf32>
      %48 = "stablehlo.add"(%47, %45) : (tensor<8x16xf32>, tensor<8x16xf32>) -> tensor<8x16xf32>
      %49 = "stablehlo.constant"() <{value = dense<1.000000e+00> : tensor<f32>}> : () -> tensor<f32>
      %50 = "stablehlo.broadcast_in_dim"(%49) <{broadcast_dimensions = array<i64>}> : (tensor<f32>) -> tensor<8x16xf32>
      %51 = "stablehlo.subtract"(%50, %45) : (tensor<8x16xf32>, tensor<8x16xf32>) -> tensor<8x16xf32>
      %52 = "stablehlo.multiply"(%48, %51) : (tensor<8x16xf32>, tensor<8x16xf32>) -> tensor<8x16xf32>
      %53 = "stablehlo.custom_call"(%43#0) <{api_version = 1 : i32, backend_config = "", call_target_name = "annotate_device_placement", called_computations = [], has_side_effect = true}> {mhlo.frontend_attributes = {_xla_buffer_placement = "device"}} : (tensor<8x16xf32>) -> tensor<8x16xf32>
      %54 = "stablehlo.dot_general"(%53, %43#2) <{dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]}> : (tensor<8x16xf32>, tensor<16x16xf32>) -> tensor<8x16xf32>
      %55 = "stablehlo.cosine"(%54) : (tensor<8x16xf32>) -> tensor<8x16xf32>
      %56 = "stablehlo.multiply"(%43#3, %55) : (tensor<8x16xf32>, tensor<8x16xf32>) -> tensor<8x16xf32>
      %57 = "stablehlo.dot_general"(%56, %53) <{dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [0], rhs_contracting_dimensions = [0]>, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]}> : (tensor<8x16xf32>, tensor<8x16xf32>) -> tensor<16x16xf32>
      %58 = "stablehlo.transpose"(%57) <{permutation = array<i64: 1, 0>}> : (tensor<16x16xf32>) -> tensor<16x16xf32>
      %59 = "stablehlo.dot_general"(%56, %43#2) <{dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [1]>, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]}> : (tensor<8x16xf32>, tensor<16x16xf32>) -> tensor<8x16xf32>
      %60 = "stablehlo.multiply"(%59, %52) : (tensor<8x16xf32>, tensor<8x16xf32>) -> tensor<8x16xf32>
      %61 = "stablehlo.dot_general"(%60, %43#1) <{dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [0], rhs_contracting_dimensions = [0]>, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]}> : (tensor<8x16xf32>, tensor<8x16xf32>) -> tensor<16x16xf32>
      %62 = "stablehlo.transpose"(%61) <{permutation = array<i64: 1, 0>}> : (tensor<16x16xf32>) -> tensor<16x16xf32>
      %63 = "stablehlo.add"(%58, %62) : (tensor<16x16xf32>, tensor<16x16xf32>) -> tensor<16x16xf32>
      %64 = "stablehlo.dot_general"(%60, %43#2) <{dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [1]>, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]}> : (tensor<8x16xf32>, tensor<16x16xf32>) -> tensor<8x16xf32>
      %65 = "func.call"(%arg22, %63, %39) <{callee = @dynamic_update_index_in_dim_3}> : (tensor<4x16x16xf32>, tensor<16x16xf32>, tensor<i32>) -> tensor<4x16x16xf32>
      %66 = "stablehlo.constant"() <{value = dense<1> : tensor<i32>}> : () -> tensor<i32>
      %67 = "stablehlo.add"(%arg20, %66) : (tensor<i32>, tensor<i32>) -> tensor<i32>
      "stablehlo.return"(%arg17, %arg18, %arg19, %67, %64, %65) : (tensor<4x8x16xf32>, tensor<4x8x16xf32>, tensor<4x16x16xf32>, tensor<i32>, tensor<8x16xf32>, tensor<4x16x16xf32>) -> ()
    }) : (tensor<4x8x16xf32>, tensor<4x8x16xf32>, tensor<4x16x16xf32>, tensor<i32>, tensor<8x16xf32>, tensor<4x16x16xf32>) -> (tensor<4x8x16xf32>, tensor<4x8x16xf32>, tensor<4x16x16xf32>, tensor<i32>, tensor<8x16xf32>, tensor<4x16x16xf32>)
    "func.return"(%35#5) : (tensor<4x16x16xf32>) -> ()
  }) : () -> ()
  "func.func"() <{arg_attrs = [{}, {}], function_type = (tensor<4x16x16xf32>, tensor<i32>) -> tensor<16x16xf32>, res_attrs = [{}], sym_name = "dynamic_index_in_dim", sym_visibility = "private"}> ({
  ^bb0(%arg13: tensor<4x16x16xf32>, %arg14: tensor<i32>):
    %20 = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
    %21 = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
    %22 = "stablehlo.dynamic_slice"(%arg13, %arg14, %20, %21) <{slice_sizes = array<i64: 1, 16, 16>}> : (tensor<4x16x16xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x16x16xf32>
    %23 = "stablehlo.reshape"(%22) : (tensor<1x16x16xf32>) -> tensor<16x16xf32>
    "func.return"(%23) : (tensor<16x16xf32>) -> ()
  }) : () -> ()
  "func.func"() <{arg_attrs = [{}, {}, {}], function_type = (tensor<4x8x16xf32>, tensor<8x16xf32>, tensor<i32>) -> tensor<4x8x16xf32>, res_attrs = [{}], sym_name = "dynamic_update_index_in_dim", sym_visibility = "private"}> ({
  ^bb0(%arg10: tensor<4x8x16xf32>, %arg11: tensor<8x16xf32>, %arg12: tensor<i32>):
    %16 = "stablehlo.broadcast_in_dim"(%arg11) <{broadcast_dimensions = array<i64: 1, 2>}> : (tensor<8x16xf32>) -> tensor<1x8x16xf32>
    %17 = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
    %18 = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
    %19 = "stablehlo.dynamic_update_slice"(%arg10, %16, %arg12, %17, %18) : (tensor<4x8x16xf32>, tensor<1x8x16xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x8x16xf32>
    "func.return"(%19) : (tensor<4x8x16xf32>) -> ()
  }) : () -> ()
  "func.func"() <{arg_attrs = [{}, {}, {}], function_type = (tensor<4x8x16xf32>, tensor<8x16xf32>, tensor<i32>) -> tensor<4x8x16xf32>, res_attrs = [{}], sym_name = "dynamic_update_index_in_dim_0", sym_visibility = "private"}> ({
  ^bb0(%arg7: tensor<4x8x16xf32>, %arg8: tensor<8x16xf32>, %arg9: tensor<i32>):
    %12 = "stablehlo.broadcast_in_dim"(%arg8) <{broadcast_dimensions = array<i64: 1, 2>}> : (tensor<8x16xf32>) -> tensor<1x8x16xf32>
    %13 = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
    %14 = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
    %15 = "stablehlo.dynamic_update_slice"(%arg7, %12, %arg9, %13, %14) : (tensor<4x8x16xf32>, tensor<1x8x16xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x8x16xf32>
    "func.return"(%15) : (tensor<4x8x16xf32>) -> ()
  }) : () -> ()
  "func.func"() <{arg_attrs = [{}, {}], function_type = (tensor<4x8x16xf32>, tensor<i32>) -> tensor<8x16xf32>, res_attrs = [{}], sym_name = "dynamic_index_in_dim_1", sym_visibility = "private"}> ({
  ^bb0(%arg5: tensor<4x8x16xf32>, %arg6: tensor<i32>):
    %8 = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
    %9 = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
    %10 = "stablehlo.dynamic_slice"(%arg5, %arg6, %8, %9) <{slice_sizes = array<i64: 1, 8, 16>}> : (tensor<4x8x16xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x8x16xf32>
    %11 = "stablehlo.reshape"(%10) : (tensor<1x8x16xf32>) -> tensor<8x16xf32>
    "func.return"(%11) : (tensor<8x16xf32>) -> ()
  }) : () -> ()
  "func.func"() <{arg_attrs = [{}, {}], function_type = (tensor<4x8x16xf32>, tensor<i32>) -> tensor<8x16xf32>, res_attrs = [{}], sym_name = "dynamic_index_in_dim_2", sym_visibility = "private"}> ({
  ^bb0(%arg3: tensor<4x8x16xf32>, %arg4: tensor<i32>):
    %4 = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
    %5 = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
    %6 = "stablehlo.dynamic_slice"(%arg3, %arg4, %4, %5) <{slice_sizes = array<i64: 1, 8, 16>}> : (tensor<4x8x16xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x8x16xf32>
    %7 = "stablehlo.reshape"(%6) : (tensor<1x8x16xf32>) -> tensor<8x16xf32>
    "func.return"(%7) : (tensor<8x16xf32>) -> ()
  }) : () -> ()
  "func.func"() <{arg_attrs = [{}, {}, {}], function_type = (tensor<4x16x16xf32>, tensor<16x16xf32>, tensor<i32>) -> tensor<4x16x16xf32>, res_attrs = [{}], sym_name = "dynamic_update_index_in_dim_3", sym_visibility = "private"}> ({
  ^bb0(%arg0: tensor<4x16x16xf32>, %arg1: tensor<16x16xf32>, %arg2: tensor<i32>):
    %0 = "stablehlo.broadcast_in_dim"(%arg1) <{broadcast_dimensions = array<i64: 1, 2>}> : (tensor<16x16xf32>) -> tensor<1x16x16xf32>
    %1 = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
    %2 = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
    %3 = "stablehlo.dynamic_update_slice"(%arg0, %0, %arg2, %1, %2) : (tensor<4x16x16xf32>, tensor<1x16x16xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x16x16xf32>
    "func.return"(%3) : (tensor<4x16x16xf32>) -> ()
  }) : () -> ()
}) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()
