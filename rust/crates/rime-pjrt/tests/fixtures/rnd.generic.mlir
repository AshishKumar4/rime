"builtin.module"() <{sym_name = "jit_rnd"}> ({
  "func.func"() <{arg_attrs = [{}], function_type = (tensor<2xui32>) -> tensor<4xf32>, res_attrs = [{jax.result_info = "result"}], sym_name = "main", sym_visibility = "public"}> ({
  ^bb0(%arg21: tensor<2xui32>):
    %106 = "stablehlo.constant"() <{value = dense<0.000000e+00> : tensor<f32>}> : () -> tensor<f32>
    %107 = "stablehlo.constant"() <{value = dense<1.000000e+00> : tensor<f32>}> : () -> tensor<f32>
    %108 = "func.call"(%arg21, %106, %107) <{callee = @_uniform}> : (tensor<2xui32>, tensor<f32>, tensor<f32>) -> tensor<4xf32>
    "func.return"(%108) : (tensor<4xf32>) -> ()
  }) : () -> ()
  "func.func"() <{arg_attrs = [{}, {}, {}], function_type = (tensor<2xui32>, tensor<f32>, tensor<f32>) -> tensor<4xf32>, res_attrs = [{}], sym_name = "_uniform", sym_visibility = "private"}> ({
  ^bb0(%arg0: tensor<2xui32>, %arg1: tensor<f32>, %arg2: tensor<f32>):
    %0 = "stablehlo.convert"(%arg1) : (tensor<f32>) -> tensor<f32>
    %1 = "stablehlo.convert"(%arg2) : (tensor<f32>) -> tensor<f32>
    %2 = "stablehlo.broadcast_in_dim"(%0) <{broadcast_dimensions = array<i64>}> : (tensor<f32>) -> tensor<1xf32>
    %3 = "stablehlo.broadcast_in_dim"(%1) <{broadcast_dimensions = array<i64>}> : (tensor<f32>) -> tensor<1xf32>
    %4 = "stablehlo.slice"(%arg0) <{limit_indices = array<i64: 1>, start_indices = array<i64: 0>, strides = array<i64: 1>}> : (tensor<2xui32>) -> tensor<1xui32>
    %5 = "stablehlo.reshape"(%4) : (tensor<1xui32>) -> tensor<ui32>
    %6 = "stablehlo.slice"(%arg0) <{limit_indices = array<i64: 2>, start_indices = array<i64: 1>, strides = array<i64: 1>}> : (tensor<2xui32>) -> tensor<1xui32>
    %7 = "stablehlo.reshape"(%6) : (tensor<1xui32>) -> tensor<ui32>
    %8 = "stablehlo.iota"() <{iota_dimension = 0 : i64}> : () -> tensor<4xui64>
    %9 = "stablehlo.constant"() <{value = dense<1> : tensor<ui64>}> : () -> tensor<ui64>
    %10 = "stablehlo.broadcast_in_dim"(%9) <{broadcast_dimensions = array<i64>}> : (tensor<ui64>) -> tensor<4xui64>
    %11 = "stablehlo.multiply"(%10, %8) : (tensor<4xui64>, tensor<4xui64>) -> tensor<4xui64>
    %12 = "stablehlo.constant"() <{value = dense<32> : tensor<ui64>}> : () -> tensor<ui64>
    %13 = "stablehlo.broadcast_in_dim"(%12) <{broadcast_dimensions = array<i64>}> : (tensor<ui64>) -> tensor<4xui64>
    %14 = "stablehlo.shift_right_logical"(%11, %13) : (tensor<4xui64>, tensor<4xui64>) -> tensor<4xui64>
    %15 = "stablehlo.convert"(%11) : (tensor<4xui64>) -> tensor<4xui32>
    %16 = "stablehlo.convert"(%14) : (tensor<4xui64>) -> tensor<4xui32>
    %17 = "stablehlo.constant"() <{value = dense<[13, 15, 26, 6]> : tensor<4xui32>}> : () -> tensor<4xui32>
    %18 = "stablehlo.constant"() <{value = dense<[17, 29, 16, 24]> : tensor<4xui32>}> : () -> tensor<4xui32>
    %19 = "stablehlo.xor"(%5, %7) : (tensor<ui32>, tensor<ui32>) -> tensor<ui32>
    %20 = "stablehlo.constant"() <{value = dense<466688986> : tensor<ui32>}> : () -> tensor<ui32>
    %21 = "stablehlo.xor"(%19, %20) : (tensor<ui32>, tensor<ui32>) -> tensor<ui32>
    %22 = "stablehlo.broadcast_in_dim"(%5) <{broadcast_dimensions = array<i64>}> : (tensor<ui32>) -> tensor<4xui32>
    %23 = "stablehlo.add"(%16, %22) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
    %24 = "stablehlo.broadcast_in_dim"(%7) <{broadcast_dimensions = array<i64>}> : (tensor<ui32>) -> tensor<4xui32>
    %25 = "stablehlo.add"(%15, %24) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
    %26 = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
    %27 = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
    %28:9 = "stablehlo.while"(%27, %26, %23, %25, %7, %21, %5, %17, %18) ({
    ^bb0(%arg12: tensor<i32>, %arg13: tensor<i32>, %arg14: tensor<4xui32>, %arg15: tensor<4xui32>, %arg16: tensor<ui32>, %arg17: tensor<ui32>, %arg18: tensor<ui32>, %arg19: tensor<4xui32>, %arg20: tensor<4xui32>):
      %104 = "stablehlo.constant"() <{value = dense<5> : tensor<i32>}> : () -> tensor<i32>
      %105 = "stablehlo.compare"(%arg12, %104) <{compare_type = #stablehlo<comparison_type SIGNED>, comparison_direction = #stablehlo<comparison_direction LT>}> : (tensor<i32>, tensor<i32>) -> tensor<i1>
      "stablehlo.return"(%105) : (tensor<i1>) -> ()
    }, {
    ^bb0(%arg3: tensor<i32>, %arg4: tensor<i32>, %arg5: tensor<4xui32>, %arg6: tensor<4xui32>, %arg7: tensor<ui32>, %arg8: tensor<ui32>, %arg9: tensor<ui32>, %arg10: tensor<4xui32>, %arg11: tensor<4xui32>):
      %47 = "stablehlo.constant"() <{value = dense<1> : tensor<i32>}> : () -> tensor<i32>
      %48 = "stablehlo.add"(%arg4, %47) : (tensor<i32>, tensor<i32>) -> tensor<i32>
      %49 = "stablehlo.slice"(%arg10) <{limit_indices = array<i64: 1>, start_indices = array<i64: 0>, strides = array<i64: 1>}> : (tensor<4xui32>) -> tensor<1xui32>
      %50 = "stablehlo.reshape"(%49) : (tensor<1xui32>) -> tensor<ui32>
      %51 = "stablehlo.slice"(%arg10) <{limit_indices = array<i64: 2>, start_indices = array<i64: 1>, strides = array<i64: 1>}> : (tensor<4xui32>) -> tensor<1xui32>
      %52 = "stablehlo.reshape"(%51) : (tensor<1xui32>) -> tensor<ui32>
      %53 = "stablehlo.slice"(%arg10) <{limit_indices = array<i64: 3>, start_indices = array<i64: 2>, strides = array<i64: 1>}> : (tensor<4xui32>) -> tensor<1xui32>
      %54 = "stablehlo.reshape"(%53) : (tensor<1xui32>) -> tensor<ui32>
      %55 = "stablehlo.slice"(%arg10) <{limit_indices = array<i64: 4>, start_indices = array<i64: 3>, strides = array<i64: 1>}> : (tensor<4xui32>) -> tensor<1xui32>
      %56 = "stablehlo.reshape"(%55) : (tensor<1xui32>) -> tensor<ui32>
      %57 = "stablehlo.add"(%arg5, %arg6) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
      %58 = "stablehlo.broadcast_in_dim"(%50) <{broadcast_dimensions = array<i64>}> : (tensor<ui32>) -> tensor<4xui32>
      %59 = "stablehlo.shift_left"(%arg6, %58) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
      %60 = "stablehlo.constant"() <{value = dense<32> : tensor<ui32>}> : () -> tensor<ui32>
      %61 = "stablehlo.subtract"(%60, %50) : (tensor<ui32>, tensor<ui32>) -> tensor<ui32>
      %62 = "stablehlo.broadcast_in_dim"(%61) <{broadcast_dimensions = array<i64>}> : (tensor<ui32>) -> tensor<4xui32>
      %63 = "stablehlo.shift_right_logical"(%arg6, %62) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
      %64 = "stablehlo.or"(%59, %63) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
      %65 = "stablehlo.xor"(%57, %64) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
      %66 = "stablehlo.add"(%57, %65) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
      %67 = "stablehlo.broadcast_in_dim"(%52) <{broadcast_dimensions = array<i64>}> : (tensor<ui32>) -> tensor<4xui32>
      %68 = "stablehlo.shift_left"(%65, %67) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
      %69 = "stablehlo.constant"() <{value = dense<32> : tensor<ui32>}> : () -> tensor<ui32>
      %70 = "stablehlo.subtract"(%69, %52) : (tensor<ui32>, tensor<ui32>) -> tensor<ui32>
      %71 = "stablehlo.broadcast_in_dim"(%70) <{broadcast_dimensions = array<i64>}> : (tensor<ui32>) -> tensor<4xui32>
      %72 = "stablehlo.shift_right_logical"(%65, %71) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
      %73 = "stablehlo.or"(%68, %72) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
      %74 = "stablehlo.xor"(%66, %73) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
      %75 = "stablehlo.add"(%66, %74) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
      %76 = "stablehlo.broadcast_in_dim"(%54) <{broadcast_dimensions = array<i64>}> : (tensor<ui32>) -> tensor<4xui32>
      %77 = "stablehlo.shift_left"(%74, %76) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
      %78 = "stablehlo.constant"() <{value = dense<32> : tensor<ui32>}> : () -> tensor<ui32>
      %79 = "stablehlo.subtract"(%78, %54) : (tensor<ui32>, tensor<ui32>) -> tensor<ui32>
      %80 = "stablehlo.broadcast_in_dim"(%79) <{broadcast_dimensions = array<i64>}> : (tensor<ui32>) -> tensor<4xui32>
      %81 = "stablehlo.shift_right_logical"(%74, %80) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
      %82 = "stablehlo.or"(%77, %81) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
      %83 = "stablehlo.xor"(%75, %82) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
      %84 = "stablehlo.add"(%75, %83) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
      %85 = "stablehlo.broadcast_in_dim"(%56) <{broadcast_dimensions = array<i64>}> : (tensor<ui32>) -> tensor<4xui32>
      %86 = "stablehlo.shift_left"(%83, %85) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
      %87 = "stablehlo.constant"() <{value = dense<32> : tensor<ui32>}> : () -> tensor<ui32>
      %88 = "stablehlo.subtract"(%87, %56) : (tensor<ui32>, tensor<ui32>) -> tensor<ui32>
      %89 = "stablehlo.broadcast_in_dim"(%88) <{broadcast_dimensions = array<i64>}> : (tensor<ui32>) -> tensor<4xui32>
      %90 = "stablehlo.shift_right_logical"(%83, %89) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
      %91 = "stablehlo.or"(%86, %90) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
      %92 = "stablehlo.xor"(%84, %91) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
      %93 = "stablehlo.broadcast_in_dim"(%arg7) <{broadcast_dimensions = array<i64>}> : (tensor<ui32>) -> tensor<4xui32>
      %94 = "stablehlo.add"(%84, %93) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
      %95 = "stablehlo.broadcast_in_dim"(%arg8) <{broadcast_dimensions = array<i64>}> : (tensor<ui32>) -> tensor<4xui32>
      %96 = "stablehlo.add"(%92, %95) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
      %97 = "stablehlo.constant"() <{value = dense<1> : tensor<i32>}> : () -> tensor<i32>
      %98 = "stablehlo.add"(%arg4, %97) : (tensor<i32>, tensor<i32>) -> tensor<i32>
      %99 = "stablehlo.convert"(%98) : (tensor<i32>) -> tensor<ui32>
      %100 = "stablehlo.broadcast_in_dim"(%99) <{broadcast_dimensions = array<i64>}> : (tensor<ui32>) -> tensor<4xui32>
      %101 = "stablehlo.add"(%96, %100) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
      %102 = "stablehlo.constant"() <{value = dense<1> : tensor<i32>}> : () -> tensor<i32>
      %103 = "stablehlo.add"(%arg3, %102) : (tensor<i32>, tensor<i32>) -> tensor<i32>
      "stablehlo.return"(%103, %48, %94, %101, %arg8, %arg9, %arg7, %arg11, %arg10) : (tensor<i32>, tensor<i32>, tensor<4xui32>, tensor<4xui32>, tensor<ui32>, tensor<ui32>, tensor<ui32>, tensor<4xui32>, tensor<4xui32>) -> ()
    }) : (tensor<i32>, tensor<i32>, tensor<4xui32>, tensor<4xui32>, tensor<ui32>, tensor<ui32>, tensor<ui32>, tensor<4xui32>, tensor<4xui32>) -> (tensor<i32>, tensor<i32>, tensor<4xui32>, tensor<4xui32>, tensor<ui32>, tensor<ui32>, tensor<ui32>, tensor<4xui32>, tensor<4xui32>)
    %29 = "stablehlo.xor"(%28#2, %28#3) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
    %30 = "stablehlo.constant"() <{value = dense<9> : tensor<ui32>}> : () -> tensor<ui32>
    %31 = "stablehlo.broadcast_in_dim"(%30) <{broadcast_dimensions = array<i64>}> : (tensor<ui32>) -> tensor<4xui32>
    %32 = "stablehlo.shift_right_logical"(%29, %31) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
    %33 = "stablehlo.constant"() <{value = dense<1065353216> : tensor<ui32>}> : () -> tensor<ui32>
    %34 = "stablehlo.broadcast_in_dim"(%33) <{broadcast_dimensions = array<i64>}> : (tensor<ui32>) -> tensor<4xui32>
    %35 = "stablehlo.or"(%32, %34) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
    %36 = "stablehlo.bitcast_convert"(%35) : (tensor<4xui32>) -> tensor<4xf32>
    %37 = "stablehlo.constant"() <{value = dense<1.000000e+00> : tensor<f32>}> : () -> tensor<f32>
    %38 = "stablehlo.broadcast_in_dim"(%37) <{broadcast_dimensions = array<i64>}> : (tensor<f32>) -> tensor<4xf32>
    %39 = "stablehlo.subtract"(%36, %38) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %40 = "stablehlo.subtract"(%3, %2) : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xf32>
    %41 = "stablehlo.broadcast_in_dim"(%40) <{broadcast_dimensions = array<i64: 0>}> : (tensor<1xf32>) -> tensor<4xf32>
    %42 = "stablehlo.multiply"(%39, %41) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %43 = "stablehlo.broadcast_in_dim"(%2) <{broadcast_dimensions = array<i64: 0>}> : (tensor<1xf32>) -> tensor<4xf32>
    %44 = "stablehlo.add"(%42, %43) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %45 = "stablehlo.broadcast_in_dim"(%2) <{broadcast_dimensions = array<i64: 0>}> : (tensor<1xf32>) -> tensor<4xf32>
    %46 = "stablehlo.maximum"(%45, %44) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%46) : (tensor<4xf32>) -> ()
  }) : () -> ()
}) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()
