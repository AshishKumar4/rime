// A program as JAX lowers one whose argument and result are in the host's pinned memory (`memory_kind="pinned_host"`),
// which moves its argument to the device's memory, doubles it there, and moves the result back.
"builtin.module"() ({
  "func.func"() <{sym_name = "main", function_type = (tensor<3xf32>) -> tensor<3xf32>,
    arg_attrs = [{mhlo.memory_kind = "pinned_host"}], res_attrs = [{mhlo.memory_kind = "pinned_host"}]}> ({
  ^bb0(%x: tensor<3xf32>):
    %d = "stablehlo.custom_call"(%x) <{call_target_name = "annotate_device_placement", has_side_effect = true}>
      {mhlo.frontend_attributes = {_xla_buffer_placement = "device"}} : (tensor<3xf32>) -> tensor<3xf32>
    %y = "stablehlo.add"(%d, %d) : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xf32>
    %h = "stablehlo.custom_call"(%y) <{call_target_name = "annotate_device_placement", has_side_effect = true}>
      {mhlo.frontend_attributes = {_xla_buffer_placement = "pinned_host"}} : (tensor<3xf32>) -> tensor<3xf32>
    "func.return"(%h) : (tensor<3xf32>) -> ()
  }) : () -> ()
}) : () -> ()
