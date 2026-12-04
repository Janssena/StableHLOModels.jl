// y = relu(x @ W.T + b), the StableHLO torchax emits for `relu(nn.Linear(10, 5)(x))` with x: (3, 10),
// minus debug locations. Weights first, then inputs, as the exporters order main()'s arguments.
module @jit_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<5x10xf32>, %arg1: tensor<5xf32>, %arg2: tensor<3x10xf32>) -> (tensor<3x5xf32> {jax.result_info = "result[0]"}) {
    %0 = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<5x10xf32>) -> tensor<10x5xf32>
    %1 = stablehlo.dot_general %arg2, %0, contracting_dims = [1] x [0] : (tensor<3x10xf32>, tensor<10x5xf32>) -> tensor<3x5xf32>
    %2 = stablehlo.broadcast_in_dim %arg1, dims = [1] : (tensor<5xf32>) -> tensor<3x5xf32>
    %3 = stablehlo.add %1, %2 : tensor<3x5xf32>
    %4 = call @relu(%3) : (tensor<3x5xf32>) -> tensor<3x5xf32>
    return %4 : tensor<3x5xf32>
  }
  func.func private @relu(%arg0: tensor<3x5xf32>) -> tensor<3x5xf32> {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<3x5xf32>
    %1 = stablehlo.maximum %arg0, %0 : tensor<3x5xf32>
    return %1 : tensor<3x5xf32>
  }
}
