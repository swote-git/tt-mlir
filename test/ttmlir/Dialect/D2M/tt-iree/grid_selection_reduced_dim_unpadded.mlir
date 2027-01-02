// tt-iree: grid selection must not pad a dim that a generic reduces. On a
// Blackhole (10x11) worker grid, 384 columns used to be padded to 704 (dim
// alignment 352) for 11 grid columns. Nothing masks that padding, so the
// softmax max and sum reduced over 10 tiles of zeros and returned wrong values.
// Now every operand along the reduced dim keeps its tile padding (12 tiles).
// RUN: ttmlir-opt --ttir-to-ttmetal-pipeline="mock-system-desc-arch=blackhole" --mlir-print-ir-after=d2m-grid-selection -o /dev/null %s 2>&1 | FileCheck %s

// CHECK-LABEL: IR Dump After D2MGridSelection
// CHECK-NOT: logical_shape = 2x64x384, dim_alignments = 1x32x352
// CHECK: d2m.generic {block_factors = [1, 1, 12]
// CHECK-SAME: iterator_type<reduction>
// CHECK-NOT: logical_shape = 2x64x384, dim_alignments = 1x32x352
#m = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
func.func @softmax_wide(%x: tensor<2x64x384xf32>) -> tensor<2x64x384xf32> {
  %e = tensor.empty() : tensor<2x64x384xf32>
  %s = linalg.softmax dimension(2) ins(%x : tensor<2x64x384xf32>) outs(%e : tensor<2x64x384xf32>) -> tensor<2x64x384xf32>
  return %s : tensor<2x64x384xf32>
}
