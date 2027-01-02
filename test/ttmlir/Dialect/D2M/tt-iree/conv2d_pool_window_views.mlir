// tt-iree: ResNet50's 3x3 stride-2 max pooling and its 7x7 stride-2 stem
// convolution (input channels padded from 3 to 32), both over a pre-padded
// NHWC input, and the stem as tt-iree now emits it, with column pairs folded
// into 32 channels.
//
// The max pooling becomes an elementwise max of nine window views of the
// row-major input, V(m, c) = in((m / 56) * 2 + kh, (m % 56) * 2 + kw, c).
//
// The stem's im2col A[12544, 1568] would be staged in L1 at over 1 MB per
// core, so LinalgToD2M splits the filter rows into groups (4 + 3): each
// group's window view of the input and row view of the filter feed one
// matmul, and the partial products are summed.
//
// The folded stem (7x4 over 32 channels, strides (2, 1)) has an im2col of
// 12544 x 896, which fits without a split.
// RUN: ttmlir-opt --ttcore-register-device="mock-system-desc-arch=blackhole" --convert-linalg-to-d2m="default-input-memspace=dram default-output-memspace=dram" -o - %s | FileCheck %s

// CHECK-LABEL: func.func @maxpool
// CHECK-COUNT-9: d2m.view_layout {{.+}} -> tensor<1x1x3136x64xbf16
// CHECK: d2m.generic
// CHECK-COUNT-8: d2m.tile_maximum
// CHECK-NOT: d2m.tile_maximum
// CHECK: return
#pin = affine_map<(h, w, c, kh, kw) -> (h * 2 + kh, w * 2 + kw, c)>
#pwin = affine_map<(h, w, c, kh, kw) -> (kh, kw)>
#pout = affine_map<(h, w, c, kh, kw) -> (h, w, c)>
func.func @maxpool(%x: tensor<114x114x64xbf16>) -> tensor<56x56x64xbf16> {
  %ninf = arith.constant 0xFF80 : bf16
  %e = tensor.empty() : tensor<56x56x64xbf16>
  %window = tensor.empty() : tensor<3x3xbf16>
  %init = linalg.fill ins(%ninf : bf16) outs(%e : tensor<56x56x64xbf16>) -> tensor<56x56x64xbf16>
  %pool = linalg.generic {indexing_maps = [#pin, #pwin, #pout], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction"]}
      ins(%x, %window : tensor<114x114x64xbf16>, tensor<3x3xbf16>) outs(%init : tensor<56x56x64xbf16>) {
  ^bb0(%in: bf16, %unused: bf16, %out: bf16):
    %0 = arith.maximumf %out, %in : bf16
    linalg.yield %0 : bf16
  } -> tensor<56x56x64xbf16>
  return %pool : tensor<56x56x64xbf16>
}

// CHECK-LABEL: func.func @stem
// CHECK: d2m.view_layout {{.+}} -> tensor<1x1x12544x896xbf16
// CHECK: d2m.view_layout {{.+}} -> tensor<1x1x896x64xbf16
// CHECK: d2m.tile_matmul
// CHECK: d2m.view_layout {{.+}} -> tensor<1x1x12544x672xbf16
// CHECK: d2m.view_layout {{.+}} -> tensor<1x1x672x64xbf16
// CHECK: d2m.tile_matmul
// CHECK: d2m.tile_add
// CHECK-NOT: d2m.tile_add
// CHECK: return
#sin = affine_map<(h, w, co, kh, kw, ci) -> (h * 2 + kh, w * 2 + kw, ci)>
#sk = affine_map<(h, w, co, kh, kw, ci) -> (kh, kw, ci, co)>
#sout = affine_map<(h, w, co, kh, kw, ci) -> (h, w, co)>
func.func @stem(%x: tensor<230x230x32xbf16>, %w: tensor<7x7x32x64xbf16>) -> tensor<112x112x64xf32> {
  %zero = arith.constant 0.000000e+00 : f32
  %e = tensor.empty() : tensor<112x112x64xf32>
  %acc = linalg.fill ins(%zero : f32) outs(%e : tensor<112x112x64xf32>) -> tensor<112x112x64xf32>
  %conv = linalg.generic {indexing_maps = [#sin, #sk, #sout], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : tensor<230x230x32xbf16>, tensor<7x7x32x64xbf16>) outs(%acc : tensor<112x112x64xf32>) {
  ^bb0(%a: bf16, %b: bf16, %c: f32):
    %0 = arith.extf %a : bf16 to f32
    %1 = arith.extf %b : bf16 to f32
    %2 = arith.mulf %0, %1 : f32
    %3 = arith.addf %c, %2 : f32
    linalg.yield %3 : f32
  } -> tensor<112x112x64xf32>
  return %conv : tensor<112x112x64xf32>
}
// CHECK-LABEL: func.func @folded_stem
// CHECK: d2m.view_layout {{.+}} -> tensor<1x1x12544x896xbf16
// CHECK: d2m.tile_matmul
// CHECK-NOT: d2m.tile_add
// CHECK: return
#fin = affine_map<(h, w, co, kh, kw, ci) -> (h * 2 + kh, w + kw, ci)>
func.func @folded_stem(%x: tensor<230x115x32xbf16>, %w: tensor<7x4x32x64xbf16>) -> tensor<112x112x64xf32> {
  %zero = arith.constant 0.000000e+00 : f32
  %e = tensor.empty() : tensor<112x112x64xf32>
  %acc = linalg.fill ins(%zero : f32) outs(%e : tensor<112x112x64xf32>) -> tensor<112x112x64xf32>
  %conv = linalg.generic {indexing_maps = [#fin, #sk, #sout], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : tensor<230x115x32xbf16>, tensor<7x4x32x64xbf16>) outs(%acc : tensor<112x112x64xf32>) {
  ^bb0(%a: bf16, %b: bf16, %c: f32):
    %0 = arith.extf %a : bf16 to f32
    %1 = arith.extf %b : bf16 to f32
    %2 = arith.mulf %0, %1 : f32
    %3 = arith.addf %c, %2 : f32
    linalg.yield %3 : f32
  } -> tensor<112x112x64xf32>
  return %conv : tensor<112x112x64xf32>
}
