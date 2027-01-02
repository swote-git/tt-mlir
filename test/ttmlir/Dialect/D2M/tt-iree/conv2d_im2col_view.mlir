// tt-iree: ResNet50's 3x3 convolution over a pre-padded NHWC input,
// 30x30x128 -> 28x28x128.
//
// LinalgToD2M computes it as a matmul on an im2col view of the input: the
// input goes to a row-major device layout and A[784, 1152] is a
// d2m.view_layout of it with the window map
//   (m, k) -> (m / 28 + k / 384, m % 28 + (k / 128) % 3, k % 128).
// The filter is collapsed to [1152, 128].
//
// A is 1.8 MB, more than one core's L1. Lowering its to_layout to tiles used
// to stage the whole view on the view's unit grid and failed to allocate L1;
// it now gathers the view onto the target grid.
// RUN: ttmlir-opt --ttir-to-ttmetal-pipeline="mock-system-desc-arch=blackhole default-input-memspace=dram default-output-memspace=dram" --mlir-print-ir-after=convert-linalg-to-d2m -o %t %s 2>&1 | FileCheck %s --check-prefix=VIEW
// RUN: FileCheck %s --check-prefix=KERNELS --input-file=%t

// VIEW: d2m.to_layout %arg0, %{{.+}} : tensor<30x30x128xbf16> into tensor<1x1x1x30x32x128xbf16
// VIEW: d2m.view_layout %{{.+}} remapping = affine_map<(d0, d1, d2, d3) -> (0, 0, 0, d2 floordiv 28 + d3 floordiv 384, d2 mod 28 + (d3 floordiv 128) mod 3, d3 mod 128)> : tensor<1x1x1x30x32x128xbf16, {{.+}}> -> tensor<1x1x800x1152xbf16
// VIEW: "ttir.reshape"(%arg1) {{.+}} : (tensor<3x3x128x128xbf16>) -> tensor<1152x128xbf16>
// VIEW: d2m.tile_matmul

// KERNELS: call_opaque "tilize_init"
// KERNELS: call_opaque "matmul_block_init"
#x = affine_map<(h, w, co, kh, kw, ci) -> (h + kh, w + kw, ci)>
#k = affine_map<(h, w, co, kh, kw, ci) -> (kh, kw, ci, co)>
#o = affine_map<(h, w, co, kh, kw, ci) -> (h, w, co)>
func.func @conv3x3(%x: tensor<30x30x128xbf16>, %w: tensor<3x3x128x128xbf16>) -> tensor<28x28x128xf32> {
  %zero = arith.constant 0.000000e+00 : f32
  %e = tensor.empty() : tensor<28x28x128xf32>
  %acc = linalg.fill ins(%zero : f32) outs(%e : tensor<28x28x128xf32>) -> tensor<28x28x128xf32>
  %conv = linalg.generic {indexing_maps = [#x, #k, #o], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : tensor<30x30x128xbf16>, tensor<3x3x128x128xbf16>) outs(%acc : tensor<28x28x128xf32>) {
  ^bb0(%a: bf16, %b: bf16, %c: f32):
    %0 = arith.extf %a : bf16 to f32
    %1 = arith.extf %b : bf16 to f32
    %2 = arith.mulf %0, %1 : f32
    %3 = arith.addf %c, %2 : f32
    linalg.yield %3 : f32
  } -> tensor<28x28x128xf32>
  return %conv : tensor<28x28x128xf32>
}
