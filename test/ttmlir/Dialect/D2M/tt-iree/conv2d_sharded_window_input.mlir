// tt-iree: with shard-window-inputs, the input of a convolution or pooling
// lowered to window views is laid out in L1 with its rows sharded over a
// [g, 1, 1] virtual grid instead of on a unit grid in DRAM, where one DRAM
// bank serves every gather. r, the rows per core, is the fewest that fit the
// grid, and g >= ceil(H / r) is the fewest cores that factor onto it; the
// rows are padded to g * r. A view maps logical row h to row h mod r of grid
// row h floordiv r.
//
// - ResNet50's max pooling, 114 rows: r = 2, g = 60 (57 has no factorization).
// - A 3x3 stride-2 convolution, 30 rows: r = 1, g = 30.
//
// With host-to-l1-via-dram the host transfer lands in DRAM with the same
// [30, 1, 1] grid and a generic on that grid moves each row to its core. The
// im2col view A[196, 2304] has the same alignments as the matmul's A, so it
// used to be tilized on the view's unit grid, 2 MB in one core's L1; it is now
// gathered onto A's 7x9 grid first.
// RUN: ttmlir-opt --ttcore-register-device="mock-system-desc-arch=blackhole" --convert-linalg-to-d2m="default-input-memspace=dram default-output-memspace=dram shard-window-inputs=true" -o - %s | FileCheck %s --check-prefix=VIEW
// RUN: ttmlir-opt --ttir-to-ttmetal-pipeline="mock-system-desc-arch=blackhole default-input-memspace=dram default-output-memspace=dram shard-window-inputs=true host-to-l1-via-dram=true" --mlir-print-ir-after=d2m-lower-to-layout -o %t %s 2>&1 | FileCheck %s --check-prefix=LTL
// RUN: FileCheck %s --check-prefix=KERNELS --input-file=%t

// VIEW-DAG: #[[POOL_LAYOUT:layout[0-9]*]] = #ttcore.metal_layout<logical_shape = 114x114x64, dim_alignments = 120x32x32, {{.+}}, l1, sharded>
// VIEW-DAG: #[[CONV_LAYOUT:layout[0-9]*]] = #ttcore.metal_layout<logical_shape = 30x30x256, dim_alignments = 30x32x32, {{.+}}, l1, sharded>
// VIEW-DAG: #[[POOL_FIRST:map[0-9]*]] = affine_map<(d0, d1, d2, d3) -> (d2 floordiv 56, 0, 0, 0, (d2 mod 56) * 2, d3)>
// VIEW-DAG: #[[POOL_LAST:map[0-9]*]] = affine_map<(d0, d1, d2, d3) -> (d2 floordiv 56 + 1, 0, 0, 0, (d2 mod 56) * 2 + 2, d3)>
// VIEW-DAG: #[[CONV_WINDOW:map[0-9]*]] = affine_map<(d0, d1, d2, d3) -> ((d2 floordiv 14) * 2 + d3 floordiv 768, 0, 0, 0, (d2 mod 14) * 2 + (d3 floordiv 256) mod 3, d3 mod 256)>

// VIEW-LABEL: func.func @maxpool
// VIEW: d2m.empty() {virtualGridForwardMapping = {{.+}}} : tensor<60x1x1x2x128x64xbf16, #[[POOL_LAYOUT]]>
// VIEW: d2m.view_layout {{.+}} remapping = #[[POOL_FIRST]] :
// VIEW-COUNT-7: d2m.view_layout
// VIEW: d2m.view_layout {{.+}} remapping = #[[POOL_LAST]] :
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

// VIEW-LABEL: func.func @conv3x3_s2
// VIEW: d2m.empty() {virtualGridForwardMapping = {{.+}}} : tensor<30x1x1x1x32x256xbf16, #[[CONV_LAYOUT]]>
// VIEW: d2m.view_layout {{.+}} remapping = #[[CONV_WINDOW]] : tensor<30x1x1x1x32x256xbf16, #[[CONV_LAYOUT]]> -> tensor<1x1x224x2304xbf16, #{{.+}}>

// LTL-LABEL: func.func @conv3x3_s2
// LTL: d2m.to_device %arg0, %{{.+}} layout = <logical_shape = 30x30x256, dim_alignments = 30x32x32, {{.+}}, dram, sharded>
// LTL-NEXT: d2m.generic {{.+}}grid = #ttcore.grid<30x1x1
// LTL: d2m.view_layout %{{.+}} remapping = affine_map<(d0, d1, d2, d3) -> ((d2 floordiv 14) * 2 + d3 floordiv 768, 0, 0, 0, (d2 mod 14) * 2 + (d3 floordiv 256) mod 3, d3 mod 256)>
// LTL: d2m.empty() : tensor<7x9x32x256xbf16, #ttcore.metal_layout<logical_shape = 196x2304, {{.+}}, l1, sharded>>
// LTL-NEXT: d2m.view_layout %view remapping
// LTL-NEXT: d2m.generic {{.+}}grid = #ttcore.grid<7x9>

// KERNELS: call_opaque "tilize_init"
// KERNELS: call_opaque "matmul_block_init"
#x = affine_map<(h, w, co, kh, kw, ci) -> (h * 2 + kh, w * 2 + kw, ci)>
#k = affine_map<(h, w, co, kh, kw, ci) -> (kh, kw, ci, co)>
#o = affine_map<(h, w, co, kh, kw, ci) -> (h, w, co)>
func.func @conv3x3_s2(%x: tensor<30x30x256xbf16>, %w: tensor<3x3x256x256xbf16>) -> tensor<14x14x256xf32> {
  %zero = arith.constant 0.000000e+00 : f32
  %e = tensor.empty() : tensor<14x14x256xf32>
  %acc = linalg.fill ins(%zero : f32) outs(%e : tensor<14x14x256xf32>) -> tensor<14x14x256xf32>
  %conv = linalg.generic {indexing_maps = [#x, #k, #o], iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]}
      ins(%x, %w : tensor<30x30x256xbf16>, tensor<3x3x256x256xbf16>) outs(%acc : tensor<14x14x256xf32>) {
  ^bb0(%a: bf16, %b: bf16, %c: f32):
    %0 = arith.extf %a : bf16 to f32
    %1 = arith.extf %b : bf16 to f32
    %2 = arith.mulf %0, %1 : f32
    %3 = arith.addf %c, %2 : f32
    linalg.yield %3 : f32
  } -> tensor<14x14x256xf32>
  return %conv : tensor<14x14x256xf32>
}
