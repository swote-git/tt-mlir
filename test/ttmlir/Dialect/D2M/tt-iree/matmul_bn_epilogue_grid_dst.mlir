// tt-iree: ResNet50's bottleneck tail on a Blackhole (10x11) worker grid: a
// transposed-B matmul whose N spans 11 tiles, then batch norm, a batch-normed
// residual and ReLU in one elementwise generic.
//
// Grid selection: the matmul caps N at min(10, 11) grid dims and pads it for 10
// (dim_alignments 32x320). The epilogue used to pad N for 11 grid columns and
// could not reblock the matmul result (reblockShapedType asserted). It now
// takes the producer's padding and grid (GridAnalysis pinnedProducerType).
//
// DST register access: the epilogue reads 10 CB operands, more than the 4 f32 DST slices the
// copy-in nest can hold ("Out of dst slices"). The unscheduled pass now copies
// each operand in right before its reader, so copies follow compute.
// RUN: ttmlir-opt --ttir-to-ttmetal-pipeline="mock-system-desc-arch=blackhole" --mlir-print-ir-after=d2m-grid-selection -o /dev/null %s 2>&1 | FileCheck %s --check-prefix=GRID
// RUN: ttmlir-opt --ttir-to-ttmetal-pipeline="mock-system-desc-arch=blackhole" --mlir-print-ir-after=convert-d2m-to-ttkernel -o /dev/null %s 2>&1 | FileCheck %s --check-prefix=DST

// GRID: %[[MM:[0-9]+]] = d2m.generic {block_factors = [1, 1, 2], grid = #ttcore.grid<2x10>
// GRID: d2m.generic {block_factors = [1, 1], grid = #ttcore.grid<2x10>
// GRID-NEXT: ins(%[[MM]], {{.*}} : tensor<2x10x1x2x!ttcore.tile<32x32, f32>, #ttcore.metal_layout<logical_shape = 64x352, dim_alignments = 32x320

// DST: ttkernel.unary_bcast
// DST: ttkernel.sub_binary_tile
// DST: ttkernel.copy_tile
// DST: ttkernel.typecast_tile
// DST: ttkernel.sub_binary_tile
// DST: ttkernel.fill_tile
// DST: ttkernel.binary_max_tile
#mk = affine_map<(d0, d1, d2) -> (d0, d2)>
#nk = affine_map<(d0, d1, d2) -> (d1, d2)>
#mn3 = affine_map<(d0, d1, d2) -> (d0, d1)>
#mn = affine_map<(d0, d1) -> (d0, d1)>
#n = affine_map<(d0, d1) -> (d1)>
func.func @matmul_bn_residual_relu(%x: tensor<64x64xbf16>, %w: tensor<352x64xbf16>,
    %m1: tensor<352xbf16>, %s1: tensor<352xf32>, %g1: tensor<352xbf16>, %b1: tensor<352xbf16>, %r: tensor<64x352xbf16>,
    %m2: tensor<352xbf16>, %s2: tensor<352xf32>, %g2: tensor<352xbf16>, %b2: tensor<352xbf16>) -> tensor<64x352xbf16> {
  %zero = arith.constant 0.000000e+00 : f32
  %zb = arith.constant 0.000000e+00 : bf16
  %e = tensor.empty() : tensor<64x352xf32>
  %acc = linalg.fill ins(%zero : f32) outs(%e : tensor<64x352xf32>) -> tensor<64x352xf32>
  %mm = linalg.generic {indexing_maps = [#mk, #nk, #mn3], iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%x, %w : tensor<64x64xbf16>, tensor<352x64xbf16>) outs(%acc : tensor<64x352xf32>) {
  ^bb0(%a: bf16, %b: bf16, %c: f32):
    %0 = arith.extf %a : bf16 to f32
    %1 = arith.extf %b : bf16 to f32
    %2 = arith.mulf %0, %1 : f32
    %3 = arith.addf %c, %2 : f32
    linalg.yield %3 : f32
  } -> tensor<64x352xf32>
  %eb = tensor.empty() : tensor<64x352xbf16>
  %out = linalg.generic {indexing_maps = [#mn, #n, #n, #n, #n, #mn, #n, #n, #n, #n, #mn], iterator_types = ["parallel", "parallel"]}
      ins(%mm, %m1, %s1, %g1, %b1, %r, %m2, %s2, %g2, %b2 : tensor<64x352xf32>, tensor<352xbf16>, tensor<352xf32>, tensor<352xbf16>, tensor<352xbf16>, tensor<64x352xbf16>, tensor<352xbf16>, tensor<352xf32>, tensor<352xbf16>, tensor<352xbf16>)
      outs(%eb : tensor<64x352xbf16>) {
  ^bb0(%in: f32, %in_1: bf16, %in_2: f32, %in_3: bf16, %in_4: bf16, %in_5: bf16, %in_6: bf16, %in_7: f32, %in_8: bf16, %in_9: bf16, %o: bf16):
    %5 = arith.truncf %in : f32 to bf16
    %6 = arith.extf %in_1 : bf16 to f32
    %7 = arith.extf %5 : bf16 to f32
    %8 = arith.subf %7, %6 : f32
    %9 = arith.mulf %8, %in_2 : f32
    %10 = arith.extf %in_3 : bf16 to f32
    %11 = arith.mulf %9, %10 : f32
    %12 = arith.extf %in_4 : bf16 to f32
    %13 = arith.addf %11, %12 : f32
    %14 = arith.truncf %13 : f32 to bf16
    %15 = arith.extf %in_6 : bf16 to f32
    %16 = arith.extf %in_5 : bf16 to f32
    %17 = arith.subf %16, %15 : f32
    %18 = arith.mulf %17, %in_7 : f32
    %19 = arith.extf %in_8 : bf16 to f32
    %20 = arith.mulf %18, %19 : f32
    %21 = arith.extf %in_9 : bf16 to f32
    %22 = arith.addf %20, %21 : f32
    %23 = arith.truncf %22 : f32 to bf16
    %24 = arith.addf %14, %23 : bf16
    %25 = arith.maximumf %24, %zb : bf16
    linalg.yield %25 : bf16
  } -> tensor<64x352xbf16>
  return %out : tensor<64x352xbf16>
}
