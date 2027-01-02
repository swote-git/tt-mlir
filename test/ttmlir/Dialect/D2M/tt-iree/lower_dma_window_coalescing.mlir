// tt-iree: the im2col gather of a convolution with stride 1 along W (ResNet50's
// stem after tt-iree folds its column pairs into 32 channels). LinalgToD2M's
// window view maps an im2col element to (row, pixel, channel) of the
// row-major NHWC input, so a kernel row of 4 pixels x 32 channels is 128
// contiguous elements spread over two map results. The analytical coalescing
// factor bounds each result separately and stops at 32; sampling finds the
// whole 128-element shard row, so each core reads one run per row.
// RUN: ttmlir-opt --ttcore-register-device --d2m-lower-dma-to-fully-indexed-form %s | FileCheck %s

#dram = #ttcore.memory_space<dram>
#l1 = #ttcore.memory_space<l1>
#window = affine_map<(d0, d1, d2, d3) -> (0, 0, 0, (d2 floordiv 8) * 2 + d3 floordiv 128, d2 mod 8 + (d3 floordiv 32) mod 4, d3 mod 32)>
#shards = affine_map<(d0, d1, d2, d3) -> (0, 0, (d2 + (d1 * 128 + d3) floordiv 896) mod 96, (d1 * 128 + d3) mod 896)>
module attributes {} {
  // CHECK-LABEL: func.func @window_gather
  // CHECK: d2m.dma_read {{.*}}, <128>
  // CHECK-NOT: d2m.dma_read
  // CHECK: return
  func.func @window_gather(%arg0: memref<1x1x1x23x32x32xbf16, #ttcore.shard<2048x64x2, 1>, #dram>) {
    %alloc = memref.alloc() {address = 1024 : i64, alignment = 16 : i64} : memref<1x7x96x128xbf16, #ttcore.shard<256x2, 1>, #l1>
    %view = d2m.view_layout %arg0 remapping = #window : memref<1x1x1x23x32x32xbf16, #ttcore.shard<2048x64x2, 1>, #dram> -> memref<1x1x96x896xbf16, #ttcore.view<4>, #dram>
    %stream = d2m.view_layout %view remapping = #shards : memref<1x1x96x896xbf16, #ttcore.view<4>, #dram> -> memref<1x7x96x128xbf16, #ttcore.view<4>, #dram>
    d2m.generic {block_factors = [], grid = #ttcore.grid<1x7>, indexing_maps = [], iterator_types = [], threads = [#d2m.thread<datamovement>, #d2m.thread<compute>]}
        ins(%stream : memref<1x7x96x128xbf16, #ttcore.view<4>, #dram>)
        outs(%alloc : memref<1x7x96x128xbf16, #ttcore.shard<256x2, 1>, #l1>)  {
    ^datamovement0:
      %cb0 = d2m.get_cb(0) : !d2m.cb<memref<96x128xbf16, #l1>>
      %cb1 = d2m.get_cb(1) : !d2m.cb<memref<96x128xbf16, #l1>>
      %core0 = d2m.core_index(0) : index
      %core1 = d2m.core_index(1) : index
      %local = d2m.reserve %cb0 : <memref<96x128xbf16, #l1>> -> memref<96x128xbf16, #l1>
      %tx = d2m.dma_read %stream[%core0, %core1], %local, <0> : (memref<1x7x96x128xbf16, #ttcore.view<4>, #dram>, memref<96x128xbf16, #l1>) -> !d2m.mem_tx<read>
      d2m.dma_wait %tx : !d2m.mem_tx<read>
      d2m.push %cb0 : <memref<96x128xbf16, #l1>>
    }, {
    ^compute0:
      %cb0 = d2m.get_cb(0) : !d2m.cb<memref<96x128xbf16, #l1>>
      %cb1 = d2m.get_cb(1) : !d2m.cb<memref<96x128xbf16, #l1>>
    }
    return
  }
}
