// SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// BERT's layernorm normalize, scale and shift as a scheduled loop
// over 2x1 bf16 tiles: x * rsqrt(var / n + eps) * gamma + beta, with var, gamma
// and beta broadcast.
//
// Each DST slice spans the 2 tiles of the loop, so the 8 bf16 DST tiles hold 4
// slices. The scheduled pass's stack allocator never frees a slice and would
// need 6 here (12 tiles, past the DST half the kernel owns). When the bounded
// allocator runs out in an all-parallel body, the pass assigns slices by
// liveness with each CB operand copied in before its reader.
// The tile_mul reading x from a CB and the rsqrt from DST (dest reuse) frees
// the rsqrt's slice, so the chain fits in 2 slices: DST tiles 0..3.
// RUN: ttmlir-opt --ttcore-register-device --d2m-insert-dst-register-access-scheduled --canonicalize -o %t %s
// RUN: FileCheck %s --input-file=%t

#l1_ = #ttcore.memory_space<l1>

// CHECK-LABEL: func.func @layernorm_affine
// CHECK: %[[DST:.*]] = d2m.acquire_dst() : memref<8x!ttcore.tile<32x32, bf16>, #dst>
// CHECK: affine.for %[[I:.*]] = 0 to 2
// CHECK:   affine.for %[[J:.*]] = 0 to 1
// CHECK:     %[[X:.*]] = affine.load %{{.*}}[%[[I]], %[[J]]]
// CHECK:     %[[V:.*]] = affine.load %{{.*}}[%[[I]], 0]
// CHECK:     %[[B:.*]] = "d2m.tile_bcast"(%[[V]]) <{bcast_type = #d2m<tile_bcast_type col>}>
// CHECK:     affine.store %[[B]], %[[DST]][%[[I]] + %[[J]]]
// CHECK:     "d2m.tile_rsqrt"
// CHECK:     affine.store %{{.*}}, %[[DST]][%[[I]] + %[[J]]]
// CHECK:     %[[R:.*]] = affine.load %[[DST]][%[[I]] + %[[J]]]
// CHECK:     "d2m.tile_mul"(%[[X]], %[[R]])
// CHECK:     "d2m.tile_bcast"
// CHECK:     affine.store %{{.*}}, %[[DST]][%[[I]] + %[[J]] + 2]
// CHECK:     "d2m.tile_mul"
// CHECK:     affine.store %{{.*}}, %[[DST]][%[[I]] + %[[J]]]
// CHECK:     "d2m.tile_bcast"
// CHECK:     affine.store %{{.*}}, %[[DST]][%[[I]] + %[[J]] + 2]
// CHECK:     %[[OUT:.*]] = "d2m.tile_add"
// CHECK:     affine.store %[[OUT]], %[[DST]][%[[I]] + %[[J]]]
// CHECK: affine.for %[[I2:.*]] = 0 to 2
// CHECK:   affine.for %[[J2:.*]] = 0 to 1
// CHECK:     %[[ST:.*]] = affine.load %[[DST]][%[[I2]] + %[[J2]]]
// CHECK:     affine.store %[[ST]], %{{.*}}[%[[I2]], %[[J2]]]
// CHECK-NOT: %[[DST]][%{{.*}} + {{[4-9]|1[0-9]}}]
module {
  func.func @layernorm_affine(
      %x: memref<1x1x2x1x!ttcore.tile<32x32, bf16>, #ttcore.shard<2048x2048, 1>, #l1_>,
      %var: memref<1x1x2x1x!ttcore.tile<32x32, bf16>, #ttcore.shard<2048x2048, 1>, #l1_>,
      %gamma: memref<1x1x1x1x!ttcore.tile<32x32, bf16>, #ttcore.shard<2048x2048, 1>, #l1_>,
      %beta: memref<1x1x1x1x!ttcore.tile<32x32, bf16>, #ttcore.shard<2048x2048, 1>, #l1_>,
      %out: memref<1x1x2x1x!ttcore.tile<32x32, bf16>, #ttcore.shard<2048x2048, 1>, #l1_>) {
    d2m.generic {block_factors = [], grid = #ttcore.grid<1x1>, indexing_maps = [], iterator_types = [], threads = [#d2m.thread<unified>]}
        ins(%x, %var, %gamma, %beta : memref<1x1x2x1x!ttcore.tile<32x32, bf16>, #ttcore.shard<2048x2048, 1>, #l1_>, memref<1x1x2x1x!ttcore.tile<32x32, bf16>, #ttcore.shard<2048x2048, 1>, #l1_>, memref<1x1x1x1x!ttcore.tile<32x32, bf16>, #ttcore.shard<2048x2048, 1>, #l1_>, memref<1x1x1x1x!ttcore.tile<32x32, bf16>, #ttcore.shard<2048x2048, 1>, #l1_>)
        outs(%out : memref<1x1x2x1x!ttcore.tile<32x32, bf16>, #ttcore.shard<2048x2048, 1>, #l1_>) {
    ^unified0:
      %n = arith.constant 7.680000e+02 : bf16
      %eps = arith.constant 1.001360e-05 : bf16
      %cb0_raw = d2m.get_cb(0) : !d2m.cb<memref<2x1x!ttcore.tile<32x32, bf16>, #l1_>>
      %cb1_raw = d2m.get_cb(1) : !d2m.cb<memref<2x1x!ttcore.tile<32x32, bf16>, #l1_>>
      %cb2_raw = d2m.get_cb(2) : !d2m.cb<memref<1x1x!ttcore.tile<32x32, bf16>, #l1_>>
      %cb3_raw = d2m.get_cb(3) : !d2m.cb<memref<1x1x!ttcore.tile<32x32, bf16>, #l1_>>
      %cb4_raw = d2m.get_cb(4) : !d2m.cb<memref<2x1x!ttcore.tile<32x32, bf16>, #l1_>>
      %cb0 = d2m.wait %cb0_raw : !d2m.cb<memref<2x1x!ttcore.tile<32x32, bf16>, #l1_>> -> memref<2x1x!ttcore.tile<32x32, bf16>, #l1_>
      %cb1 = d2m.wait %cb1_raw : !d2m.cb<memref<2x1x!ttcore.tile<32x32, bf16>, #l1_>> -> memref<2x1x!ttcore.tile<32x32, bf16>, #l1_>
      %cb2 = d2m.wait %cb2_raw : !d2m.cb<memref<1x1x!ttcore.tile<32x32, bf16>, #l1_>> -> memref<1x1x!ttcore.tile<32x32, bf16>, #l1_>
      %cb3 = d2m.wait %cb3_raw : !d2m.cb<memref<1x1x!ttcore.tile<32x32, bf16>, #l1_>> -> memref<1x1x!ttcore.tile<32x32, bf16>, #l1_>
      %cb4 = d2m.reserve %cb4_raw : !d2m.cb<memref<2x1x!ttcore.tile<32x32, bf16>, #l1_>> -> memref<2x1x!ttcore.tile<32x32, bf16>, #l1_>
      affine.for %i = 0 to 2 {
        affine.for %j = 0 to 1 {
          %0 = affine.load %cb0[%i, %j] : memref<2x1x!ttcore.tile<32x32, bf16>, #l1_>
          %1 = affine.load %cb1[%i, 0] : memref<2x1x!ttcore.tile<32x32, bf16>, #l1_>
          %2 = "d2m.tile_bcast"(%1) <{bcast_type = #d2m<tile_bcast_type col>}> : (!ttcore.tile<32x32, bf16>) -> !ttcore.tile<32x32, bf16>
          %3 = "d2m.tile_div"(%2, %n) : (!ttcore.tile<32x32, bf16>, bf16) -> !ttcore.tile<32x32, bf16>
          %4 = "d2m.tile_add"(%3, %eps) : (!ttcore.tile<32x32, bf16>, bf16) -> !ttcore.tile<32x32, bf16>
          %5 = "d2m.tile_rsqrt"(%4) : (!ttcore.tile<32x32, bf16>) -> !ttcore.tile<32x32, bf16>
          %6 = "d2m.tile_mul"(%0, %5) : (!ttcore.tile<32x32, bf16>, !ttcore.tile<32x32, bf16>) -> !ttcore.tile<32x32, bf16>
          %7 = affine.load %cb2[0, %j] : memref<1x1x!ttcore.tile<32x32, bf16>, #l1_>
          %8 = "d2m.tile_bcast"(%7) <{bcast_type = #d2m<tile_bcast_type row>}> : (!ttcore.tile<32x32, bf16>) -> !ttcore.tile<32x32, bf16>
          %9 = "d2m.tile_mul"(%6, %8) : (!ttcore.tile<32x32, bf16>, !ttcore.tile<32x32, bf16>) -> !ttcore.tile<32x32, bf16>
          %10 = affine.load %cb3[0, %j] : memref<1x1x!ttcore.tile<32x32, bf16>, #l1_>
          %11 = "d2m.tile_bcast"(%10) <{bcast_type = #d2m<tile_bcast_type row>}> : (!ttcore.tile<32x32, bf16>) -> !ttcore.tile<32x32, bf16>
          %12 = "d2m.tile_add"(%9, %11) : (!ttcore.tile<32x32, bf16>, !ttcore.tile<32x32, bf16>) -> !ttcore.tile<32x32, bf16>
          affine.store %12, %cb4[%i, %j] : memref<2x1x!ttcore.tile<32x32, bf16>, #l1_>
        }
      } {d2m.linalg_root, d2m.scheduled}
    }
    return
  }
}
