// SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "ttmlir/Dialect/D2M/Transforms/Passes.h"

#include "ttmlir/Asserts.h"
#include "ttmlir/Dialect/D2M/IR/D2MGenericRegionOps.h"
#include "ttmlir/Dialect/D2M/Transforms/InsertDstRegisterAccess/Shared.h"
#include "ttmlir/Dialect/D2M/Utils/Utils.h"
#include "ttmlir/Dialect/TTCore/IR/TTCoreOpsTypes.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/DenseMap.h"

#include <functional>
#include <optional>

#define DEBUG_TYPE "D2MInsertDstRegisterAccessUnscheduled"

namespace mlir::tt::d2m {
#define GEN_PASS_DEF_D2MINSERTDSTREGISTERACCESSUNSCHEDULED
#include "ttmlir/Dialect/D2M/Transforms/Passes.h.inc"

namespace {

using namespace detail;

// ---------------------------------------------------------------------------
// Unscheduled-only: DST access collection (matmul/reduction).
// Tracks "first input of current op" with a local variable; otherwise
// just bump-allocates from `DstSliceAllocator` and reserves per-op
// scratch via `allocateScratch()`.
// ---------------------------------------------------------------------------

static bool isCBLoad(Value value) {
  auto load = value.getDefiningOp<affine::AffineLoadOp>();
  return load &&
         ttcore::getMemorySpace(load.getMemRef()) !=
             ttcore::MemorySpace::RegisterDst;
}

static bool isCBStore(Operation *op) {
  auto store = mlir::dyn_cast<affine::AffineStoreOp>(op);
  return store && ttcore::getMemorySpace(store.getMemRef()) !=
                      ttcore::MemorySpace::RegisterDst;
}

// With `overflowed` set, running out of DST slices is reported there instead of
// asserting (the collection is then unusable).
static DstAccessCollection
collectDstAccesses(GenericOp gOp, Region &region,
                   Operation *outermostInnerComputeLoop, unsigned dstCapacity,
                   bool *overflowed = nullptr) {
  splitSharedCBLoads(region);
  CopyInfoMap copyInfos;
  DstSliceAllocator dstAllocator(dstCapacity);
  dstAllocator.setSoftOverflow(overflowed != nullptr);
  DstIntermediatesMap dstIntermediates;
  llvm::DenseMap<Operation *, int64_t> remainingUses;

  region.walk([&](OperandLoadStoreRegisterOpInterface computeOp) {
    // The DST intermediate lifetime model below tracks one produced tile value
    // per compute op. Multi-result ops are not modeled as reusable
    // intermediates by the unscheduled path today.
    if (computeOp->getNumResults() != 1u) {
      return;
    }
    int64_t useCount = 0;
    for (OpOperand &use : computeOp->getResult(0).getUses()) {
      Operation *user = use.getOwner();
      if (user->hasTrait<D2MGenericRegionComputeOpTrait>() ||
          mlir::isa<affine::AffineStoreOp, memref::StoreOp>(user)) {
        ++useCount;
      }
    }
    remainingUses[computeOp.getOperation()] = useCount;
  });

  auto getInPlaceDstSlice =
      [&](OperandLoadStoreRegisterOpInterface op) -> std::optional<int> {
    for (int64_t operandIdx : op.getOperandsLoadFromDstRegister()) {
      if (op.isScalarOperand(operandIdx)) {
        continue;
      }
      auto *defOp = op->getOperand(operandIdx).getDefiningOp();
      if (defOp) {
        auto *it = dstIntermediates.find(defOp);
        auto remainingIt = remainingUses.find(defOp);
        if (it != dstIntermediates.end() &&
            remainingIt != remainingUses.end() && remainingIt->second <= 1) {
          return it->second.dstSlice;
        }
      }
    }
    return std::nullopt;
  };

  auto releaseConsumedIntermediates =
      [&](OperandLoadStoreRegisterOpInterface op,
          std::optional<int> producedDstSlice) {
        for (Value operand : op->getOperands()) {
          Operation *defOp = operand.getDefiningOp();
          auto *dstIt = dstIntermediates.find(defOp);
          if (dstIt == dstIntermediates.end()) {
            continue;
          }
          auto remainingIt = remainingUses.find(defOp);
          if (remainingIt == remainingUses.end()) {
            continue;
          }
          --remainingIt->second;
          if (remainingIt->second == 0 &&
              (!producedDstSlice ||
               dstIt->second.dstSlice != *producedDstSlice)) {
            dstAllocator.deallocateIntermediate(dstIt->second.dstSlice);
          }
        }
      };

  region.walk([&](OperandLoadStoreRegisterOpInterface computeOp) {
    std::optional<int> producedDstSlice;
    auto notDstMemspace = [](auto op) {
      return op && ttcore::getMemorySpace(op.getMemRef()) !=
                       ttcore::MemorySpace::RegisterDst;
    };

    int totalCBLoads = 0;
    for (int64_t operandIdx : computeOp.getOperandsLoadFromDstRegister()) {
      if (computeOp.isScalarOperand(operandIdx)) {
        continue;
      }
      auto potentialLoad = computeOp->getOperand(operandIdx)
                               .getDefiningOp<affine::AffineLoadOp>();
      if (potentialLoad && notDstMemspace(potentialLoad)) {
        ++totalCBLoads;
      }
    }
    // The accumulation guard skips the CB->DST reload on iterations >0 so the
    // running tile in DST is preserved.  It is only meaningful for ops with
    // exactly one CB-fed operand (the accumulator); when an op consumes
    // multiple distinct CB inputs every iteration, all of them must be
    // (re)loaded each time, so suppress the guard.
    const bool noAccumGuardForLoads = totalCBLoads >= 2;
    const SmallVector<Value> carriedOutputRegions =
        getObviousCarriedOutputRegions(computeOp);
    const SmallVector<int64_t> accumOperandIndices =
        getAccumClassificationOperandIndices(computeOp);

    // Ops whose LLK addresses hidden slices relative to an operand slot need
    // their DST inputs spread apart (see `getDstInputSliceStride`).
    const unsigned inputSliceStride =
        static_cast<unsigned>(computeOp.getDstInputSliceStride());

    int numLoads = 0;
    std::optional<int> firstInputDstSlice;
    for (int64_t operandIdx : computeOp.getOperandsLoadFromDstRegister()) {
      if (computeOp.isScalarOperand(operandIdx)) {
        continue;
      }

      auto potentialLoad = computeOp->getOperand(operandIdx)
                               .getDefiningOp<affine::AffineLoadOp>();
      if (potentialLoad && notDstMemspace(potentialLoad)) {
        int dstSlice = static_cast<int>(
            dstAllocator.allocateInputStrided(inputSliceStride));
        if (numLoads == 0) {
          firstInputDstSlice = dstSlice;
        }
        ++numLoads;
        collectDstLoadWithAccumAnalysis(
            potentialLoad, operandIdx, carriedOutputRegions,
            accumOperandIndices, copyInfos, dstSlice, outermostInnerComputeLoop,
            noAccumGuardForLoads);
      }
    }

    auto getFirstInputDstSlice = [&]() -> int {
      TT_assertv(firstInputDstSlice.has_value(),
                 "Expected at least one input DST slice");
      return *firstInputDstSlice;
    };
    auto allocateOutputOrReuseFirstInput = [&]() -> int {
      if (firstInputDstSlice) {
        return *firstInputDstSlice;
      }
      return static_cast<int>(dstAllocator.allocateOutput());
    };
    auto getReusableOrFallbackDstSlice = [&]() -> int {
      if (std::optional<int> reusableDstSlice = getInPlaceDstSlice(computeOp)) {
        return *reusableDstSlice;
      }
      return allocateOutputOrReuseFirstInput();
    };

    const bool dstRegInPlace = computeOp.getDstRegInPlace();

    for (auto *user : computeOp->getUsers()) {
      if (auto potentialStore = mlir::dyn_cast<affine::AffineStoreOp>(user);
          notDstMemspace(potentialStore)) {
        TT_assertv(!dstAllocator.didStoreToDst(),
                   "Multiple stores from last op to dst not supported");

        const bool rhsIsScalar = computeOp.isScalarOperand(1);

        int dstSlice = -1;
        if (dstRegInPlace || rhsIsScalar) {
          bool isUnaryOp = computeOp->getNumOperands() == 1;
          bool isTileMatmul = mlir::isa<d2m::TileMatmulOp>(computeOp);
          bool isReduction = isTileReductionOp(computeOp);
          TT_assertv((isUnaryOp || isTileMatmul || isReduction || rhsIsScalar),
                     "in-place DST only supported for unary, tile matmul, "
                     "reductions, and tile+scalar ops");
          dstSlice = getReusableOrFallbackDstSlice();
        } else if (numLoads >= 2) {
          dstSlice = getFirstInputDstSlice();
          dstAllocator.setStoreToDst();
        } else {
          dstSlice = static_cast<int>(dstAllocator.allocateOutput());
          dstAllocator.setStoreToDst();
        }
        producedDstSlice = dstSlice;
        collectDstStoreAccess(potentialStore, copyInfos, dstSlice,
                              outermostInnerComputeLoop);
      } else if (auto scratchStore = mlir::dyn_cast<memref::StoreOp>(user)) {
        TT_assertv(!dstAllocator.didStoreToDst(),
                   "Multiple stores from last op to dst not supported");

        const bool rhsIsScalar = computeOp.isScalarOperand(1);

        int dstSlice = -1;
        if (dstRegInPlace || rhsIsScalar) {
          bool isUnaryOp = computeOp->getNumOperands() == 1;
          bool isTileMatmul = mlir::isa<d2m::TileMatmulOp>(computeOp);
          bool isReduction = isTileReductionOp(computeOp);
          TT_assertv((isUnaryOp || isTileMatmul || isReduction || rhsIsScalar),
                     "in-place DST only supported for unary, tile matmul, "
                     "reductions, and tile+scalar ops");
          dstSlice = getReusableOrFallbackDstSlice();
        } else if (numLoads >= 2) {
          dstSlice = getFirstInputDstSlice();
          dstAllocator.setStoreToDst();
        } else {
          dstSlice = static_cast<int>(dstAllocator.allocateOutput());
          dstAllocator.setStoreToDst();
        }
        producedDstSlice = dstSlice;
        collectDstStoreAccess(scratchStore, copyInfos, dstSlice,
                              outermostInnerComputeLoop);
      } else {
        TT_assert(user->hasTrait<D2MGenericRegionComputeOpTrait>());
        TT_assert(computeOp->getNumResults() == 1u);
        if (dstIntermediates.contains(computeOp)) {
          continue;
        }

        int dstSlice;
        if (computeOp.getDstRegInPlace() || computeOp.isScalarOperand(1)) {
          dstSlice = getReusableOrFallbackDstSlice();
        } else if (numLoads >= 2) {
          dstSlice = getFirstInputDstSlice();
        } else {
          dstSlice = static_cast<int>(dstAllocator.allocateOutput());
        }

        if (mlir::isa<d2m::TileBcastOp>(computeOp) &&
            computeOp->getOperand(0).getDefiningOp<affine::AffineLoadOp>()) {
          auto loadOp =
              computeOp->getOperand(0).getDefiningOp<affine::AffineLoadOp>();
          auto bcastOp = mlir::cast<d2m::TileBcastOp>(computeOp);
          producedDstSlice = dstSlice;
          recordDstAccess(loadOp, bcastOp, copyInfos, dstSlice,
                          outermostInnerComputeLoop, /*emitGuard=*/true);
        } else {
          producedDstSlice = dstSlice;
          dstIntermediates[computeOp] = {dstSlice, outermostInnerComputeLoop};
        }
      }
    }

    releaseConsumedIntermediates(computeOp, producedDstSlice);

    // Reserve any per-op DST scratch slices.
    for (int64_t i = 0, n = computeOp.getNumDstScratchSlices(); i < n; ++i) {
      setDstScratchIndex(computeOp, dstAllocator.allocateScratch(),
                         outermostInnerComputeLoop);
    }
  });

  // A tile stored straight from its CB load, with no compute op in between
  // (LinalgToD2M's broadcasts), is copied through DST as well.
  region.walk([&](affine::AffineStoreOp store) {
    if (!isCBStore(store) || !isCBLoad(store.getValue()) ||
        !mlir::isa<ttcore::TileType>(store.getValue().getType()) ||
        !store.getValue().hasOneUse()) {
      return;
    }
    int dstSlice = static_cast<int>(dstAllocator.allocateInput());
    collectDstLoadWithAccumAnalysis(
        store.getValue().getDefiningOp<affine::AffineLoadOp>(),
        /*operandIdx=*/0, /*carriedOutputRegions=*/{},
        /*accumOperandIndices=*/{}, copyInfos, dstSlice,
        outermostInnerComputeLoop, /*noAccumGuard=*/true);
    collectDstStoreAccess(store, copyInfos, dstSlice,
                          outermostInnerComputeLoop);
  });
  if (overflowed) {
    *overflowed = dstAllocator.overflowed();
  }
  return {copyInfos, dstIntermediates};
}

// ---------------------------------------------------------------------------
// Unscheduled fallback: inline DST loads with liveness-based slices.
//
// collectDstAccesses copies every CB operand of the compute loop into DST in a
// nest that runs before the loop, so all of them hold a slice at the same time.
// An elementwise body with more CB operands than DST has slices cannot be
// placed that way (a matmul's batch-norm, residual and ReLU epilogue has 10
// against 4 f32 slices). In an all-parallel body nothing is carried across
// iterations, so each operand can instead be copied in right before the op
// that reads it, and a slice can be reused once the last reader of its value
// has run. Results stored to CBs keep their slices: the store nest runs after
// the loop.
// ---------------------------------------------------------------------------

// Whether collectDstAccessesInline supports the compute loop `region`.
static bool canInlineDstLoads(GenericOp gOp, Region &region) {
  if (!gOp.isAllParallel()) {
    return false;
  }
  Block *computeBlock = nullptr;
  WalkResult walk =
      region.walk([&](OperandLoadStoreRegisterOpInterface op) -> WalkResult {
        if (op->getNumResults() != 1u || op.getDstInputSliceStride() != 1 ||
            op.getNumDstScratchSlices() != 0 ||
            mlir::isa<d2m::TileMatmulOp>(op) || isTileReductionOp(op)) {
          return WalkResult::interrupt();
        }
        if (!computeBlock) {
          computeBlock = op->getBlock();
        } else if (op->getBlock() != computeBlock) {
          return WalkResult::interrupt();
        }
        for (int64_t operandIdx : op.getOperandsLoadFromDstRegister()) {
          if (op.isScalarOperand(operandIdx)) {
            continue;
          }
          Value operand = op->getOperand(operandIdx);
          if (isCBLoad(operand)) {
            Operation *load = operand.getDefiningOp();
            if (!load->hasOneUse() || load->getBlock() != computeBlock) {
              return WalkResult::interrupt();
            }
            continue;
          }
          if (!operand.getDefiningOp<OperandLoadStoreRegisterOpInterface>()) {
            return WalkResult::interrupt();
          }
        }
        for (Operation *user : op->getResult(0).getUsers()) {
          if (!user->hasTrait<D2MGenericRegionComputeOpTrait>() &&
              !isCBStore(user)) {
            return WalkResult::interrupt();
          }
        }
        return WalkResult::advance();
      });
  return !walk.wasInterrupted() && computeBlock;
}

// Moves each CB load that feeds a DST operand to just before its reader. The
// inline copy into DST is emitted where the load is.
static void sinkDstOperandLoads(Region &region) {
  region.walk([&](OperandLoadStoreRegisterOpInterface op) {
    for (int64_t operandIdx : op.getOperandsLoadFromDstRegister()) {
      if (!op.isScalarOperand(operandIdx) &&
          isCBLoad(op->getOperand(operandIdx))) {
        op->getOperand(operandIdx).getDefiningOp()->moveBefore(op);
      }
    }
  });
}

static DstAccessCollection
collectDstAccessesInline(Region &region, Operation *outermostInnerComputeLoop,
                         unsigned dstCapacity) {
  CopyInfoMap copyInfos;
  DstIntermediatesMap dstIntermediates;

  // Free slices, kept in descending order so the lowest id is taken first.
  SmallVector<int> freeSlices;
  for (int slice = static_cast<int>(dstCapacity) - 1; slice >= 0; --slice) {
    freeSlices.push_back(slice);
  }
  auto allocate = [&]() -> int {
    TT_assertv(!freeSlices.empty(), "Out of dst slices");
    return freeSlices.pop_back_val();
  };
  auto release = [&](int slice) {
    freeSlices.push_back(slice);
    llvm::sort(freeSlices, std::greater<int>());
  };

  // Readers left per compute op result (compute ops and CB stores; a stored
  // result is never released).
  llvm::DenseMap<Operation *, int64_t> remainingUses;
  llvm::DenseMap<Operation *, int> resultSlice;
  region.walk([&](OperandLoadStoreRegisterOpInterface op) {
    remainingUses[op] = static_cast<int64_t>(
        llvm::range_size(op->getResult(0).getUses()));
  });

  region.walk([&](OperandLoadStoreRegisterOpInterface op) {
    struct DstOperand {
      int slice;
      Operation *producer; // null for a CB load copied in for this op
    };
    SmallVector<DstOperand> dstOperands;
    for (int64_t operandIdx : op.getOperandsLoadFromDstRegister()) {
      if (op.isScalarOperand(operandIdx)) {
        continue;
      }
      Value operand = op->getOperand(operandIdx);
      if (isCBLoad(operand)) {
        int slice = allocate();
        collectDstLoadWithAccumAnalysis(
            operand.getDefiningOp<affine::AffineLoadOp>(), operandIdx,
            /*carriedOutputRegions=*/{}, /*accumOperandIndices=*/{}, copyInfos,
            slice, outermostInnerComputeLoop, /*noAccumGuard=*/true);
        dstOperands.push_back({slice, nullptr});
      } else {
        Operation *producer = operand.getDefiningOp();
        dstOperands.push_back({resultSlice.at(producer), producer});
      }
    }
    auto diesHere = [&](const DstOperand &operand) {
      return !operand.producer || remainingUses[operand.producer] <= 1;
    };

    // In-place ops write over their first DST operand; other ops that read
    // DST may write over any operand whose value dies here.
    int outSlice = -1;
    if (op.getDstRegInPlace() || op.isScalarOperand(1)) {
      if (!dstOperands.empty() && diesHere(dstOperands.front())) {
        outSlice = dstOperands.front().slice;
      }
    } else {
      for (const DstOperand &operand : dstOperands) {
        if (diesHere(operand)) {
          outSlice = operand.slice;
          break;
        }
      }
    }
    if (outSlice < 0) {
      outSlice = allocate();
    }

    for (Operation *user : op->getResult(0).getUsers()) {
      if (isCBStore(user)) {
        collectDstStoreAccess(mlir::cast<affine::AffineStoreOp>(user),
                              copyInfos, outSlice, outermostInnerComputeLoop);
      } else {
        dstIntermediates.try_emplace(op, DstIntermediateResult{
                                             outSlice,
                                             outermostInnerComputeLoop});
      }
    }
    resultSlice[op] = outSlice;

    for (const DstOperand &operand : dstOperands) {
      bool dead = true;
      if (operand.producer) {
        dead = --remainingUses[operand.producer] == 0;
      }
      if (dead && operand.slice != outSlice) {
        release(operand.slice);
      }
    }
  });
  return {copyInfos, dstIntermediates};
}

// Copies CB operands into DST where they are loaded and stores results in a
// nest after the compute loop (as the scheduled pass does).
static void dataCopyGenerateInline(PatternRewriter &rewriter, Location loc,
                                   Value dst, const CopyInfoMap &copyInfos,
                                   bool disableL1Acc) {
  for (const auto &[loopNestOrOp, copyInfo] : copyInfos) {
    rewriter.setInsertionPointAfter(loopNestOrOp);
    auto insertionPointAfterLoopNest = rewriter.saveInsertionPoint();

    rewriter.setInsertionPoint(loopNestOrOp);
    emitDstCopyNest(rewriter, loopNestOrOp, dst, copyInfo.loads,
                    /*isLoadSide=*/true, /*cloneLoopNest=*/false, disableL1Acc);

    rewriter.restoreInsertionPoint(insertionPointAfterLoopNest);
    emitDstCopyNest(rewriter, loopNestOrOp, dst, copyInfo.stores,
                    /*isLoadSide=*/false, /*cloneLoopNest=*/true,
                    /*disableL1Acc=*/true);
  }
}

// Wraps the pre-existing compute loop with two additional copy nests:
// (1) a CB->DST load nest before, and (2) a DST->CB store nest after, each
// cloned from the compute loop skeleton.  The compute loop itself is left
// in place and rewritten to access DST instead of CB.
static void dataCopyGenerate(PatternRewriter &rewriter, Location loc, Value dst,
                             const CopyInfoMap &copyInfos,
                             bool disableL1Acc = true) {
  for (const auto &[loopNestOrOp, copyInfo] : copyInfos) {
    rewriter.setInsertionPointAfter(loopNestOrOp);
    auto insertionPointAfterLoopNest = rewriter.saveInsertionPoint();

    rewriter.setInsertionPoint(loopNestOrOp);
    emitDstCopyNest(rewriter, loopNestOrOp, dst, copyInfo.loads,
                    /*isLoadSide=*/true, /*cloneLoopNest=*/true, disableL1Acc);

    rewriter.restoreInsertionPoint(insertionPointAfterLoopNest);
    emitDstCopyNest(rewriter, loopNestOrOp, dst, copyInfo.stores,
                    /*isLoadSide=*/false, /*cloneLoopNest=*/true,
                    /*disableL1Acc=*/true);
  }
}

// ---------------------------------------------------------------------------
// Rewriter pattern
// ---------------------------------------------------------------------------

struct D2MInsertDstRegisterAccessUnscheduledRewriter final
    : public OpRewritePattern<GenericOp> {
  D2MInsertDstRegisterAccessUnscheduledRewriter(
      mlir::MLIRContext *ctx, unsigned maxDstPhysicalSizeTiles,
      bool disableL1Acc)
      : OpRewritePattern<GenericOp>(ctx),
        maxDstPhysicalSizeTiles(maxDstPhysicalSizeTiles),
        disableL1Acc(disableL1Acc) {}

  LogicalResult matchAndRewrite(GenericOp gOp,
                                PatternRewriter &rewriter) const final {
    bool modified = false;
    for (unsigned regionIndex = 0; regionIndex < gOp.getNumRegions();
         regionIndex++) {
      ThreadType threadType = gOp.getRegionThreadType(regionIndex);
      if (threadType != ThreadType::Unified &&
          threadType != ThreadType::Compute) {
        continue;
      }

      Region *genericRegion = &gOp.getRegion(regionIndex);
      Block &block = genericRegion->getBlocks().front();

      DstRegionOpClassification opTypes =
          classifyDstRegionOps(gOp, regionIndex);
      if (!opTypes.hasComputeOps && !opTypes.hasLinalgGeneric &&
          !opTypes.hasMarkedAffineLoops) {
        return failure();
      }

      // A region of plain tile copies has no compute op to take the DST type
      // from; use the copied tiles' element type.
      Type largestDstType =
          utils::getRegionLargestDstElemTypeOrNull(*genericRegion);
      if (!largestDstType) {
        genericRegion->walk([&](affine::AffineStoreOp store) {
          if (auto tile = mlir::dyn_cast<ttcore::TileType>(
                  store.getValue().getType());
              tile && isCBStore(store) && isCBLoad(store.getValue())) {
            largestDstType = tile.getElementType();
          }
        });
      }
      if (!largestDstType) {
        return failure();
      }
      const unsigned dstCapacity =
          ttcore::getOpChipDescAttr(gOp).getDstLogicalSizeTiles(
              largestDstType, false, maxDstPhysicalSizeTiles);

      block.walk([&](Operation *op) {
        Operation *loopOp = nullptr;
        Region *loopRegion = nullptr;

        if (auto affineFor = dyn_cast<affine::AffineForOp>(op);
            affineFor && affineFor->hasAttr("d2m.linalg_root")) {
          loopOp = affineFor;
          loopRegion = &affineFor.getRegion();
        } else if (auto scfFor = dyn_cast<scf::ForOp>(op);
                   scfFor && scfFor->hasAttr("d2m.linalg_root")) {
          loopOp = scfFor;
          loopRegion = &scfFor.getRegion();
        }

        if (!loopOp || !loopRegion) {
          return WalkResult::advance();
        }

        // Skip scheduled loops -- those are handled by the scheduled pass.
        if (loopOp->hasAttr("d2m.scheduled")) {
          return WalkResult::advance();
        }

        if (loopOp->hasAttr("d2m.dst_access_inserted")) {
          return WalkResult::advance();
        }

        loopOp->setAttr("d2m.dst_access_inserted", rewriter.getUnitAttr());

        // Disable packer L1 accumulation when (a) the user disabled it,
        // (b) there is no tile_matmul that hits the packer L1-acc path,
        // or (c) the matmul output element type is not one of the
        // packer-supported native formats (block-float outputs like
        // bfp_bf8 are not supported and would silently corrupt results).
        bool disablePackerL1Acc =
            disableL1Acc || !hasTileMatmul(loopOp) ||
            !allTileMatmulOutputsSupportPackerL1Acc(loopOp);

        // Each slice spans the tiles of the compute loops inside the root
        // (buildLinearizedDstAccess), so DST holds dstCapacity / volume of
        // them.
        int64_t sliceVolume = 1;
        loopRegion->walk([&](OperandLoadStoreRegisterOpInterface computeOp) {
          sliceVolume = std::max(sliceVolume,
                                 getDstSliceVolume(computeOp, loopOp));
        });
        const unsigned sliceCapacity = static_cast<unsigned>(std::max<int64_t>(
            1, static_cast<int64_t>(dstCapacity) / sliceVolume));

        // Probe the copy-in nest first; fall back to inline loads when its
        // operands do not fit in DST.
        bool overflowed = false;
        DstAccessCollection collection = collectDstAccesses(
            gOp, *loopRegion, loopOp, sliceCapacity,
            canInlineDstLoads(gOp, *loopRegion) ? &overflowed : nullptr);
        if (overflowed) {
          sinkDstOperandLoads(*loopRegion);
          collection =
              collectDstAccessesInline(*loopRegion, loopOp, sliceCapacity);
          modified |= insertDstRegisterAccessFinalize(
              rewriter, gOp, *loopRegion, dstCapacity, loopOp,
              disablePackerL1Acc, collection.copyInfos,
              collection.dstIntermediates,
              [](PatternRewriter &rw, Location loc, Value dst,
                 const CopyInfoMap &ci, bool disableL1Acc) {
                dataCopyGenerateInline(rw, loc, dst, ci, disableL1Acc);
              });
          return WalkResult::advance();
        }

        modified |= insertDstRegisterAccessFinalize(
            rewriter, gOp, *loopRegion, dstCapacity, loopOp, disablePackerL1Acc,
            collection.copyInfos, collection.dstIntermediates,
            [](PatternRewriter &rw, Location loc, Value dst,
               const CopyInfoMap &ci, bool disableL1Acc) {
              dataCopyGenerate(rw, loc, dst, ci, disableL1Acc);
            });

        return WalkResult::advance();
      });
    }
    return success(modified);
  }

  unsigned maxDstPhysicalSizeTiles = 0;
  bool disableL1Acc = true;
};

// ---------------------------------------------------------------------------
// Pass class
// ---------------------------------------------------------------------------

class D2MInsertDstRegisterAccessUnscheduled
    : public impl::D2MInsertDstRegisterAccessUnscheduledBase<
          D2MInsertDstRegisterAccessUnscheduled> {
public:
  using impl::D2MInsertDstRegisterAccessUnscheduledBase<
      D2MInsertDstRegisterAccessUnscheduled>::
      D2MInsertDstRegisterAccessUnscheduledBase;

  void runOnOperation() final {
    ModuleOp moduleOp = getOperation();
    if (failed(verifyInsertDstRegisterAccessPreconditions(moduleOp))) {
      return signalPassFailure();
    }

    MLIRContext *ctx = moduleOp.getContext();
    RewritePatternSet patterns(ctx);
    patterns.add<D2MInsertDstRegisterAccessUnscheduledRewriter>(
        ctx, maxDstPhysicalSizeTiles.getValue(), disableL1Acc);

    if (failed(applyPatternsGreedily(moduleOp, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

} // namespace
} // namespace mlir::tt::d2m
