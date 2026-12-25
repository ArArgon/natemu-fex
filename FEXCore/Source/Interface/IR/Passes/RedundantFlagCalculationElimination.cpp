// SPDX-License-Identifier: MIT
/*
$info$
tags: ir|opts
$end_info$
*/

#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/PassManager.h"

#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/CompilerDefs.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/Profiler.h>
#include <FEXCore/fextl/deque.h>
#include <FEXCore/fextl/vector.h>
#include <fexc_precision.h>

// Flag bit flags
#define FLAG_V (1U << 0)
#define FLAG_C (1U << 1)
#define FLAG_Z (1U << 2)
#define FLAG_N (1U << 3)
#define FLAG_P (1U << 4)
#define FLAG_A (1U << 5)

#define FLAG_ZCV (FLAG_Z | FLAG_C | FLAG_V)
#define FLAG_NZCV (FLAG_N | FLAG_ZCV)
#define FLAG_ALL (FLAG_NZCV | FLAG_A | FLAG_P)

namespace FEXCore::IR {

struct FlagInfoUnpacked {
  // Set of flags read by the instruction.
  unsigned Read;

  // Set of flags written by the instruction. Happens AFTER the reads.
  unsigned Write;

  // If true, the instruction can be be eliminated if its flag writes can all be
  // eliminated.
  bool CanEliminate;

  // If set, the opcode can be replaced with Replacement if its flag writes can
  // all be eliminated, or ReplacementNoWrite if its register write can be
  // eliminated.
  IROps Replacement;
  IROps ReplacementNoWrite;

  // Needs speical handling
  bool Special;
};

struct FlagInfo {
  uint64_t Raw;

  static constexpr struct FlagInfo Pack(struct FlagInfoUnpacked F) {
    uint64_t R = F.Read | (F.Write << 8) | (F.CanEliminate << 16) | (((uint64_t)F.Replacement) << 32) |
                 ((uint64_t)F.ReplacementNoWrite << 48) | (F.Special ? (1ull << 63) : 0);
    return {.Raw = R};
  }

  bool Trivial() const {
    return Raw == 0;
  }

  unsigned Read() const {
    return Bits(0, 8);
  }

  unsigned Write() const {
    return Bits(8, 8);
  }

  bool CanEliminate() const {
    return Bits(16, 1);
  }

  bool Special() const {
    return Bits(63, 1);
  }

  IROps Replacement() const {
    return (IROps)Bits(32, 16);
  }

  IROps ReplacementNoWrite() const {
    return (IROps)Bits(48, 16);
  }

private:
  unsigned Bits(unsigned Start, unsigned Count) const {
    return (Raw >> Start) & ((1u << Count) - 1);
  }
};

struct BlockInfo {
  fextl::vector<uint32_t> Predecessors;
  Ref Node;
  uint8_t Flags;
  bool InWorklist;
};

struct ControlFlowGraph {
  // natemu fexc: the pass's own, kept across compiles (it may hold more entries than this IR has blocks); an entry keeps its
  // predecessor list's storage, so a compile allocates none of it once the largest unit has been seen.
  fextl::vector<BlockInfo>& BlockMap;
  IRListView& IR;

  void Init(fextl::deque<uint32_t>& Worklist, uint32_t BlockCount) {
    if (BlockMap.size() < BlockCount) {
      BlockMap.resize(BlockCount);
    }

    for (unsigned ID = 0; ID < BlockCount; ++ID) {
      // Add the block with conservative flags and already in the worklist.
      auto& Info = BlockMap[ID];
      Info.Predecessors.clear();
      Info.Node = nullptr;
      Info.Flags = FLAG_ALL;
      Info.InWorklist = true;

      // Add some initial capacity
      Info.Predecessors.reserve(2);

      Worklist.push_back(ID);
    }
  }

  BlockInfo* Get(uint32_t Block) {
    return &BlockMap[Block];
  }

  BlockInfo* Get(IROp_CodeBlock* Block) {
    return &BlockMap[Block->ID];
  }

  BlockInfo* Get(OrderedNodeWrapper Block) {
    return Get(IR.GetOp<IR::IROp_CodeBlock>(Block));
  }

  void RecordEdge(uint32_t From, OrderedNodeWrapper To) {
    auto Info = Get(To);
    Info->Predecessors.push_back(From);
  }

  void AddWorklist(fextl::deque<uint32_t>& Worklist, uint32_t Block) {
    auto Info = Get(Block);
    if (!Info->InWorklist) {
      Info->InWorklist = true;
      Worklist.push_front(Block);
    }
  }
};

class DeadFlagCalculationEliminination final : public FEXCore::IR::Pass {
public:
  void Run(IREmitter* IREmit) override;

private:
  FlagInfo Classify(IROp_Header* Node);
  unsigned FlagsForCondClassType(CondClass Cond);
  bool EliminateDeadCode(IREmitter* IREmit, Ref CodeNode, IROp_Header* IROp);
  void FoldBranch(IREmitter* IREmit, IRListView& CurrentIR, IROp_CondJump* Op, Ref CodeNode);
  bool SinkComissFlags(IREmitter* IREmit, IRListView& CurrentIR, IROp_CondJump* Op, Ref CodeNode, uint32_t TrueID, uint32_t FalseID,
                       ControlFlowGraph& CFG);
  CondClass X86ToArmFloatCond(CondClass X86);
  bool ProcessBlock(IREmitter* IREmit, IRListView& CurrentIR, Ref Block, ControlFlowGraph& CFG);
  void OptimizeParity(IREmitter* IREmit, IRListView& CurrentIR, ControlFlowGraph& CFG);

  // natemu fexc: the worklist and the CFG's block map are kept across compiles (the pass lives as long as its thread), so
  // a compile does not allocate them anew.
  fextl::deque<uint32_t> Worklist;
  fextl::vector<BlockInfo> BlockMap;
};

unsigned DeadFlagCalculationEliminination::FlagsForCondClassType(CondClass Cond) {
  switch (Cond) {
  case CondClass::AL: return 0;

  case CondClass::MI:
  case CondClass::PL: return FLAG_N;

  case CondClass::EQ:
  case CondClass::NEQ: return FLAG_Z;

  case CondClass::UGE:
  case CondClass::ULT: return FLAG_C;

  case CondClass::VS:
  case CondClass::VC:
  case CondClass::FU:
  case CondClass::FNU: return FLAG_V;

  case CondClass::UGT:
  case CondClass::ULE: return FLAG_Z | FLAG_C;

  case CondClass::SGE:
  case CondClass::SLT:
  case CondClass::FLU:
  case CondClass::FGE: return FLAG_N | FLAG_V;

  case CondClass::SGT:
  case CondClass::SLE:
  case CondClass::FLEU:
  case CondClass::FGT: return FLAG_N | FLAG_Z | FLAG_V;

  default: LOGMAN_THROW_A_FMT(false, "unknown cond class type"); return FLAG_NZCV;
  }
}

static constexpr FlagInfo ClassifyConst(IROps Op) {
  switch (Op) {
  case OP_ANDWITHFLAGS:
    return FlagInfo::Pack({
      .Write = FLAG_NZCV,
      .Replacement = OP_AND,
      .ReplacementNoWrite = OP_TESTNZ,
    });

  case OP_ADDWITHFLAGS:
    return FlagInfo::Pack({
      .Write = FLAG_NZCV,
      .Replacement = OP_ADD,
      .ReplacementNoWrite = OP_ADDNZCV,
    });

  case OP_SUBWITHFLAGS:
    return FlagInfo::Pack({
      .Write = FLAG_NZCV,
      .Replacement = OP_SUB,
      .ReplacementNoWrite = OP_SUBNZCV,
    });

  case OP_ADCWITHFLAGS:
    return FlagInfo::Pack({
      .Read = FLAG_C,
      .Write = FLAG_NZCV,
      .Replacement = OP_ADC,
      .ReplacementNoWrite = OP_ADCNZCV,
    });

  case OP_ADCZEROWITHFLAGS:
    return FlagInfo::Pack({
      .Read = FLAG_C,
      .Write = FLAG_NZCV,
      .Replacement = OP_ADCZERO,
    });

  case OP_SBBWITHFLAGS:
    return FlagInfo::Pack({
      .Read = FLAG_C,
      .Write = FLAG_NZCV,
      .Replacement = OP_SBB,
      .ReplacementNoWrite = OP_SBBNZCV,
    });

  case OP_SHIFTFLAGS:
    // _ShiftFlags conditionally sets NZCV+PF, which we model here as a
    // read-modify-write. Logically, it also conditionally makes AF undefined,
    // which we model by omitting AF from both Read and Write sets (since
    // "cond ? AF : undef" may be optimized to "AF").
    return FlagInfo::Pack({
      .Read = FLAG_NZCV | FLAG_P,
      .Write = FLAG_NZCV | FLAG_P,
      .CanEliminate = true,
    });

  case OP_ROTATEFLAGS:
    // _RotateFlags conditionally sets CV, again modeled as RMW.
    return FlagInfo::Pack({
      .Read = FLAG_C | FLAG_V,
      .Write = FLAG_C | FLAG_V,
      .CanEliminate = true,
    });

  case OP_RDRAND: return FlagInfo::Pack({.Write = FLAG_NZCV});

  case OP_ADDNZCV:
  case OP_SUBNZCV:
  case OP_TESTNZ:
  case OP_FCMP:
  case OP_STORENZCV:
    return FlagInfo::Pack({
      .Write = FLAG_NZCV,
      .CanEliminate = true,
    });

  case OP_AXFLAG:
    // Per the Arm spec, axflag reads Z/V/C but not N. It writes all flags.
    return FlagInfo::Pack({
      .Read = FLAG_ZCV,
      .Write = FLAG_NZCV,
      .CanEliminate = true,
    });

  case OP_CMPPAIRZ:
    return FlagInfo::Pack({
      .Write = FLAG_Z,
      .CanEliminate = true,
    });

  case OP_CARRYINVERT:
    return FlagInfo::Pack({
      .Read = FLAG_C,
      .Write = FLAG_C,
      .CanEliminate = true,
    });

  case OP_SETSMALLNZV:
    return FlagInfo::Pack({
      .Write = FLAG_N | FLAG_Z | FLAG_V,
      .CanEliminate = true,
    });

  case OP_LOADNZCV: return FlagInfo::Pack({.Read = FLAG_NZCV});

  case OP_ADC:
  case OP_ADCZERO:
  case OP_SBB: return FlagInfo::Pack({.Read = FLAG_C});

  case OP_ADCNZCV:
  case OP_SBBNZCV:
    return FlagInfo::Pack({
      .Read = FLAG_C,
      .Write = FLAG_NZCV,
      .CanEliminate = true,
    });

  case OP_LOADPF: return FlagInfo::Pack({.Read = FLAG_P});
  case OP_LOADAF: return FlagInfo::Pack({.Read = FLAG_A});
  case OP_STOREPF: return FlagInfo::Pack({.Write = FLAG_P, .CanEliminate = true});
  case OP_STOREAF: return FlagInfo::Pack({.Write = FLAG_A, .CanEliminate = true});

  case OP_NZCVSELECT:
  case OP_NZCVSELECTV:
  case OP_NZCVSELECTINCREMENT:
  case OP_NEG:
  case OP_CONDJUMP:
  case OP_CONDSUBNZCV:
  case OP_CONDADDNZCV:
  case OP_RMIFNZCV:
  case OP_INVALIDATEFLAGS: return FlagInfo::Pack({.Special = true});
  default: return FlagInfo::Pack({});
  }
}

constexpr auto FlagInfos = [] {
  std::array<FlagInfo, OP_LAST> ret = {};

  for (unsigned i = 0; i < OP_LAST; ++i) {
    ret[i] = ClassifyConst(IROps(i));
  }

  return ret;
}();

FlagInfo DeadFlagCalculationEliminination::Classify(IROp_Header* IROp) {
  if (fexc_slice1 && FexcPrecision::FaultPoint(IROp->Op)) {
    return FlagInfo::Pack({.Read = FLAG_ALL});
  }
  FlagInfo Info = FlagInfos[IROp->Op];
  if (!Info.Special()) {
    return Info;
  }

  switch (IROp->Op) {
  case OP_NZCVSELECT:
  case OP_NZCVSELECTINCREMENT: {
    auto Op = IROp->C<IR::IROp_NZCVSelect>();
    return FlagInfo::Pack({.Read = FlagsForCondClassType(Op->Cond)});
  }

  case OP_NZCVSELECTV: {
    auto Op = IROp->C<IR::IROp_NZCVSelectV>();
    return FlagInfo::Pack({.Read = FlagsForCondClassType(Op->Cond)});
  }

  case OP_NEG: {
    auto Op = IROp->C<IR::IROp_Neg>();
    return FlagInfo::Pack({.Read = FlagsForCondClassType(Op->Cond)});
  }

  case OP_CONDJUMP: {
    auto Op = IROp->C<IR::IROp_CondJump>();
    if (!Op->FromNZCV) {
      return FlagInfo::Pack({});
    }

    return FlagInfo::Pack({.Read = FlagsForCondClassType(Op->Cond)});
  }

  case OP_CONDSUBNZCV:
  case OP_CONDADDNZCV: {
    auto Op = IROp->C<IR::IROp_CondAddNZCV>();
    return FlagInfo::Pack({
      .Read = FlagsForCondClassType(Op->Cond),
      .Write = FLAG_NZCV,
      .CanEliminate = true,
    });
  }

  case OP_RMIFNZCV: {
    auto Op = IROp->C<IR::IROp_RmifNZCV>();

    static_assert(FLAG_N == (1 << 3), "rmif mask lines up with our bits");
    static_assert(FLAG_Z == (1 << 2), "rmif mask lines up with our bits");
    static_assert(FLAG_C == (1 << 1), "rmif mask lines up with our bits");
    static_assert(FLAG_V == (1 << 0), "rmif mask lines up with our bits");

    return FlagInfo::Pack({
      .Write = Op->Mask,
      .CanEliminate = true,
    });
  }

  case OP_INVALIDATEFLAGS: {
    auto Op = IROp->C<IR::IROp_InvalidateFlags>();
    unsigned Flags = 0;

    // TODO: Make this translation less silly
    if (Op->Flags & (1u << X86State::RFLAG_SF_RAW_LOC)) {
      Flags |= FLAG_N;
    }

    if (Op->Flags & (1u << X86State::RFLAG_ZF_RAW_LOC)) {
      Flags |= FLAG_Z;
    }

    if (Op->Flags & (1u << X86State::RFLAG_CF_RAW_LOC)) {
      Flags |= FLAG_C;
    }

    if (Op->Flags & (1u << X86State::RFLAG_OF_RAW_LOC)) {
      Flags |= FLAG_V;
    }

    if (Op->Flags & (1u << X86State::RFLAG_PF_RAW_LOC)) {
      Flags |= FLAG_P;
    }

    if (Op->Flags & (1u << X86State::RFLAG_AF_RAW_LOC)) {
      Flags |= FLAG_A;
    }

    // The mental model of InvalidateFlags is writing undefined values to all
    // of the selected flags, allowing the write-after-write optimizations to
    // optimize invalidate-after-write for free.
    return FlagInfo::Pack({
      .Write = Flags,
      .CanEliminate = true,
    });
  }

  default: LOGMAN_THROW_A_FMT(false, "invalid special op"); FEX_UNREACHABLE;
  }

  FEX_UNREACHABLE;
}

// General purpose dead code elimination. Returns whether flag handling should
// be skipped (because it was removed or could not possibly affect flags).
bool DeadFlagCalculationEliminination::EliminateDeadCode(IREmitter* IREmit, Ref CodeNode, IROp_Header* IROp) {
  // Can't remove anything used or with side effects. Under fexc_slice1, guest memory ops (faults) and
  // SIMD FP ops (sticky FPSR/MXCSR flags) are architecturally observable even when their value is overwritten
  // before use (e.g., deferred/pinned avx_high upper half overwritten by a later AVX op or VZEROALL).
  if (CodeNode->GetUses() > 0 || IR::HasSideEffects(IROp->Op) ||
      (fexc_slice1 && (FexcPrecision::GuestMemOp(IROp->Op) || FexcPrecision::SimdFPOp(IROp->Op)))) {
    return false;
  }

  IREmit->Remove(CodeNode);
  return true;
}

CondClass DeadFlagCalculationEliminination::X86ToArmFloatCond(CondClass X86) {
  // Table of x86 condition codes that map to arm64 condition codes, in the
  // sense that fcmp+axflag+branch(x86) is equivalent to fcmp+branch(arm).
  //
  // Raw Arm FCMP/FCMPE NZCV: GT=0010, EQ=0110, LT=1000, UN=0011.
  //   jae (CF=0: GT|EQ)       -> UGE -> FGE (N==V): GT=T, EQ=T, LT=F, UN=F
  //   ja  (CF=0&ZF=0: GT)     -> UGT -> FGT (Z=0&N==V): GT=T, EQ=F, LT=F, UN=F
  //   jb  (CF=1: LT|UN)       -> ULT -> SLT (N!=V): GT=F, EQ=F, LT=T, UN=T
  //   jbe (CF=1|ZF=1: LT|EQ|UN)-> ULE -> SLE (Z=1|N!=V): GT=F, EQ=T, LT=T, UN=T
  //
  // E/LE would be "equal or unordered" (since SF=OF=0 after COMISS), which has
  // no single raw Arm FCMP condition code (raw Arm SLE is true on LT too!).
  switch (X86) {
  case CondClass::UGE /* AE */: return CondClass::FGE /* GE */;
  case CondClass::UGT /* A  */: return CondClass::FGT /* GT */;
  case CondClass::ULT /* B  */: return CondClass::SLT /* LT */;
  case CondClass::ULE /* BE */: return CondClass::SLE /* LE */;
  default: return CondClass::AL;
  }
}

void DeadFlagCalculationEliminination::FoldBranch(IREmitter* IREmit, IRListView& CurrentIR, IROp_CondJump* Op, Ref CodeNode) {
  // Skip past StoreRegisters / StorePF / StoreAF / GuestOpcode / InvalidateFlags at the end -- they don't touch NZCV.
  auto PrevWrap = CodeNode->Header.Previous;
  while (true) {
    auto PrevOp = CurrentIR.GetOp<IR::IROp_Header>(PrevWrap)->Op;
    if (PrevOp == OP_STOREREGISTER || PrevOp == OP_STOREPF || PrevOp == OP_STOREAF ||
        PrevOp == OP_GUESTOPCODE || PrevOp == OP_INVALIDATEFLAGS) {
      PrevWrap = CurrentIR.GetNode(PrevWrap)->Header.Previous;
      continue;
    }
    break;
  }

  auto Prev = CurrentIR.GetOp<IR::IROp_Header>(PrevWrap);
  if (Prev->Op == OP_AXFLAG) {
    // Pattern match a branch fed by AXFLAG.
    CondClass ArmCond = X86ToArmFloatCond(Op->Cond);
    if (ArmCond == CondClass::AL) {
      return;
    }

    Op->Cond = ArmCond;
  } else if (Prev->Op == OP_SUBNZCV) {
    // Pattern match a branch fed by a compare. We could also handle bit tests
    // here, but tbz/tbnz has a limited offset range which we don't have a way to
    // deal with yet. Let's hope that's not a big deal.
    if (!(Op->Cond == CondClass::NEQ || Op->Cond == CondClass::EQ) || (Prev->Size < OpSize::i32Bit)) {
      return;
    }

    auto SecondArg = CurrentIR.GetOp<IR::IROp_Header>(Prev->Args[1]);
    if (SecondArg->Op != OP_INLINECONSTANT || SecondArg->C<IR::IROp_InlineConstant>()->Constant != 0) {
      return;
    }

    // We've matched. Fold the compare into branch.
    IREmit->ReplaceNodeArgument(CodeNode, 0, CurrentIR.GetNode(Prev->Args[0]));
    IREmit->ReplaceNodeArgument(CodeNode, 1, CurrentIR.GetNode(Prev->Args[1]));
    Op->FromNZCV = false;
    Op->CompareSize = Prev->Size;
  } else {
    return;
  }

  // The compare/test/axflag sets flags but does not write registers. Flags are
  // dead after the jump. The jump does not read flags anymore.  There is no
  // intervening instruction. Therefore the compare is dead.
  IREmit->Remove(CurrentIR.GetNode(PrevWrap));
}

bool DeadFlagCalculationEliminination::SinkComissFlags(IREmitter* IREmit, IRListView& CurrentIR, IROp_CondJump* Op, Ref CodeNode,
                                                       uint32_t TrueID, uint32_t FalseID, ControlFlowGraph& CFG) {
  if (!Op->FromNZCV || TrueID == FalseID) {
    return false;
  }

  const uint32_t TrueFlags = CFG.Get(TrueID)->Flags;
  const uint32_t FalseFlags = CFG.Get(FalseID)->Flags;

  auto TrySinkTo = [&](OrderedNodeWrapper SinkBlockWrap, uint32_t SinkID, uint32_t SinkFlags, uint32_t OtherFlags) -> bool {
    if (CFG.Get(SinkID)->Predecessors.size() != 1 || FexcIsCanonicalStop(SinkID)) {
      return false;
    }
    auto SinkBlockNode = CurrentIR.GetNode(SinkBlockWrap);
    auto SinkBlockOp = CurrentIR.GetOp<IROp_CodeBlock>(SinkBlockNode);
    if (SinkBlockOp->EntryPoint) {
      return false;
    }
    auto BeginNode = CurrentIR.GetNode(SinkBlockOp->Begin);
    auto FirstWrap = BeginNode->Header.Next;
    while (true) {
      auto FirstOp = CurrentIR.GetOp<IROp_Header>(FirstWrap)->Op;
      if (FirstOp == OP_CONSTANT || FirstOp == OP_INLINECONSTANT || FirstOp == OP_INLINEENTRYPOINTOFFSET) {
        FirstWrap = CurrentIR.GetNode(FirstWrap)->Header.Next;
        continue;
      }
      if (FirstOp != OP_EXITFUNCTION) {
        return false;
      }
      break;
    }

    Ref StorePFNode = nullptr;
    Ref StoreAFNode = nullptr;
    auto CurWrap = CodeNode->Header.Previous;
    while (true) {
      auto CurNode = CurrentIR.GetNode(CurWrap);
      auto CurOp = CurrentIR.GetOp<IROp_Header>(CurNode)->Op;
      if (CurOp == OP_STOREREGISTER || CurOp == OP_STOREPF || CurOp == OP_STOREAF ||
          CurOp == OP_GUESTOPCODE || CurOp == OP_INVALIDATEFLAGS) {
        if (CurOp == OP_STOREPF && !StorePFNode) {
          StorePFNode = CurNode;
        } else if (CurOp == OP_STOREAF && !StoreAFNode) {
          StoreAFNode = CurNode;
        }
        CurWrap = CurNode->Header.Previous;
        continue;
      }
      break;
    }

    auto PrevNode = CurrentIR.GetNode(CurWrap);
    auto PrevOp = CurrentIR.GetOp<IROp_Header>(PrevNode);

    const CondClass ArmCond = X86ToArmFloatCond(Op->Cond);
    const bool SinkAxflag = PrevOp->Op == OP_AXFLAG && PrevOp->Args[0].IsInvalid() && ArmCond != CondClass::AL &&
                            (OtherFlags & FLAG_NZCV) == 0 && (SinkFlags & FLAG_NZCV) != 0;

    // ComissFlags() emits V_inv (NZCVSelect), StorePF, StoreAF directly before AXFlag.
    // Scan backwards from PrevNode (stopping at any NZCV writer, fault point, or block start) to find them.
    if (PrevOp->Op == OP_AXFLAG) {
      auto WalkWrap = PrevNode->Header.Previous;
      while (true) {
        auto WalkNode = CurrentIR.GetNode(WalkWrap);
        auto WalkOp = CurrentIR.GetOp<IROp_Header>(WalkNode);
        if (WalkOp->Op == OP_BEGINBLOCK || WalkOp->Op == OP_FCMP) {
          break;
        }
        if ((Classify(WalkOp).Write() & FLAG_NZCV) != 0 || IR::ImplicitFlagClobber(WalkOp->Op) ||
            (fexc_slice1 && FexcPrecision::FaultPoint(WalkOp->Op))) {
          break;
        }
        if (WalkOp->Op == OP_STOREPF && !StorePFNode) {
          StorePFNode = WalkNode;
        } else if (WalkOp->Op == OP_STOREAF && !StoreAFNode) {
          StoreAFNode = WalkNode;
        }
        WalkWrap = WalkNode->Header.Previous;
      }
    }

    bool SinkPF = false;
    Ref VNode = nullptr;
    IR::OpSize VSize = OpSize::i64Bit;
    IR::OpSize PFSize = OpSize::i8Bit;
    CondClass VCond = CondClass::FNU;
    uint64_t VC0 = 1, VC1 = 0;
    if (SinkAxflag && StorePFNode && (OtherFlags & FLAG_P) == 0 && (SinkFlags & FLAG_P) != 0) {
      auto StorePFOp = CurrentIR.GetOp<IROp_StorePF>(StorePFNode);
      PFSize = StorePFOp->Header.Size;
      VNode = CurrentIR.GetNode(StorePFOp->Value);
      auto VOp = CurrentIR.GetOp<IROp_Header>(VNode);
      if (VNode->GetUses() == 1 && VOp->Op == OP_NZCVSELECT) {
        auto VSel = VOp->C<IROp_NZCVSelect>();
        if (VSel->Cond == CondClass::FNU || VSel->Cond == CondClass::VC) {
          auto C0Op = CurrentIR.GetOp<IROp_Header>(VSel->TrueVal);
          auto C1Op = CurrentIR.GetOp<IROp_Header>(VSel->FalseVal);
          if (C0Op->Op == OP_INLINECONSTANT && C1Op->Op == OP_INLINECONSTANT) {
            // Confirm VNode is in this block before PrevNode with no intervening NZCV clobber or fault point.
            bool Found = false;
            bool Clean = true;
            auto WalkWrap = PrevNode->Header.Previous;
            while (true) {
              auto WalkNode = CurrentIR.GetNode(WalkWrap);
              if (WalkNode == VNode) {
                Found = true;
                break;
              }
              auto WalkOp = CurrentIR.GetOp<IROp_Header>(WalkNode);
              if (WalkOp->Op == OP_BEGINBLOCK) {
                break;
              }
              if ((Classify(WalkOp).Write() & FLAG_NZCV) != 0 || IR::ImplicitFlagClobber(WalkOp->Op) ||
                  (fexc_slice1 && FexcPrecision::FaultPoint(WalkOp->Op))) {
                Clean = false;
                break;
              }
              WalkWrap = WalkNode->Header.Previous;
            }
            if (Found && Clean) {
              SinkPF = true;
              VSize = VOp->Size;
              VCond = VSel->Cond;
              VC0 = C0Op->C<IROp_InlineConstant>()->Constant;
              VC1 = C1Op->C<IROp_InlineConstant>()->Constant;
            }
          }
        }
      }
    }

    bool SinkAF = false;
    Ref ANode = nullptr;
    IR::OpSize AFSize = OpSize::i8Bit;
    uint64_t AFConst = 0;
    if (PrevOp->Op == OP_AXFLAG && StoreAFNode && (OtherFlags & FLAG_A) == 0 && (SinkFlags & FLAG_A) != 0) {
      auto StoreAFOp = CurrentIR.GetOp<IROp_StoreAF>(StoreAFNode);
      AFSize = StoreAFOp->Header.Size;
      ANode = CurrentIR.GetNode(StoreAFOp->Value);
      auto AOp = CurrentIR.GetOp<IROp_Header>(ANode);
      if (AOp->Op == OP_CONSTANT && AOp->C<IROp_Constant>()->Constant == 0) {
        SinkAF = true;
        AFConst = 0;
      } else if (AOp->Op == OP_INLINECONSTANT && AOp->C<IROp_InlineConstant>()->Constant == 0) {
        SinkAF = true;
        AFConst = 0;
      }
    }

    if (!SinkAxflag && !SinkPF && !SinkAF) {
      return false;
    }

    Ref SavedCursor = IREmit->GetWriteCursor();
    IREmit->SetWriteCursor(BeginNode);
    if (SinkPF) {
      Ref NewV = IREmit->_NZCVSelect(VSize, VCond, IREmit->_InlineConstant(VC0), IREmit->_InlineConstant(VC1));
      IREmit->_StorePF(NewV, PFSize);
      IREmit->Remove(StorePFNode);
      IREmit->Remove(VNode);
    }
    if (SinkAF) {
      IREmit->_StoreAF(IREmit->_Constant(AFConst), AFSize);
      IREmit->Remove(StoreAFNode);
      if (ANode->GetUses() == 0) {
        IREmit->Remove(ANode);
      }
    }
    if (SinkAxflag) {
      IREmit->_AXFlag(IREmit->Invalid());
      Op->Cond = ArmCond;
      IREmit->Remove(PrevNode);
    }
    IREmit->SetWriteCursor(SavedCursor);
    return true;
  };

  if (TrySinkTo(Op->TrueBlock, TrueID, TrueFlags, FalseFlags)) {
    return true;
  }
  return TrySinkTo(Op->FalseBlock, FalseID, FalseFlags, TrueFlags);
}

/**
 * @brief This pass removes dead code locally.
 */
bool DeadFlagCalculationEliminination::ProcessBlock(IREmitter* IREmit, IRListView& CurrentIR, Ref Block, ControlFlowGraph& CFG) {
  uint32_t FlagsRead = FLAG_ALL;

  // Reverse iteration is not yet working with the iterators
  auto BlockIROp = CurrentIR.GetOp<IR::IROp_CodeBlock>(Block);

  // We grab these nodes this way so we can iterate easily
  auto CodeBegin = CurrentIR.at(BlockIROp->Begin);
  auto CodeLast = CurrentIR.at(BlockIROp->Last);

  // Advance past EndBlock to get at the exit.
  --CodeLast;

  // Initialize the FlagsRead mask according to the exit instruction.
  auto [ExitNode, ExitOp] = CodeLast();
  if (ExitOp->Op == IR::OP_CONDJUMP) {
    auto Op = ExitOp->C<IR::IROp_CondJump>();
    FlagsRead = CFG.Get(Op->TrueBlock)->Flags | CFG.Get(Op->FalseBlock)->Flags;
  } else if (ExitOp->Op == IR::OP_JUMP) {
    FlagsRead = CFG.Get(ExitOp->Args[0])->Flags;
  }

  bool HasAccess = false;
  // Iterate the block in reverse
  while (true) {
    auto [CodeNode, IROp] = CodeLast();

    // slice1: the incoming flags are live at the start of every instruction that has a guest memory access or a #DE
    // check (the fault point reads them; an InvalidateFlags of the same instruction must not hide them from the
    // instruction start).
    if (fexc_slice1) {
      if (FexcPrecision::FaultPoint(IROp->Op)) {
        HasAccess = true;
      } else if (IROp->Op == OP_GUESTOPCODE) {
        if (HasAccess) {
          FlagsRead |= FLAG_ALL;
        }
        HasAccess = false;
      }
    }

    // Optimizing flags can cause earlier flag reads to become dead but dead
    // flag reads should not impede optimiation of earlier dead flag writes.
    // We must DCE as we go to ensure we converge in a single iteration.
    if (!EliminateDeadCode(IREmit, CodeNode, IROp)) {
      // Optimiation algorithm: For each flag written...
      //
      //  If the flag has a later read (per FlagsRead), remove the flag from
      //  FlagsRead, since the reader is covered by this write.
      //
      //  Else, there is no later read, so remove the flag write (if we can).
      //  This is the active part of the optimization.
      //
      // Then, add each flag read to FlagsRead.
      //
      // This order is important: instructions that read-modify-write flags
      // (like adcs) first read flags, then write flags. Since we're iterating
      // the block backwards, that means we handle the write first.
      struct FlagInfo Info = Classify(IROp);

      if (!Info.Trivial()) {
        bool Eliminated = false;

        if ((FlagsRead & Info.Write()) == 0) {
          // natemu slice1 (I5a): an FCmp (COMISS/UCOMISS) whose flags are dead still raises its MXCSR flags (IE, DE).
          if ((Info.CanEliminate() || Info.Replacement()) && CodeNode->GetUses() == 0 && !(fexc_slice1 && IROp->Op == OP_FCMP)) {
            IREmit->Remove(CodeNode);
            Eliminated = true;
          } else if (Info.Replacement()) {
            IROp->Op = Info.Replacement();
          }
        } else if (Info.ReplacementNoWrite() && CodeNode->GetUses() == 0) {
          IROp->Op = Info.ReplacementNoWrite();
        }

        // If we don't care about the sign or carry, we can optimize testnz.
        // Carry is inverted between testz and testnz so we check that too. Note
        // this flag is outside of the if, since the TestNZ might result from
        // optimizing AndWithFlags, and we need to converge locally in a single
        // iteration.
        if (IROp->Op == OP_TESTNZ && IROp->Size < OpSize::i32Bit && !(FlagsRead & (FLAG_N | FLAG_C))) {
          IROp->Op = OP_TESTZ;
        }

        FlagsRead &= ~Info.Write();

        // If we eliminated the instruction, we eliminate its read too. This
        // check is required to ensure the pass converges locally in a single
        // iteration.
        if (!Eliminated) {
          FlagsRead |= Info.Read();
        }
      }
    }

    // Iterate in reverse
    if (CodeLast == CodeBegin) {
      break;
    }
    --CodeLast;
  }

  // Stage 2 Variant C (B6): pin FlagsRead = FLAG_ALL at every canonical RegionStop block so predecessors never drop
  // live flags before entering a stop boundary, even if the header's first instruction overwrites all flags.
  if (FexcIsCanonicalStop(BlockIROp->ID)) {
    FlagsRead = FLAG_ALL;
  }

  // For the purposes of global propagation, the content of our progress doesn't
  // matter -- only the difference in our final FlagsRead contributes to changes
  // in the predecessors.
  uint32_t OldFlagsRead = CFG.Get(BlockIROp->ID)->Flags;
  CFG.Get(BlockIROp->ID)->Flags = FlagsRead;
  return (OldFlagsRead != FlagsRead);
}

void DeadFlagCalculationEliminination::OptimizeParity(IREmitter* IREmit, IRListView& CurrentIR, ControlFlowGraph& CFG) {
  // Mapping for flags inside this pass.
  const uint8_t PARTIAL = 0;
  const uint8_t FULL = 1;

  auto EvalStorePF = [&](IROp_Header* IROp) -> bool {
    auto Op = IROp->C<IR::IROp_StorePF>();
    auto Generator = CurrentIR.GetOp<IR::IROp_Header>(Op->Value);
    if (Generator->Op == OP_NZCVSELECT) {
      auto C0 = CurrentIR.GetOp<IR::IROp_Header>(Generator->Args[0]);
      auto C1 = CurrentIR.GetOp<IR::IROp_Header>(Generator->Args[1]);
      if (C0->Op == C1->Op && C0->Op == OP_INLINECONSTANT) {
        auto IC0 = CurrentIR.GetOp<IR::IROp_InlineConstant>(Generator->Args[0]);
        auto IC1 = CurrentIR.GetOp<IR::IROp_InlineConstant>(Generator->Args[1]);
        // We need the full 8 if the constant has upper bits set.
        return ((IC0->Constant | IC1->Constant) & ~1) != 0;
      }
    }
    return true;
  };

  if (fexc_region) {
    // Stage 2 Variant C (B6): force Full = true at entry A and every canonical RegionStop block, and iterate
    // forward dataflow to fixed point before rewriting OP_PARITY.
    for (auto [Block, BlockHeader] : CurrentIR.GetBlocks()) {
      auto ID = BlockHeader->C<IROp_CodeBlock>()->ID;
      CFG.Get(ID)->Flags = PARTIAL;
    }

    auto EntryFull = [&](const IROp_CodeBlock* BlockIROp) -> bool {
      const auto ID = BlockIROp->ID;
      const auto& Predecessors = CFG.Get(ID)->Predecessors;
      if (Predecessors.empty() || BlockIROp->EntryPoint || FexcIsCanonicalStop(ID)) {
        return true;
      }
      for (auto Pred : Predecessors) {
        if (CFG.Get(Pred)->Flags == FULL) {
          return true;
        }
      }
      return false;
    };

    bool Changed = true;
    while (Changed) {
      Changed = false;
      for (auto [Block, BlockHeader] : CurrentIR.GetBlocks()) {
        auto BlockIROp = BlockHeader->C<IROp_CodeBlock>();
        bool Full = EntryFull(BlockIROp);
        for (auto [CodeNode, IROp] : CurrentIR.GetCode(Block)) {
          if (IROp->Op == OP_STOREPF) {
            Full = EvalStorePF(IROp);
          }
        }
        const uint8_t Next = Full ? FULL : PARTIAL;
        if (CFG.Get(BlockIROp->ID)->Flags != Next) {
          CFG.Get(BlockIROp->ID)->Flags = Next;
          Changed = true;
        }
      }
    }

    for (auto [Block, BlockHeader] : CurrentIR.GetBlocks()) {
      auto BlockIROp = BlockHeader->C<IROp_CodeBlock>();
      bool Full = EntryFull(BlockIROp);
      for (auto [CodeNode, IROp] : CurrentIR.GetCode(Block)) {
        if (IROp->Op == OP_STOREPF) {
          Full = EvalStorePF(IROp);
        } else if (IROp->Op == OP_PARITY && !Full) {
          auto Parity = IROp->C<IROp_Parity>();
          Ref Value = CurrentIR.GetNode(Parity->Raw);
          if (Parity->Invert) {
            IREmit->SetWriteCursor(CodeNode);
            Value = IREmit->_Xor(OpSize::i32Bit, Value, IREmit->_InlineConstant(1));
          }
          IREmit->ReplaceUsesWithAfter(CodeNode, Value, CurrentIR.at(CodeNode));
          IREmit->Remove(CodeNode);
        }
      }
    }
    return;
  }

  // Initialize conservatively: all blocks need full parity. This initialization
  // matters for proper handling of backedges.
  for (auto [Block, BlockHeader] : CurrentIR.GetBlocks()) {
    auto ID = BlockHeader->C<IROp_CodeBlock>()->ID;
    CFG.Get(ID)->Flags = FULL;
  }

  for (auto [Block, BlockHeader] : CurrentIR.GetBlocks()) {
    const auto ID = BlockHeader->C<IROp_CodeBlock>()->ID;
    const auto& Predecessors = CFG.Get(ID)->Predecessors;
    bool Full = false;

    if (Predecessors.empty()) {
      // Conservatively assume there was full parity before the start block
      Full = true;
    } else {
      // If any predecessor needs full parity at the end, we need full parity.
      for (auto Pred : Predecessors) {
        Full |= (CFG.Get(Pred)->Flags == FULL);
      }
    }

    for (auto [CodeNode, IROp] : CurrentIR.GetCode(Block)) {
      if (IROp->Op == OP_STOREPF) {
        Full = EvalStorePF(IROp);
      } else if (IROp->Op == OP_PARITY && !Full) {
        // Eliminate parity calculations if it's only 1-bit.
        auto Parity = IROp->C<IROp_Parity>();
        Ref Value = CurrentIR.GetNode(Parity->Raw);

        if (Parity->Invert) {
          IREmit->SetWriteCursor(CodeNode);
          Value = IREmit->_Xor(OpSize::i32Bit, Value, IREmit->_InlineConstant(1));
        }

        IREmit->ReplaceUsesWithAfter(CodeNode, Value, CurrentIR.at(CodeNode));
        IREmit->Remove(CodeNode);
      }
    }

    // Record our final state for our successors to read.
    CFG.Get(ID)->Flags = Full ? FULL : PARTIAL;
  }
}

void DeadFlagCalculationEliminination::Run(IREmitter* IREmit) {
  FEXCORE_PROFILE_SCOPED("PassManager::DFE");
  if (fexc_slice1) {
    FexcPrecision::PlaceFlushes(IREmit);   // natemu slice1 (AFP fallback chunk 3a): software DAZ/FTZ flushes, before the checks
    FexcPrecision::PlaceFmaSanitize(IREmit);   // natemu slice1 (AFP fallback chunk 3b, row 10): no spurious IE from inf*0 + QNaN
    FexcPrecision::PlaceFmaChecks(IREmit);   // natemu slice1 (AFP accurate chunk 4): the NaN check of each FMA, accurate mode without AFP
    FexcPrecision::PlaceFPChecks(IREmit);   // natemu slice1 (I5c): unmasked floating-point exception checks (fault points)
    FexcPrecision::MarkUpperZero(IREmit);   // natemu slice1 (no AFP): the scalar ops whose upper bits are known zero, after the rewrites
  }

  auto CurrentIR = IREmit->ViewIR();
  Worklist.clear();   // (empty after every run: the loop below drains it)

  // Initialize CFG
  ControlFlowGraph CFG {.BlockMap = BlockMap, .IR = CurrentIR};
  CFG.Init(Worklist, CurrentIR.GetHeader()->BlockCount);

  // Gather CFG
  for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
    auto Block = BlockHeader->C<IROp_CodeBlock>();
    auto CodeLast = CurrentIR.at(Block->Last);
    --CodeLast;
    auto [ExitNode, ExitOp] = CodeLast();
    if (ExitOp->Op == IR::OP_CONDJUMP) {
      auto Op = ExitOp->C<IR::IROp_CondJump>();

      CFG.RecordEdge(Block->ID, Op->TrueBlock);
      CFG.RecordEdge(Block->ID, Op->FalseBlock);
    } else if (ExitOp->Op == IR::OP_JUMP) {
      CFG.RecordEdge(Block->ID, ExitOp->Args[0]);
    }

    CFG.Get(Block->ID)->Node = BlockNode;
  }

  // After processing a block, if we made progress, we must process its
  // predecessors to propagate globally. A block will be reprocessed only if
  // there is a loop backedge.
  for (; !Worklist.empty(); Worklist.pop_back()) {
    auto Block = Worklist.back();
    auto Info = CFG.Get(Block);
    Info->InWorklist = false;

    if (ProcessBlock(IREmit, CurrentIR, Info->Node, CFG)) {
      for (auto Pred : Info->Predecessors) {
        CFG.AddWorklist(Worklist, Pred);
      }
    }
  }

  // Fold compares into branches now that we're otherwise optimized. This needs
  // to run after eliminating carries etc and it needs the global flag metadata.
  // But it only needs to run once, we don't do it in the loop.
  for (auto [Block, _] : CurrentIR.GetBlocks()) {
    // Grab the jump
    auto BlockIROp = CurrentIR.GetOp<IR::IROp_CodeBlock>(Block);
    auto CodeLast = CurrentIR.at(BlockIROp->Last);
    --CodeLast;

    auto [ExitNode, ExitOp] = CodeLast();
    if (ExitOp->Op == IR::OP_CONDJUMP) {
      auto Op = ExitOp->CW<IR::IROp_CondJump>();
      const uint32_t TrueID = CurrentIR.GetOp<IR::IROp_CodeBlock>(Op->TrueBlock)->ID;
      const uint32_t FalseID = CurrentIR.GetOp<IR::IROp_CodeBlock>(Op->FalseBlock)->ID;
      uint32_t FlagsOut = CFG.Get(TrueID)->Flags | CFG.Get(FalseID)->Flags;

      if ((FlagsOut & FLAG_NZCV) == 0 && Op->FromNZCV &&
          !FexcIsCanonicalStop(TrueID) && !FexcIsCanonicalStop(FalseID)) {
        FoldBranch(IREmit, CurrentIR, Op, ExitNode);
      } else if (Op->FromNZCV) {
        if (SinkComissFlags(IREmit, CurrentIR, Op, ExitNode, TrueID, FalseID, CFG)) {
          CurrentIR = IREmit->ViewIR();
        }
      }
    }
  }

  if (CurrentIR.GetHeader()->ReadsParity) {
    OptimizeParity(IREmit, CurrentIR, CFG);
  }

  // natemu slice1: compute fexc_pre_nzcv AFTER dead-flag elimination so eliminated/replaced pre-fault flag
  // writes never emit a dead `mrs x25, nzcv`.
  if (fexc_slice1) {
    auto FinalIR = IREmit->ViewIR();
    fexc_pre_nzcv.clear();
    Ref Guest = nullptr;
    uint64_t GuestOffset = 0;
    bool Writer = false, Saved = false;
    for (auto [BlockNode, BlockHeader] : FinalIR.GetBlocks()) {
      for (auto [CodeNode, IROp] : FinalIR.GetCode(BlockNode)) {
        if (IROp->Op == OP_GUESTOPCODE) {
          Guest = CodeNode;
          GuestOffset = IROp->C<IROp_GuestOpcode>()->GuestEntryOffset;
          Writer = Saved = false;
        } else if (FexcPrecision::FaultPoint(IROp->Op)) {
          if (Writer && !Saved && Guest) {
            // The JIT saves the incoming NZCV in a register at the instruction start (shim/fexc_sites.inc).
            fexc_pre_nzcv.insert(GuestOffset);
            Saved = true;
          }
        } else if (IROp->Op != OP_INVALIDATEFLAGS && ((Classify(IROp).Write() & FLAG_NZCV) || IR::ImplicitFlagClobber(IROp->Op))) {
          Writer = true;
        }
      }
    }
  }
}

fextl::unique_ptr<Pass> CreateDeadFlagCalculationEliminination() {
  return fextl::make_unique<DeadFlagCalculationEliminination>();
}

} // namespace FEXCore::IR
