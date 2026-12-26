#include <fexc_hook.h>
// SPDX-License-Identifier: MIT
/*
$info$
category: glue ~ Logic that binds various parts together
meta: glue|driver ~ Emulation mainloop related glue logic
tags: glue|driver
desc: Glues Frontend, OpDispatcher and IR Opts & Compilation, LookupCache, Dispatcher and provides the Execution loop entrypoint
$end_info$
*/

#include <cstdint>
#ifdef ZYDIS_DISASSEMBLER
#include <Zydis/Zydis.h>
#endif
#include "Interface/Core/ArchHelpers/Arm64Emitter.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/CPUID.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/OpcodeDispatcher.h"
#include "Interface/Core/JIT/JITClass.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/X86Tables/X86Tables.h"
#include <Interface/GDBJIT/GDBJIT.h>
#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/Passes/RegisterAllocationPass.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/RegisterAllocationData.h"
#include "Utils/Allocator.h"
#include "Utils/Allocator/HostAllocator.h"
#include "Utils/crc32.h"
#include <FEXCore/Utils/SpinWaitLock.h>
#include "Utils/variable_length_integer.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/Thunks.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/HLE/SourcecodeResolver.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/Event.h>
#include <FEXCore/Utils/File.h>
#include <FEXCore/Utils/LogManager.h>
#include "FEXCore/Utils/SignalScopeGuards.h"
#include <FEXCore/Utils/Threads.h>
#include <FEXCore/Utils/Profiler.h>
#include <FEXCore/Utils/SHMStats.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/set.h>
#include <FEXCore/fextl/sstream.h>
#include <FEXCore/fextl/vector.h>
#include <FEXHeaderUtils/Syscalls.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <fcntl.h>
#include <functional>
#include <mutex>
#include <queue>
#include <shared_mutex>
#include <signal.h>
#include <stdio.h>
#include <string_view>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <xxhash.h>

namespace FEXCore::Context {
ContextImpl::ContextImpl(const FEXCore::HostFeatures& Features)
  : HostFeatures {Features}
  , CPUID {this}
  , CodeCache {*this} {
  if (!Config.Is64BitMode()) {
    // When operating in 32-bit mode, the virtual memory we care about is only the lower 32-bits.
    Config.VirtualMemSize = 1ULL << 32;
  }

  if (Config.BlockJITNaming() || Config.GlobalJITNaming() || Config.LibraryJITNaming()) {
    // Only initialize symbols file if enabled. Ensures we don't pollute /tmp with empty files.
    Symbols.InitFile(Features.ProcessPID);
  }

  uint64_t FrequencyCounter = FEXCore::GetCycleCounterFrequency();
  if (FrequencyCounter && FrequencyCounter < FEXCore::Context::TSC_SCALE_MAXIMUM && Config.SmallTSCScale()) {
    // Scale TSC until it is at the minimum required.
    while (FrequencyCounter < FEXCore::Context::TSC_SCALE_MAXIMUM) {
      FrequencyCounter <<= 1;
      ++Config.TSCScale;
    }
  }

  // Track atomic TSO emulation configuration.
  UpdateAtomicTSOEmulationConfig();

#ifndef _WIN32
  // Check if the kernel supports getrandom().
  uint64_t Probe {};
  HostRNGAvailable = FHU::Syscalls::getrandom(&Probe, sizeof(Probe), 0) == sizeof(Probe);
#else
  HostRNGAvailable = true;
#endif

  DiskCache.Init(this);
}

struct GetFrameBlockInfoResult {
  const CPU::CPUBackend::JITCodeHeader* InlineHeader;
  const CPU::CPUBackend::JITCodeTail* InlineTail;
};
static GetFrameBlockInfoResult GetFrameBlockInfo(FEXCore::Core::CpuStateFrame* Frame) {
  const uint64_t BlockBegin = Frame->State.InlineJITBlockHeader;
  auto InlineHeader = reinterpret_cast<const CPU::CPUBackend::JITCodeHeader*>(BlockBegin);

  if (InlineHeader) {
    auto InlineTail = reinterpret_cast<const CPU::CPUBackend::JITCodeTail*>(Frame->State.InlineJITBlockHeader + InlineHeader->OffsetToBlockTail);
    return {InlineHeader, InlineTail};
  }

  return {InlineHeader, nullptr};
}

bool ContextImpl::IsAddressInCurrentBlock(FEXCore::Core::InternalThreadState* Thread, uint64_t Address, uint64_t Size) {
  auto [_, InlineTail] = GetFrameBlockInfo(Thread->CurrentFrame);
  return InlineTail && (Address + Size > InlineTail->RIP && Address < InlineTail->RIP + InlineTail->GuestSize);
}

bool ContextImpl::IsCurrentBlockSingleInst(FEXCore::Core::InternalThreadState* Thread) {
  auto [_, InlineTail] = GetFrameBlockInfo(Thread->CurrentFrame);
  return InlineTail && InlineTail->SingleInst;
}

uint64_t ContextImpl::GetGuestBlockEntry(FEXCore::Core::InternalThreadState* Thread) {
  auto [_, InlineTail] = GetFrameBlockInfo(Thread->CurrentFrame);
  return InlineTail ? InlineTail->RIP : 0;
}

uint64_t ContextImpl::RestoreRIPFromHostPC(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC) {
  const auto Frame = Thread->CurrentFrame;
  const uint64_t BlockBegin = Frame->State.InlineJITBlockHeader;
  auto [InlineHeader, InlineTail] = GetFrameBlockInfo(Thread->CurrentFrame);

  if (InlineHeader) {
    // Check if the host PC is currently within a code block.
    // If it is then RIP can be reconstructed from the beginning of the code block.
    // This is currently as close as FEX can get RIP reconstructions.
    if (HostPC >= reinterpret_cast<uint64_t>(BlockBegin) && HostPC < reinterpret_cast<uint64_t>(BlockBegin + InlineTail->Size)) {

      auto RIPEntry =
        reinterpret_cast<const uint8_t*>(Frame->State.InlineJITBlockHeader + InlineHeader->OffsetToBlockTail + InlineTail->OffsetToRIPEntries);

      // Reconstruct RIP from JIT entries for this block.
      uint64_t StartingHostPC = BlockBegin;
      uint64_t StartingGuestRIP = InlineTail->RIP;

      for (uint32_t i = 0; i < InlineTail->NumberOfRIPEntries; ++i) {
        auto Offset = FEXCore::Utils::vl64pair::Decode(RIPEntry);
        RIPEntry += Offset.Size;
        if (HostPC >= (StartingHostPC + Offset.IntegerARMPC)) {
          // We are beyond this entry, keep going forward.
          StartingHostPC += Offset.IntegerARMPC;
          StartingGuestRIP += Offset.IntegerX86RIP;
        } else {
          // Passed where the Host PC is at. Break now.
          break;
        }
      }
      return StartingGuestRIP;
    }
  }

  // Fallback to what is stored in the RIP currently.
  return Frame->State.rip;
}

uint32_t ContextImpl::ReconstructCompactedEFLAGS(FEXCore::Core::InternalThreadState* Thread, bool WasInJIT, const uint64_t* HostGPRs,
                                                 uint64_t PSTATE) {
  const auto Frame = Thread->CurrentFrame;
  uint32_t EFLAGS {};

  // Currently these flags just map 1:1 inside of the resulting value.
  for (size_t i = 0; i < FEXCore::Core::CPUState::NUM_EFLAG_BITS; ++i) {
    switch (i) {
    case X86State::RFLAG_CF_RAW_LOC:
    case X86State::RFLAG_PF_RAW_LOC:
    case X86State::RFLAG_AF_RAW_LOC:
    case X86State::RFLAG_TF_RAW_LOC:
    case X86State::RFLAG_ZF_RAW_LOC:
    case X86State::RFLAG_SF_RAW_LOC:
    case X86State::RFLAG_OF_RAW_LOC:
    case X86State::RFLAG_DF_RAW_LOC:
      // Intentionally do nothing.
      // These contain multiple bits which can corrupt other members when compacted.
      break;
    default: EFLAGS |= uint32_t {Frame->State.flags[i]} << i; break;
    }
  }

  uint32_t Packed_NZCV {};
  if (WasInJIT) {
    // If we were in the JIT then NZCV is in the CPU's PSTATE object.
    // Packed in to the same bit locations as RFLAG_NZCV_LOC.
    Packed_NZCV = PSTATE;

    // If we were in the JIT then PF and AF are in registers.
    // Move them to the CPUState frame now.
    Frame->State.pf_raw = HostGPRs[CPU::REG_PF.Idx()];
    Frame->State.af_raw = HostGPRs[CPU::REG_AF.Idx()];
  } else {
    // If we were not in the JIT then the NZCV state is stored in the CPUState RFLAG_NZCV_LOC.
    // SF/ZF/CF/OF are packed in a 32-bit value in RFLAG_NZCV_LOC.
    memcpy(&Packed_NZCV, &Frame->State.flags[X86State::RFLAG_NZCV_LOC], sizeof(Packed_NZCV));
  }

  uint32_t OF = (Packed_NZCV >> IR::OpDispatchBuilder::IndexNZCV(X86State::RFLAG_OF_RAW_LOC)) & 1;
  uint32_t CF = (Packed_NZCV >> IR::OpDispatchBuilder::IndexNZCV(X86State::RFLAG_CF_RAW_LOC)) & 1;
  uint32_t ZF = (Packed_NZCV >> IR::OpDispatchBuilder::IndexNZCV(X86State::RFLAG_ZF_RAW_LOC)) & 1;
  uint32_t SF = (Packed_NZCV >> IR::OpDispatchBuilder::IndexNZCV(X86State::RFLAG_SF_RAW_LOC)) & 1;

  // CF is inverted in our representation, undo the invert here.
  CF ^= 1;

  // Pack in to EFLAGS
  EFLAGS |= OF << X86State::RFLAG_OF_RAW_LOC;
  EFLAGS |= CF << X86State::RFLAG_CF_RAW_LOC;
  EFLAGS |= ZF << X86State::RFLAG_ZF_RAW_LOC;
  EFLAGS |= SF << X86State::RFLAG_SF_RAW_LOC;

  // PF calculation is deferred, calculate it now.
  // Popcount the 8-bit flag and then extract the lower bit.
  uint32_t PFByte = Frame->State.pf_raw & 0xff;
  uint32_t PF = std::popcount(PFByte ^ 1) & 1;
  EFLAGS |= PF << X86State::RFLAG_PF_RAW_LOC;

  // AF calculation is deferred, calculate it now.
  // XOR with PF byte and extract bit 4.
  uint32_t AF = ((Frame->State.af_raw ^ PFByte) & (1 << 4)) ? 1 : 0;
  EFLAGS |= AF << X86State::RFLAG_AF_RAW_LOC;

  uint8_t TFByte = Frame->State.flags[X86State::RFLAG_TF_RAW_LOC];
  EFLAGS |= (TFByte & 1) << X86State::RFLAG_TF_RAW_LOC;

  // DF is pretransformed, undo the transform from 1/-1 back to 0/1
  uint8_t DFByte = Frame->State.flags[X86State::RFLAG_DF_RAW_LOC];
  if (DFByte & 0x80) {
    EFLAGS |= 1 << X86State::RFLAG_DF_RAW_LOC;
  }

  return EFLAGS;
}

void ContextImpl::ReconstructXMMRegisters(const FEXCore::Core::InternalThreadState* Thread, __uint128_t* XMM_Low, __uint128_t* YMM_High) {
  const size_t MaximumRegisters = Config.Is64BitMode ? FEXCore::Core::CPUState::NUM_XMMS : 8;

  if (YMM_High != nullptr && HostFeatures.SupportsAVX) {
    const bool SupportsConvergedRegisters = HostFeatures.SupportsSVE256;

    if (SupportsConvergedRegisters) {
      ///< Output wants to de-interleave
      for (size_t i = 0; i < MaximumRegisters; ++i) {
        memcpy(&XMM_Low[i], &Thread->CurrentFrame->State.xmm.avx.data[i][0], sizeof(__uint128_t));
        memcpy(&YMM_High[i], &Thread->CurrentFrame->State.xmm.avx.data[i][2], sizeof(__uint128_t));
      }
    } else {
      ///< Matches what FEX wants with non-converged registers
      for (size_t i = 0; i < MaximumRegisters; ++i) {
        memcpy(&XMM_Low[i], &Thread->CurrentFrame->State.xmm.sse.data[i][0], sizeof(__uint128_t));
        memcpy(&YMM_High[i], &Thread->CurrentFrame->State.avx_high[i][0], sizeof(__uint128_t));
      }
    }
  } else {
    // Only support SSE, no AVX here, even if requested.
    memcpy(XMM_Low, Thread->CurrentFrame->State.xmm.sse.data, MaximumRegisters * sizeof(__uint128_t));
  }
}

void ContextImpl::SetXMMRegistersFromState(FEXCore::Core::InternalThreadState* Thread, const __uint128_t* XMM_Low, const __uint128_t* YMM_High) {
  const size_t MaximumRegisters = Config.Is64BitMode ? FEXCore::Core::CPUState::NUM_XMMS : 8;
  if (YMM_High != nullptr && HostFeatures.SupportsAVX) {
    const bool SupportsConvergedRegisters = HostFeatures.SupportsSVE256;

    if (SupportsConvergedRegisters) {
      ///< Output wants to de-interleave
      for (size_t i = 0; i < MaximumRegisters; ++i) {
        memcpy(&Thread->CurrentFrame->State.xmm.avx.data[i][0], &XMM_Low[i], sizeof(__uint128_t));
        memcpy(&Thread->CurrentFrame->State.xmm.avx.data[i][2], &YMM_High[i], sizeof(__uint128_t));
      }
    } else {
      ///< Matches what FEX wants with non-converged registers
      for (size_t i = 0; i < MaximumRegisters; ++i) {
        memcpy(&Thread->CurrentFrame->State.xmm.sse.data[i][0], &XMM_Low[i], sizeof(__uint128_t));
        memcpy(&Thread->CurrentFrame->State.avx_high[i][0], &YMM_High[i], sizeof(__uint128_t));
      }
    }
  } else {
    // Only support SSE, no AVX here, even if requested.
    memcpy(Thread->CurrentFrame->State.xmm.sse.data, XMM_Low, MaximumRegisters * sizeof(__uint128_t));
  }
}

void ContextImpl::SetFlagsFromCompactedEFLAGS(FEXCore::Core::InternalThreadState* Thread, uint32_t EFLAGS) {
  const auto Frame = Thread->CurrentFrame;
  for (size_t i = 0; i < FEXCore::Core::CPUState::NUM_EFLAG_BITS; ++i) {
    switch (i) {
    case X86State::RFLAG_OF_RAW_LOC:
    case X86State::RFLAG_CF_RAW_LOC:
    case X86State::RFLAG_ZF_RAW_LOC:
    case X86State::RFLAG_SF_RAW_LOC:
      // Intentionally do nothing.
      break;
    case X86State::RFLAG_AF_RAW_LOC:
      // AF stored in bit 4 in our internal representation. It is also
      // XORed with byte 4 of the PF byte, but we write that as zero here so
      // we don't need any special handling for that.
      Frame->State.af_raw = (EFLAGS & (1U << i)) ? (1 << 4) : 0;
      break;
    case X86State::RFLAG_PF_RAW_LOC:
      // PF is inverted in our internal representation.
      Frame->State.pf_raw = (EFLAGS & (1U << i)) ? 0 : 1;
      break;
    case X86State::RFLAG_DF_RAW_LOC:
      // DF is encoded as 1/-1
      Frame->State.flags[i] = (EFLAGS & (1U << i)) ? 0xff : 1;
      break;
    default: Frame->State.flags[i] = (EFLAGS & (1U << i)) ? 1 : 0; break;
    }
  }

  // Calculate packed NZCV. Note CF is inverted.
  uint32_t Packed_NZCV {};
  Packed_NZCV |= (EFLAGS & (1U << X86State::RFLAG_OF_RAW_LOC)) ? 1U << IR::OpDispatchBuilder::IndexNZCV(X86State::RFLAG_OF_RAW_LOC) : 0;
  Packed_NZCV |= (EFLAGS & (1U << X86State::RFLAG_CF_RAW_LOC)) ? 0 : 1U << IR::OpDispatchBuilder::IndexNZCV(X86State::RFLAG_CF_RAW_LOC);
  Packed_NZCV |= (EFLAGS & (1U << X86State::RFLAG_ZF_RAW_LOC)) ? 1U << IR::OpDispatchBuilder::IndexNZCV(X86State::RFLAG_ZF_RAW_LOC) : 0;
  Packed_NZCV |= (EFLAGS & (1U << X86State::RFLAG_SF_RAW_LOC)) ? 1U << IR::OpDispatchBuilder::IndexNZCV(X86State::RFLAG_SF_RAW_LOC) : 0;
  memcpy(&Frame->State.flags[X86State::RFLAG_NZCV_LOC], &Packed_NZCV, sizeof(Packed_NZCV));

  // Reserved, Read-As-1, Write-as-1
  Frame->State.flags[X86State::RFLAG_RESERVED_LOC] = 1;
  // Interrupt Flag. Can't be written by CPL-3 userland.
  Frame->State.flags[X86State::RFLAG_IF_LOC] = 1;
}

bool ContextImpl::InitCore() {
  if (CodeCache.IsGeneratingCache || FEXCore::Config::Get_ENABLECODECACHINGWIP()) {
    // Start with a larger code buffer to avoid resizes that would discard code
    StartMaximalCodeBuffer();
  }

  // Initialize the CPU core signal handlers & DispatcherConfig
  Dispatcher = FEXCore::CPU::Dispatcher::Create(this);

  // Set up the SignalDelegator config since core is initialized.
  SignalDelegation->SetConfig(Dispatcher->MakeSignalDelegatorConfig());

  if (Config.GdbServer) {
    // If gdbserver is enabled then this needs to be enabled.
    Config.NeedsPendingInterruptFaultCheck = true;
  }

  if constexpr (BLOCK_DEBUGGING) {
    // If the developer wants to do any single-stepping points or watch points.
    // Add them here.
    //
    // eg:
    // BlockDebuggerTracker.AllTargetSingleStep();
    // BlockDebuggerTracker.AddSingleStepTarget(0x14000'0000ULL);
    // BlockDebuggerTracker.AddWriteWatchPoint(0x420BA5ED);
  }

  return true;
}

void ContextImpl::HandleCallback(FEXCore::Core::InternalThreadState* Thread, uint64_t RIP) {
  static_cast<ContextImpl*>(Thread->CTX)->Dispatcher->ExecuteJITCallback(Thread->CurrentFrame, RIP);
}

void ContextImpl::ExecuteThread(FEXCore::Core::InternalThreadState* Thread) {
  // Update the thread pointer for Thunk return to the latest.
  Thread->CurrentFrame->Pointers.ThunkCallbackRet = SignalDelegation->GetThunkCallbackRET();

  Dispatcher->ExecuteDispatch(Thread->CurrentFrame);

  // If it is the parent thread that died then just leave
  // TODO: This doesn't make sense when the parent thread doesn't outlive its children
}

void ContextImpl::InitializeCompiler(FEXCore::Core::InternalThreadState* Thread) {
  Thread->OpDispatcher = fextl::make_unique<FEXCore::IR::OpDispatchBuilder>(this, Thread);
  Thread->OpDispatcher->SetMultiblock(Config.Multiblock);
  Thread->LookupCache = fextl::make_unique<FEXCore::LookupCache>(this);
  Thread->FrontendDecoder = fextl::make_unique<FEXCore::Frontend::Decoder>(Thread);
  Thread->PassManager = fextl::make_unique<FEXCore::IR::PassManager>(this);

  Thread->CurrentFrame->State.L1Pointer = Thread->LookupCache->GetL1Pointer();
  Thread->CurrentFrame->State.L1Mask = Thread->LookupCache->GetScaledL1PointerMask();

  Thread->CurrentFrame->Pointers.L2Pointer = Thread->LookupCache->GetPagePointer();

  Dispatcher->InitThreadPointers(Thread);

  // Create CPU backend
  Thread->CPUBackend = FEXCore::CPU::CreateArm64JITCore(this, Thread);

  // We finalize *after* the CPU backend is initialized, as the CPU backend will
  // provide necessary register information to the register allocation pass.
  Thread->PassManager->Finalize();
}

FEXCore::Core::InternalThreadState* ContextImpl::CreateThread(const FEXCore::Core::CPUState* NewThreadState) {
  FEXCore::Core::InternalThreadState* Thread = new FEXCore::Core::InternalThreadState {
    .CTX = this,
  };
  FEXCore::Allocator::VirtualName("FEXMem_ThreadState", Thread, sizeof(*Thread));

  // Copy over the new thread state to the new object
  if (NewThreadState) {
    memcpy(&Thread->CurrentFrame->State, NewThreadState, sizeof(FEXCore::Core::CPUState));
  }

  // Set up the thread manager state
  Thread->CurrentFrame->Thread = Thread;

  InitializeCompiler(Thread);

  Thread->CurrentFrame->State.DeferredSignalRefCount.Store(0);

  if (Config.BlockJITNaming() || Config.GlobalJITNaming() || Config.LibraryJITNaming()) {
    // Allocate a JIT symbol buffer only if enabled.
    Thread->SymbolBuffer = JITSymbols::AllocateBuffer();
  }

  return Thread;
}

void ContextImpl::DestroyThread(FEXCore::Core::InternalThreadState* Thread) {
  FEXCore::Allocator::VirtualProtect(&Thread->InterruptFaultPage, sizeof(Thread->InterruptFaultPage),
                                     Allocator::ProtectOptions::Read | Allocator::ProtectOptions::Write);
  delete Thread;
}

#ifndef _WIN32
void ContextImpl::UnlockAfterFork(FEXCore::Core::InternalThreadState* LiveThread, bool Child) {
  Allocator::UnlockAfterFork(LiveThread, Child);

  Profiler::PostForkAction(Child);
  if (Child) {
    if (CodeMapWriter) {
      CodeMapWriter->ResetAfterFork();
    }

    CodeInvalidationMutex.StealAndDropActiveLocks();
    if (Config.StrictInProcessSplitLocks) {
      StrictSplitLockMutex = 0;
    }
  } else {
    CodeInvalidationMutex.unlock();
    if (Config.StrictInProcessSplitLocks) {
      FEXCore::Utils::SpinWaitLock::unlock(&StrictSplitLockMutex);
    }
  }
}

void ContextImpl::LockBeforeFork(FEXCore::Core::InternalThreadState* Thread) {
  CodeInvalidationMutex.lock();
  Allocator::LockBeforeFork(Thread);
  if (Config.StrictInProcessSplitLocks) {
    FEXCore::Utils::SpinWaitLock::lock(&StrictSplitLockMutex);
  }
}
#endif

void ContextImpl::OnCodeBufferAllocated(const fextl::shared_ptr<CPU::CodeBuffer>& Buffer) {
  if (Config.GlobalJITNaming()) {
    Symbols.RegisterJITSpace(Buffer->GetBufferBase(), Buffer->TotalAllocationSize());
  }

  {
    std::scoped_lock lk {CodeBufferListLock};
    CodeBufferList.emplace_back(Buffer);
  }
}

void ContextImpl::ClearCodeCache(FEXCore::Core::InternalThreadState* Thread, bool NewCodeBuffer) {
  FEXCORE_PROFILE_INSTANT("ClearCodeCache");

  if (NewCodeBuffer) {
    // Allocate new CodeBuffer + L3 LookupCache and clear L1+L2 caches
    Thread->CPUBackend->ClearCache();
  } else {
    // Clear L1+L2 cache of this thread, and clear L3 cache across any threads using it
    auto lk = Thread->LookupCache->AcquireWriteLock();
    Thread->LookupCache->ClearCache(lk);
  }
  Allocator::VirtualDontNeed(Thread->CallRetStackBase, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
}

static void IRDumper(FEXCore::Core::InternalThreadState* Thread, IR::IREmitter* IREmitter, uint64_t GuestRIP) {
  FEXCore::File::File FD = FEXCore::File::File::GetStdERR();
  fextl::ostringstream out;
  auto NewIR = IREmitter->ViewIR();
  FEXCore::IR::Dump(&out, &NewIR);
  fextl::fmt::print(FD, "IR-ShouldDump-{} 0x{:x}:\n{}\n@@@@@\n", NewIR.PostRA() ? "post" : "pre", GuestRIP, out.str());
}

bool ContextImpl::CheckIfBlockIsCacheable(FEXCore::Core::InternalThreadState& Thread, uint64_t GuestRIP, uint64_t MaxInst) {
  return Thread.FrontendDecoder->CheckIfCacheable(Thread, reinterpret_cast<const uint8_t*>(GuestRIP), GuestRIP, MaxInst);
}

#include <fexc_slice1.inc>

ContextImpl::GenerateIRResult
ContextImpl::GenerateIR(FEXCore::Core::InternalThreadState* Thread, uint64_t GuestRIP, bool ExtendedDebugInfo, uint64_t MaxInst) {
  FEXCORE_PROFILE_SCOPED("GenerateIR");

  Thread->OpDispatcher->ResetWorkingList();
  fexc_cut = {};

  uint64_t TotalInstructions {0};
  uint64_t TotalInstructionsLength {0};

  bool HasCustomIR {};

  bool WantsDiskCachePatching = DiskCache.IsReadingDiskCache() || DiskCache.IsWritingDiskCache();

  if (HasCustomIRHandlers.load(std::memory_order_relaxed)) {
    std::shared_lock lk(CustomIRMutex);
    auto Handler = CustomIRHandlers.find(GuestRIP);
    if (Handler != CustomIRHandlers.end()) {
      TotalInstructions = 1;
      TotalInstructionsLength = 1;
      Handler->second.Handler(GuestRIP, Thread->OpDispatcher.get());
      HasCustomIR = true;
    }
  }

  if (!HasCustomIR) {
    const auto* GuestCode = reinterpret_cast<const uint8_t*>(GuestRIP);

    if (!fexc_region) {
      Thread->FrontendDecoder->DecodeLoop(GuestCode);
    }

    const auto* BlockInfo = Thread->FrontendDecoder->GetDecodedBlockInfo();
    const auto& CodeBlocks = BlockInfo->Blocks;

    Thread->OpDispatcher->BeginFunction(GuestRIP, &CodeBlocks, BlockInfo->TotalInstructionCount, BlockInfo->Is64BitMode,
                                        AreMonoHacksActive() && MonoBackpatcherBlock.load(std::memory_order_relaxed) == GuestRIP);

    const auto GPRSize = Thread->OpDispatcher->GetGPROpSize();

#ifdef ZYDIS_DISASSEMBLER
    const auto ZydisMachineMode = Config.Is64BitMode ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32;
    if (FEXCore::Config::Get_X86DISASSEMBLE()) {
      const uint64_t DecodedMin = Thread->FrontendDecoder->DecodedMinAddress;
      const uint64_t DecodedMax = Thread->FrontendDecoder->DecodedMaxAddress;
      LogMan::Msg::IFmt("Guest x86 Begin (RIP={:#x}, {:#x}-{:#x})", GuestRIP, DecodedMin, DecodedMax);
    }
#endif

    const size_t FexcNumBlocks = CodeBlocks.size();
    const bool FexcTrackZeroCfg = fexc_slice1 && FexcNumBlocks > 1 && FexcNumBlocks <= 32;
    uint32_t FexcCfgPreds[32] {};
    uint32_t FexcCfgSuccs[32] {};
    uint16_t FexcBlockMayWriteNonZero[32] {};
    uint16_t FexcBlockOutZeroMem[32] {};
    uint16_t FexcBlockOutZeroPin[32] {};
    uint32_t FexcEmittedBlocks = 0;
    if (FexcTrackZeroCfg) {
      for (size_t u = 0; u < FexcNumBlocks; ++u) {
        const auto& B = CodeBlocks[u];
        for (size_t k = 0; k < B.NumInstructions; ++k) {
          const auto& D = B.DecodedInstructions[k];
          if (D.FexcMap != FEXC_MAP_VEX) continue;
          const uint8_t VMap = D.FexcVex & 3;
          const uint8_t VPP = (D.FexcVex >> 2) & 3;
          const bool VL = (D.FexcVex & 16) != 0;
          const uint8_t VOp = D.FexcVexOp;
          if (VMap == 1 && VPP == 0 && VOp == 0x77) continue; // vzeroupper/vzeroall writes zero only
          if (!VL) continue; // 128-bit VEX architecturally only zeros avx_high
          if (D.Dest.IsGPR()) {
            const auto g = D.Dest.Data.GPR.GPR;
            if (g >= FEXCore::X86State::REG_XMM_0 && g <= FEXCore::X86State::REG_XMM_15) {
              FexcBlockMayWriteNonZero[u] |= uint16_t(1u << (g - FEXCore::X86State::REG_XMM_0));
            }
          } else if (D.Dest.IsNone()) {
            FexcBlockMayWriteNonZero[u] = 0xFFFFu;
          }
        }
      }
      if (fexc_region) {
        for (const auto& E : fexc_region_edges) {
          int u = -1, v = -1;
          for (size_t bi = 0; bi < FexcNumBlocks; ++bi) {
            if (u < 0 && E.src_pc >= CodeBlocks[bi].Entry && E.src_pc < CodeBlocks[bi].Entry + CodeBlocks[bi].Size) {
              u = int(bi);
            }
            if (v < 0 && E.target_rip == CodeBlocks[bi].Entry) {
              v = int(bi);
            }
          }
          if (u >= 0 && v >= 0) {
            FexcCfgSuccs[u] |= (1u << v);
            FexcCfgPreds[v] |= (1u << u);
          }
        }
      } else {
        // Extended blocks (--ext-conds): linear fall-through chain plus any direct internal branch targets.
        for (size_t u = 0; u < FexcNumBlocks; ++u) {
          if (u + 1 < FexcNumBlocks) {
            FexcCfgSuccs[u] |= (1u << (u + 1));
            FexcCfgPreds[u + 1] |= (1u << u);
          }
          const auto& B = CodeBlocks[u];
          if (B.NumInstructions > 0) {
            const auto& Last = B.DecodedInstructions[B.NumInstructions - 1];
            const uint8_t LM = Last.FexcMap, LOp = Last.OPRaw;
            const bool IsDirectBr =
              (LM == FEXC_MAP_PRIMARY && (LOp == 0xEB || LOp == 0xE9 || (LOp >= 0x70 && LOp <= 0x7F) || (LOp >= 0xE0 && LOp <= 0xE3))) ||
              (LM == FEXC_MAP_TWO && (LOp >= 0x80 && LOp <= 0x8F));
            if (IsDirectBr) {
              const uint64_t Target = Last.PC + Last.InstSize + uint64_t(int64_t(Last.Src[0].Literal()));
              for (size_t v = 0; v < FexcNumBlocks; ++v) {
                if (CodeBlocks[v].Entry == Target) {
                  FexcCfgSuccs[u] |= (1u << v);
                  FexcCfgPreds[v] |= (1u << u);
                  break;
                }
              }
            }
          }
        }
      }
    }

    for (size_t j = 0; j < CodeBlocks.size(); ++j) {
      const auto& Block = CodeBlocks[j];

      // Dispatch failures and invalid instructions terminate only the decoded
      // block that contains them. Other block targets in the same multiblock
      // compilation unit are independent entry paths.
      bool HadDispatchError {false};
      bool HadInvalidInst {false};

#ifdef ZYDIS_DISASSEMBLER
      if (FEXCore::Config::Get_X86DISASSEMBLE() && CodeBlocks.size() > 1) {
        LogMan::Msg::IFmt("  Block {} Entry={:#x} NumInsts={}", j, Block.Entry, Block.NumInstructions);
      }
#endif

      bool BlockInForceTSOValidRange = false;
      auto InstForceTSOIt = ForceTSOInstructions.end();
      if (ForceTSOValidRanges.Contains({Block.Entry, Block.Entry + Block.Size})) {
        if (auto It = ForceTSOInstructions.lower_bound(Block.Entry); It != ForceTSOInstructions.end() && *It < Block.Entry + Block.Size) {
          InstForceTSOIt = It;
          BlockInForceTSOValidRange = true;
        }
      }

      // Set the block entry point
      Thread->OpDispatcher->SetNewBlockIfChanged(Block.Entry);

      // Reset any block-specific state
      Thread->OpDispatcher->StartNewBlock();
      if (FexcTrackZeroCfg && j > 0) {
        const uint32_t Preds = FexcCfgPreds[j];
        const uint32_t EmittedPreds = Preds & FexcEmittedBlocks;
        const uint32_t UnemittedPreds = Preds & ~FexcEmittedBlocks;
        uint16_t InMem = 0, InPin = 0;
        if (EmittedPreds != 0) {
          InMem = 0xFFFFu;
          InPin = 0xFFFFu;
          for (uint32_t m = EmittedPreds; m;) {
            const uint32_t p = std::countr_zero(m);
            m &= m - 1;
            InMem &= FexcBlockOutZeroMem[p];
            InPin &= FexcBlockOutZeroPin[p];
          }
          if (UnemittedPreds != 0 && (InMem != 0 || InPin != 0)) {
            // Check whether block `j` dominates every unemitted predecessor (natural loop back-edge):
            // reachability from entry block 0 without passing through `j`.
            uint32_t ReachNoJ = 1u;
            for (uint32_t W = 1u; W;) {
              const uint32_t u = std::countr_zero(W);
              W &= W - 1;
              uint32_t Next = FexcCfgSuccs[u] & ~(1u << j) & ~ReachNoJ;
              ReachNoJ |= Next;
              W |= Next;
            }
            if ((ReachNoJ & UnemittedPreds) != 0) {
              InMem = 0;
              InPin = 0;
            } else {
              // All blocks reachable from `j` that can reach an unemitted back-edge predecessor form the cycle body.
              uint32_t FwdFromJ = 1u << j;
              for (uint32_t W = FwdFromJ; W;) {
                const uint32_t u = std::countr_zero(W);
                W &= W - 1;
                uint32_t Next = FexcCfgSuccs[u] & ~FwdFromJ;
                FwdFromJ |= Next;
                W |= Next;
              }
              uint32_t BwdToBack = UnemittedPreds;
              for (uint32_t W = BwdToBack; W;) {
                const uint32_t v = std::countr_zero(W);
                W &= W - 1;
                uint32_t Prev = FexcCfgPreds[v] & FwdFromJ & ~BwdToBack;
                BwdToBack |= Prev;
                W |= Prev;
              }
              uint32_t CycleBlocks = FwdFromJ & BwdToBack;
              uint16_t Kill = 0;
              for (uint32_t m = CycleBlocks; m;) {
                const uint32_t b = std::countr_zero(m);
                m &= m - 1;
                Kill |= FexcBlockMayWriteNonZero[b];
              }
              InMem &= ~Kill;
              InPin &= ~Kill;
            }
          }
        }
        Thread->OpDispatcher->FexcSetAVXHighZeroState(InMem, InPin);
      }

      const uint64_t InstsInBlock = Block.NumInstructions;
      if (InstsInBlock == 0) {
        // Special case for an empty instruction block.
        Thread->OpDispatcher->ExitFunction(Thread->OpDispatcher->_InlineEntrypointOffset(GPRSize, Block.Entry - GuestRIP));
      }

      uint64_t BlockInstructionsLength {};
      for (size_t i = 0; i < InstsInBlock; ++i) {
        uint64_t InstAddress = Block.Entry + BlockInstructionsLength;
        const FEXCore::X86Tables::X86InstInfo* TableInfo {nullptr};
        const FEXCore::X86Tables::DecodedInst* DecodedInfo {nullptr};

        TableInfo = Block.DecodedInstructions[i].TableInfo;
        DecodedInfo = &Block.DecodedInstructions[i];

        if (fexc_slice1 && FexcSlice1::Cut(Block.BlockStatus, i + 1 == InstsInBlock, InstAddress == GuestRIP, *DecodedInfo, InstAddress,
                                             i + 1 < InstsInBlock ? &Block.DecodedInstructions[i + 1] : nullptr, i + 2 == InstsInBlock)) {
          // natemu experiment (extended blocks): a cut inside a non-final decoded block: fexc compiles again with the unit
          // ending there (fexc_ext_stop), so this attempt's code is dropped.
          if (j + 1 < CodeBlocks.size() && fexc_ext_stop < 0) fexc_ext_stop = int(BlockInstructionsLength ? j : j - 1);
          if (InstAddress == GuestRIP || fexc_region) {
            if (fexc_region) {
              fexc_region_cut = true;
              Thread->FrontendDecoder->DelayedDisownBuffer();
            }
            Thread->OpDispatcher->DelayedDisownBuffer();
            return {std::nullopt, 0, 0, 0, 0};
          }
          Thread->OpDispatcher->ExitFunction(Thread->OpDispatcher->_InlineEntrypointOffset(GPRSize, InstAddress - GuestRIP));
          break;
        }

#ifdef ZYDIS_DISASSEMBLER
        if (FEXCore::Config::Get_X86DISASSEMBLE()) {
          const uint8_t* InstBytes = SyscallHandler->ResolveGuestCodePointer(InstAddress, DecodedInfo->InstSize, reinterpret_cast<const uint8_t*>(InstAddress));
          if (!InstBytes) std::abort();
          ZydisDisassembledInstruction ZydisInst;
          if (ZYAN_SUCCESS(ZydisDisassembleIntel(ZydisMachineMode, InstAddress, InstBytes, DecodedInfo->InstSize, &ZydisInst))) {
            LogMan::Msg::IFmt("    {:#x}: {}", InstAddress, ZydisInst.text);
          } else {
            LogMan::Msg::IFmt("    {:#x}: (decode failed, {} bytes)", InstAddress, DecodedInfo->InstSize);
          }
        }
#endif

        bool IsLocked = DecodedInfo->Flags & FEXCore::X86Tables::DecodeFlags::FLAG_LOCK;

        // Do a partial register cache flush before every instruction. This
        // prevents cross-instruction static register caching, while allowing
        // context load/stores to be optimized within a block. Theoretically,
        // this flush is not required for correctness, all mandatory flushes are
        // included in instruction-specific handlers. Instead, this is a blunt
        // heuristic to make the register cache less aggressive, as the current
        // RA generates bad code in common cases with tied registers otherwise.
        //
        // However, it makes our exception handling behaviour more predictable.
        // It is potentially correctness bearing in that sense, but that is a
        // side effect here and (if that behaviour is required) we should handle
        // that more explicitly later.
        // natemu slice1 (AVX2 deferred avx_high + AVXHIGHMAP): dirty YMM upper halves stay deferred in host V-registers
        // across instructions in a strict pure-register allowlist (`CanDeferWithoutMap`, zero memory/trap/exit effects)
        // and across faulting memory/gather instructions in `CanUseAvxHighMap` (recovered at fault/stub time via an
        // AVXHIGHMAP side-table record). Every other instruction flushes dirty `avx_high` to `[x28, #avx_high]` before
        // executing so architectural state is exact at every fault, trap, MMIO completion, and exit.
        bool FexcWantAvxHighMap = false;
        if (fexc_slice1) {
          const uint8_t M = DecodedInfo->FexcMap;
          const uint8_t Op = DecodedInfo->OPRaw;
          const uint8_t ModRMReg = (DecodedInfo->ModRM >> 3) & 7;
          const bool IsVex = (M == FEXC_MAP_VEX);
          const uint8_t VexMap = DecodedInfo->FexcVex & 3;
          const uint8_t VexPP = (DecodedInfo->FexcVex >> 2) & 3;
          const uint8_t VexOp = DecodedInfo->FexcVexOp;

          const bool IsDiv = (M == FEXC_MAP_PRIMARY && (Op == 0xF6 || Op == 0xF7) && (ModRMReg == 6 || ModRMReg == 7));
          const bool IsX87 = (M == FEXC_MAP_PRIMARY && ((Op >= 0xD8 && Op <= 0xDF) || Op == 0x9B));
          const bool IsStrCmp = ((M == FEXC_MAP_0F3A && Op >= 0x60 && Op <= 0x63) ||
                                 (IsVex && VexMap == 3 && VexOp >= 0x60 && VexOp <= 0x63));
          const bool IsGather = (IsVex && VexMap == 2 && VexPP == 1 && VexOp >= 0x90 && VexOp <= 0x93);
          const bool IsMaskMov = (IsVex && VexMap == 2 && VexPP == 1 &&
                                  ((VexOp >= 0x2C && VexOp <= 0x2F) || VexOp == 0x8C || VexOp == 0x8E));
          const bool IsVZero = (IsVex && VexMap == 1 && VexPP == 0 && VexOp == 0x77);
          const bool IsVexMxcsr = (IsVex && VexMap == 1 && VexOp == 0xAE);
          const bool IsHeavyVec = (IsVex && (
            (VexMap == 2 && (VexOp == 0x04 || VexOp == 0x0E || VexOp == 0x0F || VexOp == 0x16 || VexOp == 0x17 ||
                             VexOp == 0x36 || (VexOp >= 0xDB && VexOp <= 0xDF))) ||
            (VexMap == 3 && (VexOp == 0x00 || VexOp == 0x01 || VexOp == 0x06 || VexOp == 0x40 || VexOp == 0x41 ||
                             VexOp == 0x42 || VexOp == 0x44 || VexOp == 0x46)) ||
            (VexMap == 1 && (VexOp == 0xC6))));

          const bool IsSimdFp =
            (IsVex && (
              (VexMap == 1 && (VexOp == 0x2A || (VexOp >= 0x2C && VexOp <= 0x2F) ||
                               (VexOp >= 0x51 && VexOp <= 0x53) || (VexOp >= 0x58 && VexOp <= 0x5F) ||
                               VexOp == 0x7C || VexOp == 0x7D || VexOp == 0xC2 || VexOp == 0xD0 || VexOp == 0xE6)) ||
              (VexMap == 2 && (VexOp == 0x13 || (VexOp >= 0x96 && VexOp <= 0xBF))) ||
              (VexMap == 3 && ((VexOp >= 0x08 && VexOp <= 0x0B) || VexOp == 0x1D || VexOp == 0x40 || VexOp == 0x41)))) ||
            ((M >= FEXC_MAP_TWO && M <= FEXC_MAP_TWO_F3) && (
              Op == 0x2A || (Op >= 0x2C && Op <= 0x2F) || (Op >= 0x51 && Op <= 0x53) ||
              (Op >= 0x58 && Op <= 0x5F) || Op == 0x7C || Op == 0x7D || Op == 0xC2 || Op == 0xD0 || Op == 0xE6)) ||
            (M == FEXC_MAP_0F3A && ((Op >= 0x08 && Op <= 0x0B) || Op == 0x40 || Op == 0x41));

          const bool HasSideEffects = Thread->OpDispatcher->CanHaveSideEffects(TableInfo, DecodedInfo);
          bool FPTraps = false;
          // Only read FP gating args on actual SIMD FP ops so integer VEX/SSE blocks never pollute fexc_args_read.
          if (IsSimdFp && (Thread->OpDispatcher->FexcHasDirtyAVXHigh() || Thread->OpDispatcher->FexcCachedAVXHigh() > 0)) {
            FPTraps = (uint64_t(fexc_simd_unmasked) != 0) || (fexc_no_afp && bool(fexc_accurate));
          }

          const bool NoDispatch = !TableInfo || !TableInfo->OpcodeDispatcher.OpDispatch;
          const bool IsBlockEndOrRip = TableInfo && (TableInfo->Flags & (X86Tables::InstFlags::FLAGS_BLOCK_END | X86Tables::InstFlags::FLAGS_SETS_RIP));
          const bool HasRep = (DecodedInfo->Flags & (X86Tables::DecodeFlags::FLAG_REP_PREFIX | X86Tables::DecodeFlags::FLAG_REPNE_PREFIX)) != 0;

          // Strict pure-register allowlist (never accesses memory/stack/CR/x87/MMX, never traps or exits).
          const bool BaseSafe = !NoDispatch && !IsBlockEndOrRip && !IsLocked && !HasRep;
          const bool PureRegVex = BaseSafe && IsVex && !HasSideEffects && !IsStrCmp && !IsGather &&
                                  !IsMaskMov && !IsVexMxcsr && !FPTraps;
          const bool PureRegPrimary = BaseSafe && (M == FEXC_MAP_PRIMARY) && (
            Op == 0x8D || // LEA: computes address only, never accesses memory or faults
            (!HasSideEffects && (
              (Op <= 0x3D && (Op & 7) <= 5) ||
              (Op >= 0x40 && Op <= 0x4F) ||
              Op == 0x63 || Op == 0x69 || Op == 0x6B ||
              (Op >= 0x80 && Op <= 0x85) ||
              (Op >= 0x88 && Op <= 0x8B) ||
              (Op >= 0x90 && Op <= 0x99) ||
              Op == 0xA8 || Op == 0xA9 ||
              (Op >= 0xB0 && Op <= 0xBF) ||
              Op == 0xC0 || Op == 0xC1 ||
              ((Op == 0xC6 || Op == 0xC7) && ModRMReg == 0) ||
              (Op >= 0xD0 && Op <= 0xD3) ||
              Op == 0xF5 || Op == 0xF8 || Op == 0xF9 || Op == 0xFC || Op == 0xFD ||
              ((Op == 0xF6 || Op == 0xF7) && ModRMReg <= 5) ||
              ((Op == 0xFE || Op == 0xFF) && ModRMReg <= 1))));
          const bool PureRegSseOrTwoByte = BaseSafe && !HasSideEffects && !FPTraps && (
            (M == FEXC_MAP_TWO && (
              (Op >= 0x10 && Op <= 0x17) || (Op >= 0x28 && Op <= 0x2F) ||
              (Op >= 0x40 && Op <= 0x4F) || (Op >= 0x50 && Op <= 0x5F) ||
              (Op >= 0x90 && Op <= 0x9F) || Op == 0xA3 || Op == 0xA4 || Op == 0xA5 ||
              Op == 0xAB || Op == 0xAC || Op == 0xAD || Op == 0xAF ||
              Op == 0xB3 || Op == 0xB6 || Op == 0xB7 || (Op >= 0xBA && Op <= 0xBF) ||
              Op == 0xC2 || Op == 0xC6 || (Op >= 0xC8 && Op <= 0xCF))) ||
            ((M == FEXC_MAP_TWO_66 || M == FEXC_MAP_TWO_F2 || M == FEXC_MAP_TWO_F3) && (
              (Op >= 0x10 && Op <= 0x17) || (Op >= 0x28 && Op <= 0x2F) ||
              (Op >= 0x50 && Op <= 0x7F && Op != 0x77) || Op == 0xB8 || Op == 0xBC || Op == 0xBD ||
              (Op >= 0xC2 && Op <= 0xC6) || (Op >= 0xD0 && Op <= 0xFF))) ||
            (M == FEXC_MAP_0F38 && (Op <= 0x41 || (Op >= 0xDB && Op <= 0xDF) || Op == 0xF6)) ||
            (M == FEXC_MAP_0F3A && !IsStrCmp));
          const bool CanDeferWithoutMap = PureRegVex || PureRegPrimary || PureRegSseOrTwoByte;

          const bool IsSimplePrimaryMem = (M == FEXC_MAP_PRIMARY) && (
            (Op >= 0x88 && Op <= 0x8B) || ((Op == 0xC6 || Op == 0xC7) && ModRMReg == 0) ||
            (Op <= 0x3B && (Op & 7) <= 3) || (Op >= 0x80 && Op <= 0x85) ||
            Op == 0x63 || Op == 0x69 || Op == 0x6B || (Op >= 0x50 && Op <= 0x5F) || (Op == 0x8F && ModRMReg == 0));
          const bool IsSimpleTwoByteMem =
            (M == FEXC_MAP_TWO && (
              (Op >= 0x40 && Op <= 0x4F) ||
              Op == 0xB6 || Op == 0xB7 || Op == 0xBE || Op == 0xBF || Op == 0xAF ||
              (Op >= 0x10 && Op <= 0x17) || (Op >= 0x28 && Op <= 0x2F) || (Op >= 0x51 && Op <= 0x5F))) ||
            ((M == FEXC_MAP_TWO_66 || M == FEXC_MAP_TWO_F2 || M == FEXC_MAP_TWO_F3) && (
              (Op >= 0x10 && Op <= 0x17) || (Op >= 0x28 && Op <= 0x2F) ||
              (Op >= 0x51 && Op <= 0x7F && Op != 0x77) || (Op >= 0xD0 && Op <= 0xFF)));
          // Item 6: defer dirty avx_high across faulting memory ops & gathers via AVXHIGHMAP side-table recovery.
          const bool CanUseAvxHighMap = BaseSafe && HasSideEffects && !CanDeferWithoutMap &&
                                        !IsDiv && !IsX87 && !IsStrCmp && !FPTraps && !IsMaskMov && !IsVZero && !IsVexMxcsr &&
                                        (IsVex || IsSimplePrimaryMem || IsSimpleTwoByteMem);

          uint16_t Protect = 0;
          auto MarkXMM = [&](const FEXCore::X86Tables::DecodedOperand& O) {
            if (O.IsGPR()) {
              auto g = O.Data.GPR.GPR;
              if (g >= FEXCore::X86State::REG_XMM_0 && g <= FEXCore::X86State::REG_XMM_15) {
                Protect |= uint16_t(1u << (g - FEXCore::X86State::REG_XMM_0));
              }
            }
          };
          MarkXMM(DecodedInfo->Dest);
          MarkXMM(DecodedInfo->Src[0]);
          MarkXMM(DecodedInfo->Src[1]);
          MarkXMM(DecodedInfo->Src[2]);

          int Budget = 8;
          if (!CanDeferWithoutMap && !CanUseAvxHighMap) {
            Budget = 0;
          } else if (IsVZero) {
            // VZEROUPPER/VZEROALL overwrites all avx_high slots with zero; avoid dead flushes right before it.
            Budget = 16;
          } else if (IsGather) {
            Budget = CanUseAvxHighMap ? 3 : 0;
          } else if (IsHeavyVec) {
            Budget = 6;
          } else if (CanUseAvxHighMap) {
            Budget = 8;
          }
          if (fexc_region && fexc_region_pin_count > 0 && !IsVZero) {
            // x64::RAFPR has 14 dynamic FPRs (`v2..v15`); scale deferred avx_high budget to the actual free pool.
            const int Headroom = IsGather ? 9 : (IsHeavyVec ? 6 : 4);
            const int FreeFPR = std::max(0, 14 - int(fexc_region_pin_count) - Headroom);
            Budget = std::min(Budget, FreeFPR);
          }

          Thread->OpDispatcher->FexcDeferAVXHigh = (CanDeferWithoutMap || CanUseAvxHighMap);
          Thread->OpDispatcher->FexcAVXHighBudget = Budget;
          Thread->OpDispatcher->FexcAVXHighProtectMask = Protect;
          FexcWantAvxHighMap = CanUseAvxHighMap;
        }
        Thread->OpDispatcher->FlushRegisterCache(true);
        Thread->OpDispatcher->FexcDeferAVXHigh = false;
        Thread->OpDispatcher->FexcAVXHighBudget = 0;
        Thread->OpDispatcher->FexcAVXHighProtectMask = 0;
        FEXCore::IR::OpDispatchBuilder::FexcPendingAvxHighMap FexcAvxMap {};
        if (fexc_slice1 && FexcWantAvxHighMap) {
          FexcAvxMap = Thread->OpDispatcher->FexcCaptureDirtyAVXHigh();
        }

        if (ExtendedDebugInfo || Thread->OpDispatcher->CanHaveSideEffects(TableInfo, DecodedInfo)) {
          const uint64_t GuestBase = FexcGuestBase(GuestRIP);
          fexc_cf_inverted[InstAddress - GuestBase] = Thread->OpDispatcher->FexcCFInverted();
          Thread->OpDispatcher->_GuestOpcode(InstAddress - GuestBase);
        }

        if (Config.SMCChecks == FEXCore::Config::CONFIG_SMC_FULL || Block.ForceFullSMCDetection) {
          auto ExistingCodePtr = SyscallHandler->ResolveGuestCodePointer(Block.Entry + BlockInstructionsLength, DecodedInfo->InstSize, reinterpret_cast<const uint8_t*>(Block.Entry + BlockInstructionsLength));
          if (!ExistingCodePtr) std::abort();
          auto InstAddressReg = Thread->OpDispatcher->_EntrypointOffset(GPRSize, InstAddress - GuestRIP);

          auto Value = FEXCore::Utils::crc32(ExistingCodePtr, DecodedInfo->InstSize);
          auto CRC = WantsDiskCachePatching ?
                       Thread->OpDispatcher->_PatchableGuestCRC(IR::OpSize::i64Bit, Value, (int64_t)ExistingCodePtr, DecodedInfo->InstSize) :
                       Thread->OpDispatcher->Constant(Value);
          auto CodeChanged = Thread->OpDispatcher->_ValidateCode(CRC, InstAddressReg, DecodedInfo->InstSize);

          auto InvalidateCodeCond = Thread->OpDispatcher->CondJump(CodeChanged);

          auto CurrentBlock = Thread->OpDispatcher->GetCurrentBlock();
          auto CodeWasChangedBlock = Thread->OpDispatcher->CreateNewCodeBlockAtEnd();
          Thread->OpDispatcher->SetTrueJumpTarget(InvalidateCodeCond, CodeWasChangedBlock);

          Thread->OpDispatcher->SetCurrentCodeBlock(CodeWasChangedBlock);
          Thread->OpDispatcher->StartNewBlock();

          // Generate a relocatable entry for invalidation purposes.
          auto EntryReg = Thread->OpDispatcher->_EntrypointOffset(GPRSize, 0);
          Thread->OpDispatcher->_ThreadRemoveCodeEntry(EntryReg);

          // Exit the function at this instruction after invalidation.
          Thread->OpDispatcher->ExitFunction(Thread->OpDispatcher->_InlineEntrypointOffset(GPRSize, InstAddress - GuestRIP));

          auto NextOpBlock = Thread->OpDispatcher->CreateNewCodeBlockAfter(CurrentBlock);

          Thread->OpDispatcher->SetFalseJumpTarget(InvalidateCodeCond, NextOpBlock);
          Thread->OpDispatcher->SetCurrentCodeBlock(NextOpBlock);
          Thread->OpDispatcher->StartNewBlock();
        }

        if (TableInfo && TableInfo->OpcodeDispatcher.OpDispatch) {
          auto Fn = TableInfo->OpcodeDispatcher.OpDispatch;
          Thread->OpDispatcher->ResetHandledLock();
          Thread->OpDispatcher->ResetDecodeFailure();
          IR::ForceTSOMode ForceTSO = IR::ForceTSOMode::NoOverride;
          if (BlockInForceTSOValidRange) {
            if (InstForceTSOIt != ForceTSOInstructions.end() && *InstForceTSOIt == InstAddress) {
              ForceTSO = IR::ForceTSOMode::ForceEnabled;
            } else {
              ForceTSO = IR::ForceTSOMode::ForceDisabled;
            }
          } else if (DecodedInfo->Flags & X86Tables::DecodeFlags::FLAG_FORCE_TSO) {
            ForceTSO = IR::ForceTSOMode::ForceEnabled;
          }

          Thread->OpDispatcher->SetForceTSO(ForceTSO);
          // natemu slice1: a LOCK instruction neither reuses nor leaves a pooled constant. Its atomic takes the value in a
          // register, and a constant pooled block-wide holds its register from first to last use, so LOCK forms in a long
          // block would exhaust the allocator, and slice1 admits no spill.
          if (fexc_slice1 && IsLocked) {
            Thread->OpDispatcher->NrConstants = 0;
          }
          Thread->OpDispatcher->FexcSegBegin(fexc_slice1 && FexcSlice1::FexcSegLimited(*DecodedInfo));   // natemu (M2 checkpoint C)
          Thread->OpDispatcher->FexcResetBlockOutCapture();
          auto FexcAvxStartBlock = Thread->OpDispatcher->GetCurrentBlock();
          std::invoke(Fn, Thread->OpDispatcher, DecodedInfo);
          if (fexc_slice1 && FexcAvxMap.Active) {
            if (Thread->OpDispatcher->GetCurrentBlock() != FexcAvxStartBlock) std::abort();
            Thread->OpDispatcher->FexcEmitAvxHighMap(FexcAvxMap);
          }
          if (fexc_slice1) Thread->OpDispatcher->FexcEndMMX();   // natemu (I9): an MMX instruction's TOP and tags, last
          if (fexc_slice1 && IsLocked) {
            Thread->OpDispatcher->NrConstants = 0;
          }
          if (Thread->OpDispatcher->HadDecodeFailure()) {
            HadDispatchError = true;
          } else {
            if (Thread->OpDispatcher->HasHandledLock() != IsLocked) {
              HadDispatchError = true;
              LogMan::Msg::EFmt("Missing LOCK HANDLER at 0x{:x}{{'{}'}}", InstAddress, TableInfo->Name ?: "UND");
            }
            BlockInstructionsLength += DecodedInfo->InstSize;
            TotalInstructionsLength += DecodedInfo->InstSize;
            ++TotalInstructions;

            // Walk InstForceTSOIt forward past the handled instruction
            InstForceTSOIt =
              std::find_if(InstForceTSOIt, ForceTSOInstructions.end(), [&](auto Val) { return Val >= Block.Entry + BlockInstructionsLength; });
          }
        } else {
          // Invalid instruction
          if (!BlockInstructionsLength) {
            // SMC can modify block contents and patch invalid instructions to valid ones inline.
            // End blocks upon encountering them and only emit an invalid opcode exception if there are no prior instructions in the block (that could have modified it to be valid).

            if (TableInfo) {
              LogMan::Msg::EFmt("Invalid or Unknown instruction: {} 0x{:x}", TableInfo->Name ?: "UND", Block.Entry - GuestRIP);
            }

            if (Block.BlockStatus == Frontend::Decoder::DecodedBlockStatus::INVALID_INST ||
                Block.BlockStatus == Frontend::Decoder::DecodedBlockStatus::BAD_RELOCATION) {
              Thread->OpDispatcher->InvalidOp(DecodedInfo);
            } else if (Block.BlockStatus == Frontend::Decoder::DecodedBlockStatus::UNIMPLEMENTED_INST) {
              Thread->OpDispatcher->UnimplementedOp(DecodedInfo);
            } else {
              Thread->OpDispatcher->NoExecOp(DecodedInfo);
            }
          }

          HadInvalidInst = true;
        }

        const bool NeedsBlockEnd = (HadDispatchError && TotalInstructions > 0) ||
                                   (Thread->OpDispatcher->NeedsBlockEnder() && i + 1 == InstsInBlock) || HadInvalidInst;

        // If we had a dispatch error then leave early
        if ((HadDispatchError && TotalInstructions == 0) || (fexc_region && (HadDispatchError || HadInvalidInst))) {
          // Couldn't handle any instruction in op dispatcher (or region hit a dispatch/decode error)
          if (fexc_region) {
            fexc_region_cut = true;
            Thread->FrontendDecoder->DelayedDisownBuffer();
          }
          Thread->OpDispatcher->DelayedDisownBuffer();
          return {std::nullopt, 0, 0, 0, 0};
        }

        if (NeedsBlockEnd) {
          if (j + 1 < CodeBlocks.size() && fexc_ext_stop < 0) fexc_ext_stop = int(j);   // natemu experiment (extended blocks)
          // We had some instructions. Early exit
          Thread->OpDispatcher->ExitFunction(
            Thread->OpDispatcher->_InlineEntrypointOffset(GPRSize, Block.Entry + BlockInstructionsLength - GuestRIP));
          break;
        }


        if (Thread->OpDispatcher->FinishOp(DecodedInfo->PC + DecodedInfo->InstSize, i + 1 == InstsInBlock, InstAddress)) {
          if (i + 1 < InstsInBlock && j + 1 < CodeBlocks.size() && fexc_ext_stop < 0) fexc_ext_stop = int(j);   // natemu experiment
          break;
        }
      }
      if (FexcTrackZeroCfg) {
        FexcBlockOutZeroMem[j] = Thread->OpDispatcher->FexcFinalBlockOutZeroMem();
        FexcBlockOutZeroPin[j] = Thread->OpDispatcher->FexcFinalBlockOutZeroPin();
        FexcEmittedBlocks |= (1u << j);
      }
    }

#ifdef ZYDIS_DISASSEMBLER
    if (FEXCore::Config::Get_X86DISASSEMBLE()) {
      LogMan::Msg::IFmt("Guest x86 End");
    }
#endif

    Thread->OpDispatcher->Finalize();
  }

  Thread->FrontendDecoder->DelayedDisownBuffer();

  IR::IREmitter* IREmitter = Thread->OpDispatcher.get();

  auto ShouldDump = Thread->OpDispatcher->ShouldDumpIR();
  // Debug
  if (ShouldDump) {
    IRDumper(Thread, IREmitter, GuestRIP);
  }

  // natemu fexc (extended blocks): a unit its caller would compile again anyway (too many literal exits) stops here, before the
  // passes, register allocation and the backend; fexc_ext_abandoned tells the caller this empty result from a failed one.
  if (fexc_slice1 && fexc_ext_abandon) {
    auto View = IREmitter->ViewIR();
    if (fexc_ext_abandon(View)) {
      fexc_ext_abandoned = true;
      Thread->OpDispatcher->DelayedDisownBuffer();
      return {std::nullopt, 0, 0, 0, 0};
    }
  }

  // Run the passmanager over the IR from the dispatcher
  Thread->PassManager->Run(IREmitter);

  // Debug
  if (ShouldDump) {
    IRDumper(Thread, IREmitter, GuestRIP);
  }

  return {
    .IRView = IREmitter->ViewIR(),
    .TotalInstructions = TotalInstructions,
    .TotalInstructionsLength = TotalInstructionsLength,
    .StartAddr = Thread->FrontendDecoder->DecodedMinAddress,
    .Length = Thread->FrontendDecoder->DecodedMaxAddress - Thread->FrontendDecoder->DecodedMinAddress,
    .NeedsAddGuestCodeRanges = !HasCustomIR,
  };
}

ContextImpl::CompileCodeResult ContextImpl::CompileCode(FEXCore::Core::InternalThreadState* Thread, uint64_t GuestRIP, uint64_t MaxInst) {
  if (SourcecodeResolver && Config.GDBSymbols()) {
    auto MappedSection = SyscallHandler->LookupExecutableFileSection(Thread, GuestRIP);
    if (MappedSection) {
      MappedSection->FileInfo.SourcecodeMap =
        SourcecodeResolver->GenerateMap(MappedSection->FileInfo.Filename, CodeMap::GetBaseFilename(MappedSection->FileInfo, false));
    }
  }

  // Generate IR + Meta Info
  auto [IRView, TotalInstructions, TotalInstructionsLength, StartAddr, Length, NeedsAddGuestCodeRanges] =
    GenerateIR(Thread, GuestRIP, Config.GDBSymbols() || fexc_dense_pc_table, MaxInst);
  if (!IRView) {
    Thread->FrontendDecoder->ValidateDisownedOrFree();
    Thread->OpDispatcher->ValidateDisownedOrFree();
    // OpDispatcher IR already released in this case.
    return {{}, nullptr, 0, 0, false};
  }

  // Attempt to get the CPU backend to compile this code
  // Re-check if another thread raced us in compiling this block.
  // We could lock CodeBufferWriteMutex earlier to prevent this from happening,
  // but this would increase lock contention. Redundant frontend runs aren't
  // as expensive and are easily reverted.
  if (MaxInst != 1) {
    if (auto Block = Thread->LookupCache->FindBlock(Thread, GuestRIP)) {
      // Raced to compile, release the OpDispatcher IR.
      Thread->OpDispatcher->DelayedDisownBuffer();
      Thread->FrontendDecoder->ValidateDisownedOrFree();
      Thread->OpDispatcher->ValidateDisownedOrFree();
      return {.CompiledCode = {.BlockBegin = reinterpret_cast<uint8_t*>(Block), .EntryPoints = {{GuestRIP, reinterpret_cast<uint8_t*>(Block)}}},
              .DebugData = nullptr,
              .StartAddr = 0,
              .Length = 0,
              .NeedsAddGuestCodeRanges = false};
    }
  }

  auto DebugData = fextl::make_unique<FEXCore::Core::DebugData>();

  // If the trap flag is set we generate single instruction blocks that each check to generate a single step exception.
  bool TFSet = Thread->CurrentFrame->State.flags[X86State::RFLAG_TF_RAW_LOC];

  auto CompiledCode = Thread->CPUBackend->CompileCode(GuestRIP, Length, TotalInstructions == 1, &*IRView, DebugData.get(), TFSet);
  if (fexc_compile_hook) {
    fexc_compile_hook(Thread, FexcCompileInfo {GuestRIP, StartAddr, Length, TotalInstructions, TotalInstructionsLength},
                      CompiledCode.BlockBegin, CompiledCode.Size, *DebugData);
  }

  // Release the IR
  Thread->OpDispatcher->DelayedDisownBuffer();

  Thread->FrontendDecoder->ValidateDisownedOrFree();
  Thread->OpDispatcher->ValidateDisownedOrFree();
  return {
    .CompiledCode = std::move(CompiledCode),
    .DebugData = std::move(DebugData),
    .StartAddr = StartAddr,
    .Length = Length,
    .NeedsAddGuestCodeRanges = NeedsAddGuestCodeRanges,
  };
}

uintptr_t ContextImpl::CompileBlock(FEXCore::Core::CpuStateFrame* Frame, uint64_t GuestRIP, uint64_t MaxInst) {
  if constexpr (BLOCK_DEBUGGING) {
    // Block debugging logic is hand-written and needs to be handled with care.
    // Force MaxInst to only be one in this case.
    MaxInst = 1;

    // If the entrypoint is part of the single step targets then single step it.
    if (BlockDebuggerTracker.IsSingleStepTarget(GuestRIP)) {
      return CompileSingleStep(Frame, GuestRIP);
    }
  }

  auto Thread = Frame->Thread;
  FEXCORE_PROFILE_SCOPED("CompileBlock");
  FEXCORE_PROFILE_ACCUMULATION(Thread, AccumulatedJITTime);

  static_cast<ContextImpl*>(Thread->CTX)->SyscallHandler->PreCompile();

  // Invalidate might take a unique lock on this, to guarantee that during invalidation no code gets compiled
  auto lk = GuardSignalDeferringSection<std::shared_lock>(CodeInvalidationMutex, Thread);

  // Is the code in the cache?
  // The backends only check L1 and L2, not L3
  if (auto HostCode = Thread->LookupCache->FindBlock(Thread, GuestRIP)) {
    return HostCode;
  }

  Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, GuestRIP, MaxInst);

  std::optional<ExecutableFileSectionInfo> Region = SyscallHandler->LookupExecutableFileSection(Thread, GuestRIP);
  std::optional<DiskCache::CodeHitData> Hit;
  std::optional<uint64_t> DiskCacheGuestCodeKey;
  {
    FEXCORE_PROFILE_ACCUMULATION(Thread, AccumulatedDiskCacheLookupTime);
    Hit = DiskCache.Lookup(Thread, Region, GuestRIP, DiskCacheGuestCodeKey);
    if (Hit && !DiskCache.IsValidating()) {
      auto LoadedCode = Thread->CPUBackend->LoadCachedCode(Hit->HostCode);
      if (LoadedCode.BlockBegin) {
        for (auto& CodePage : Hit->GuestPages) {
          if (Thread->LookupCache->AddBlockExecutableRange(Thread, Hit->EntryPointRIPs, CodePage, FEXCore::Utils::FEX_PAGE_SIZE)) {
            SyscallHandler->MarkGuestExecutableRange(Thread, CodePage, FEXCore::Utils::FEX_PAGE_SIZE);
          }
        }

        LOGMAN_THROW_A_FMT(Hit->EntryPointRIPs.size() == Hit->EntryPointHostOffsets.size(), "Mismatched Disk Cache entrypoint pairs!");

        uintptr_t CachedHostCode = 0;
        for (size_t i = 0; i < Hit->EntryPointRIPs.size(); i++) {
          void* HostAddr = LoadedCode.BlockBegin + Hit->EntryPointHostOffsets[i];
          Thread->LookupCache->AddBlockMapping(Thread, Hit->EntryPointRIPs[i], Hit->GuestPages, HostAddr);
          if (Hit->EntryPointRIPs[i] == GuestRIP) {
            CachedHostCode = reinterpret_cast<uintptr_t>(HostAddr);
          }
        }

        LOGMAN_THROW_A_FMT(CachedHostCode != 0, "Couldn't find GuestRIP in Disk Cache entrypoints!");

        FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedDiskCacheHitCount, 1);
        Thread->FrontendDecoder->DelayedDisownBuffer();

        Thread->FrontendDecoder->ValidateDisownedOrFree();
        Thread->OpDispatcher->ValidateDisownedOrFree();
        return CachedHostCode;
      }
    }
    FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedDiskCacheMissCount, 1);
  }

  // Accumulate a JIT count now, as even if another thread raced us, it should count as a compile.
  FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedJITCount, 1);

  auto [CompiledCode, DebugData, StartAddr, Length, NeedsAddGuestCodeRanges] = CompileCode(Thread, GuestRIP, MaxInst);
  auto CodePtr = CompiledCode.EntryPoints[GuestRIP];
  if (CodePtr == nullptr) {
    return 0;
  } else if (!DebugData) {
    // DebugData wasn't populated, indicating another thread raced us for compiling this block
    return reinterpret_cast<uintptr_t>(CodePtr);
  }

  if (DiskCacheGuestCodeKey && Hit && DiskCache.IsValidating()) {
    DiskCache.Validate(*DiskCacheGuestCodeKey, *Hit, CompiledCode, Region);
  }

  // if this ever fires, we need to serialize the offset into disk cache
  LOGMAN_THROW_A_FMT(StartAddr == GuestRIP, "StartAddr offset from GuestRIP");

  // The core managed to compile the code.
  if (Config.BlockJITNaming()) {
    auto FragmentBasePtr = CompiledCode.BlockBegin;

    auto GuestRIPLookup = SyscallHandler->LookupExecutableFileSection(Thread, GuestRIP);

    if (DebugData->Subblocks.size()) {
      for (auto& Subblock : DebugData->Subblocks) {
        auto BlockBasePtr = FragmentBasePtr + Subblock.HostCodeOffset;
        if (GuestRIPLookup) {
          Symbols.Register(Thread->SymbolBuffer.get(), BlockBasePtr, CompiledCode.Size, GuestRIPLookup->FileInfo.Filename,
                           GuestRIP - GuestRIPLookup->FileStartVA);
        } else {
          Symbols.Register(Thread->SymbolBuffer.get(), BlockBasePtr, GuestRIP, Subblock.HostCodeSize);
        }
      }
    } else {
      if (GuestRIPLookup) {
        Symbols.Register(Thread->SymbolBuffer.get(), FragmentBasePtr, CompiledCode.Size, GuestRIPLookup->FileInfo.Filename,
                         GuestRIP - GuestRIPLookup->FileStartVA);
      } else {
        Symbols.Register(Thread->SymbolBuffer.get(), FragmentBasePtr, GuestRIP, CompiledCode.Size);
      }
    }
  }

  if (Config.LibraryJITNaming() || Config.GDBSymbols()) {
    auto MappedSection = SyscallHandler->LookupExecutableFileSection(Thread, GuestRIP);
    if (MappedSection) {
      if (Config.LibraryJITNaming()) {
        Symbols.RegisterNamedRegion(Thread->SymbolBuffer.get(), CodePtr, DebugData->HostCodeSize, MappedSection->FileInfo.Filename);
      }

      if (Config.GDBSymbols()) {
        GDBJITRegister(MappedSection->FileInfo, MappedSection->FileStartVA, GuestRIP, (uintptr_t)CodePtr, *DebugData);
      }
    }
  }

  fextl::vector<uint64_t> CodePages;

  if (NeedsAddGuestCodeRanges) {
    // Track in the guest to host map all entrypoints for all pages the compiled block touches, if any page didn't previously
    // contain code, inform the frontend so it can setup SMC detection.
    auto BlockInfo = Thread->FrontendDecoder->GetDecodedBlockInfo();
    CodePages.reserve(BlockInfo->CodePages.size());
    CodePages.insert(CodePages.end(), BlockInfo->CodePages.begin(), BlockInfo->CodePages.end());
    for (auto CodePage : BlockInfo->CodePages) {
      if (Thread->LookupCache->AddBlockExecutableRange(Thread, BlockInfo->EntryPoints, CodePage, FEXCore::Utils::FEX_PAGE_SIZE)) {
        SyscallHandler->MarkGuestExecutableRange(Thread, CodePage, FEXCore::Utils::FEX_PAGE_SIZE);
      }
    }
  }

  // Disk Cache
  if (!CodeCache.IsGeneratingCache) {
    if (DiskCacheGuestCodeKey) {
      std::span<const FEXCore::CPU::Relocation> Relocations;
      if (DebugData && DebugData->Relocations) {
        Relocations = *DebugData->Relocations;
      }
      std::span<const uint8_t> GuestCode = {reinterpret_cast<const uint8_t*>(StartAddr), Length};
      const Frontend::Decoder::DecodedBlockInformation* BlockInfo =
        NeedsAddGuestCodeRanges ? Thread->FrontendDecoder->GetDecodedBlockInfo() : nullptr;
      DiskCache.Store(Thread, Region, GuestRIP, *DiskCacheGuestCodeKey, GuestCode, CompiledCode, Relocations, BlockInfo);
    }

    if (CodeMapWriter && Region && Region->FileStartVA != 0) {
      CodeMapWriter->AppendBlock(*Region, GuestRIP);
    }
  }

  // Insert to lookup cache
  for (auto [GuestAddr, HostAddr] : CompiledCode.EntryPoints) {
    Thread->LookupCache->AddBlockMapping(Thread, GuestAddr, CodePages, HostAddr);
  }

  // Clear any relocations that might have been generated
  if (!CodeCache.IsGeneratingCache) {
    Thread->CPUBackend->ClearRelocations();
  }

  Thread->FrontendDecoder->ValidateDisownedOrFree();
  Thread->OpDispatcher->ValidateDisownedOrFree();

  return (uintptr_t)CodePtr;
}

uintptr_t ContextImpl::CompileSingleStep(FEXCore::Core::CpuStateFrame* Frame, uint64_t GuestRIP) {
  FEXCORE_PROFILE_SCOPED("CompileSingleStep");
  auto Thread = Frame->Thread;

  static_cast<ContextImpl*>(Thread->CTX)->SyscallHandler->PreCompile();

  // Invalidate might take a unique lock on this, to guarantee that during invalidation no code gets compiled
  auto lk = GuardSignalDeferringSection<std::shared_lock>(CodeInvalidationMutex, Thread);

  Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, GuestRIP, 1);
  auto [CompiledCode, DebugData, StartAddr, Length, _] = CompileCode(Thread, GuestRIP, 1);
  auto CodePtr = CompiledCode.EntryPoints[GuestRIP];
  if (CodePtr == nullptr) {
    return 0;
  }

  // Clear any relocations that might have been generated
  Thread->CPUBackend->ClearRelocations();

  return (uintptr_t)CodePtr;
}

void ContextImpl::InvalidateCodeBuffersCodeRange(uint64_t Start, uint64_t Length) {
  FEXCORE_PROFILE_SCOPED("InvalidateCodeBuffersCodeRange");

  LOGMAN_THROW_A_FMT(CodeInvalidationMutex.try_lock() == false, "CodeInvalidationMutex needs to be unique_locked here");
  std::scoped_lock lk {CodeBufferListLock};
  auto it = CodeBufferList.begin();
  while (it != CodeBufferList.end()) {
    if (auto Strong = it->lock()) {
      Strong->LookupCache->InvalidateRange(Start, Length);
      it++;
    } else {
      it = CodeBufferList.erase(it);
    }
  }
}

void ContextImpl::InvalidateThreadCachedCodeRange(FEXCore::Core::InternalThreadState* Thread, uint64_t Start, uint64_t Length) {
  LOGMAN_THROW_A_FMT(CodeInvalidationMutex.try_lock() == false, "CodeInvalidationMutex needs to be unique_locked here");

  // Ensures now-modified mappings aren't cached as being in their previous non-executable state.
  // Accessing FrontendDecoder is safe as the thread's code invalidation mutex must be locked here.
  Thread->FrontendDecoder->ResetExecutableRangeCache();

  if (Thread->LookupCache->InvalidateCacheRange(Start, Length)) {
    FEXCORE_PROFILE_SCOPED("InvalidateCallRet");

    // This may cause access violations in the thread on Windows as zeroing is not atomic, this is handled by the frontend
    Allocator::VirtualDontNeed(Thread->CallRetStackBase, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
  }
}

void ContextImpl::ThreadRemoveCodeEntryFromJit(FEXCore::Core::CpuStateFrame* Frame, uint64_t GuestRIP) {
  static_cast<ContextImpl*>(Frame->Thread->CTX)->SyscallHandler->InvalidateGuestCodeRange(Frame->Thread, GuestRIP, 1);
}

std::optional<CustomIRResult>
ContextImpl::AddCustomIREntrypoint(uintptr_t Entrypoint, CustomIREntrypointHandler Handler, void* Creator, void* Data) {
  LOGMAN_THROW_A_FMT(Config.Is64BitMode || !(Entrypoint >> 32), "64-bit Entrypoint in 32-bit mode {:x}", Entrypoint);

  std::unique_lock lk(CustomIRMutex);

  auto InsertedIterator = CustomIRHandlers.emplace(Entrypoint, CustomIRHandlerEntry {Handler, Creator, Data});
  HasCustomIRHandlers = true;

  if (!InsertedIterator.second) {
    const auto& [fn, Creator, Data] = InsertedIterator.first->second;
    return CustomIRResult(Creator, Data);
  }

  return std::nullopt;
}

void ContextImpl::AddThunkTrampolineIRHandler(uintptr_t Entrypoint, uintptr_t GuestThunkEntrypoint) {
  LOGMAN_THROW_A_FMT(Entrypoint, "Tried to link null pointer address to guest function");
  LOGMAN_THROW_A_FMT(GuestThunkEntrypoint, "Tried to link address to null pointer guest function");
  if (!Config.Is64BitMode) {
    LOGMAN_THROW_A_FMT((Entrypoint >> 32) == 0, "Tried to link 64-bit address in 32-bit mode");
    LOGMAN_THROW_A_FMT((GuestThunkEntrypoint >> 32) == 0, "Tried to link 64-bit address in 32-bit mode");
  }

  LogMan::Msg::DFmt("Thunks: Adding guest trampoline from address {:#x} to guest function {:#x}", Entrypoint, GuestThunkEntrypoint);

  auto Result = AddCustomIREntrypoint(
    Entrypoint,
    [this, GuestThunkEntrypoint](uintptr_t Entrypoint, FEXCore::IR::IREmitter* emit) {
      auto IRHeader = emit->_IRHeader(emit->Invalid(), Entrypoint, 0, 0, 0, 0);
      auto Block = emit->CreateCodeNode(true, 0);
      IRHeader.first->Blocks = emit->WrapNode(Block);
      emit->SetCurrentCodeBlock(Block);

      const auto GPRSize = this->Config.Is64BitMode ? IR::OpSize::i64Bit : IR::OpSize::i32Bit;

      // Thunk entry-points don't get cached, don't need to be padded.
      if (GPRSize == IR::OpSize::i64Bit) {
        IR::Ref R = emit->_StoreRegister(emit->Constant(Entrypoint), GPRSize);
        R->Reg = IR::PhysicalRegister(IR::RegClass::GPRFixed, X86State::REG_R11).Raw;
      } else {
        emit->_StoreContextFPR(GPRSize, emit->_VCastFromGPR(IR::OpSize::i64Bit, IR::OpSize::i64Bit, emit->Constant(Entrypoint)),
                               offsetof(Core::CPUState, mm[0][0]));
      }
      emit->_ExitFunction(IR::OpSize::i64Bit, emit->Constant(GuestThunkEntrypoint), IR::BranchHint::None, emit->Invalid(), emit->Invalid());
    },
    ThunkHandler, (void*)GuestThunkEntrypoint);

  if (Result.has_value()) {
    if (Result->Creator != ThunkHandler) {
      ERROR_AND_DIE_FMT("Input address for AddThunkTrampoline is already linked by another module");
    }
    if (Result->Data != (void*)GuestThunkEntrypoint) {
      // NOTE: This may happen in Vulkan thunks if the Vulkan driver resolves two different symbols
      //       to the same function (e.g. vkGetPhysicalDeviceFeatures2/vkGetPhysicalDeviceFeatures2KHR)
      LogMan::Msg::EFmt("Input address for AddThunkTrampoline is already linked elsewhere");
    }
  }
}

void ContextImpl::AddForceTSOInformation(const IntervalList<uint64_t>& ValidRanges, fextl::set<uint64_t>&& Instructions) {
  LogMan::Throw::AFmt(CodeInvalidationMutex.try_lock() == false, "CodeInvalidationMutex needs to be unique_locked here");
  ForceTSOValidRanges.Insert(ValidRanges);
  ForceTSOInstructions.merge(std::move(Instructions));
}

void ContextImpl::RemoveForceTSOInformation(uint64_t Address, uint64_t Size) {
  LogMan::Throw::AFmt(CodeInvalidationMutex.try_lock() == false, "CodeInvalidationMutex needs to be unique_locked here");

  ForceTSOValidRanges.Remove({Address, Address + Size});
  ForceTSOInstructions.erase(ForceTSOInstructions.lower_bound(Address), ForceTSOInstructions.upper_bound(Address + Size));
}

void ContextImpl::MarkMonoBackpatcherBlock(uint64_t BlockEntry) {
  MonoBackpatcherBlock.store(BlockEntry, std::memory_order_relaxed);
}

void ContextImpl::RemoveCustomIREntrypoint(FEXCore::Core::InternalThreadState* Thread, uintptr_t Entrypoint) {
  LOGMAN_THROW_A_FMT(Config.Is64BitMode || !(Entrypoint >> 32), "64-bit Entrypoint in 32-bit mode {:x}", Entrypoint);

  std::scoped_lock lk(CustomIRMutex);

  CustomIRHandlers.erase(Entrypoint);
  HasCustomIRHandlers = !CustomIRHandlers.empty();
  SyscallHandler->InvalidateGuestCodeRange(Thread, Entrypoint, 1);
}

void ContextImpl::MonoBackpatcherWrite(FEXCore::Core::CpuStateFrame* Frame, uint8_t Size, uint64_t Address, uint64_t Value) {
  auto Thread = Frame->Thread;
  auto CTX = static_cast<ContextImpl*>(Thread->CTX);
  {
    auto lk = GuardSignalDeferringSection(CTX->CodeInvalidationMutex, Thread);

    if (Size == 8) {
      *reinterpret_cast<uint64_t*>(Address) = Value;
    } else if (Size == 4) {
      *reinterpret_cast<uint32_t*>(Address) = Value;
    } else {
      ERROR_AND_DIE_FMT("Unexpected write size for backpatcher: {}", Size);
    }
  }

  CTX->SyscallHandler->InvalidateGuestCodeRange(Thread, Address, Size);
}

void ContextImpl::ConfigureAOTGen(FEXCore::Core::InternalThreadState* Thread, fextl::set<uint64_t>* ExternalBranches, uint64_t SectionMaxAddress) {
  Thread->FrontendDecoder->SetExternalBranches(ExternalBranches);
}
} // namespace FEXCore::Context
