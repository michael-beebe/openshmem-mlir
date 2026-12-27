//===- CABI.cpp - OpenSHMEM host C signatures -----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/OpenSHMEM/IR/CABI.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/OpenSHMEM/IR/OpenSHMEM.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/Support/Error.h"
#include "llvm/TargetParser/Triple.h"
#include <string_view>

using namespace mlir;
using namespace mlir::openshmem;

namespace {
using Arg = CArgument;
constexpr Arg rma[] = {Arg::Destination, Arg::Source, Arg::Count, Arg::PE};
constexpr Arg reduce[] = {Arg::Team, Arg::Destination, Arg::Source, Arg::Count};
constexpr CSignature signatures[] = {
    {"shmem_init", InitOp::getOperationName(), "", {}, CResult::Void},
    {"shmem_my_pe", MyPeOp::getOperationName(), "", {}, CResult::Int},
    {"shmem_n_pes", NPesOp::getOperationName(), "", {}, CResult::Int},
    {"shmem_barrier_all", BarrierAllOp::getOperationName(), "", {},
     CResult::Void},
    {"shmem_finalize", FinalizeOp::getOperationName(), "", {}, CResult::Void},
    {"shmem_int_put", CPutOp::getOperationName(), "int", rma, CResult::Void},
    {"shmem_int_get", CGetOp::getOperationName(), "int", rma, CResult::Void},
    {"shmem_int_max_reduce", CMaxReduceOp::getOperationName(), "int", reduce,
     CResult::Int},
    {"shmem_uint_max_reduce", CMaxReduceOp::getOperationName(), "uint", reduce,
     CResult::Int},
};

static_assert([] {
  for (const auto &a : signatures)
    for (const auto &b : signatures)
      if (&a != &b &&
          (std::string_view(a.symbol) == std::string_view(b.symbol) ||
           (std::string_view(a.operation) == std::string_view(b.operation) &&
            std::string_view(a.kind) == std::string_view(b.kind))))
        return false;
  return true;
}(), "host C signatures must map uniquely in both directions");
} // namespace

const CSignature *openshmem::lookupCSignature(StringRef symbol) {
  for (const auto &sig : signatures)
    if (sig.symbol == symbol)
      return &sig;
  return nullptr;
}

const CSignature *openshmem::lookupCSignature(StringRef operation,
                                              StringRef kind) {
  for (const auto &sig : signatures)
    if (sig.operation == operation && sig.kind == kind)
      return &sig;
  return nullptr;
}

LogicalResult OpenSHMEMDialect::verifyOperationAttribute(Operation *op,
                                                        NamedAttribute attr) {
  if (attr.getName() != cABIAttrName)
    return success();
  auto module = dyn_cast<ModuleOp>(op);
  auto abi = dyn_cast<DictionaryAttr>(attr.getValue());
  if (!module || !abi)
    return op->emitOpError("openshmem.c_abi must be a module dictionary");
  for (NamedAttribute field : abi)
    if (field.getName() != sizeTBitsKey && field.getName() != teamTypeKey)
      return op->emitOpError("unknown openshmem.c_abi field ") << field.getName();

  auto width = abi.getAs<IntegerAttr>(sizeTBitsKey);
  if (!width || !width.getType().isSignlessInteger() ||
      (width.getValue() != 32 && width.getValue() != 64))
    return op->emitOpError("openshmem.c_abi requires size_t_bits of 32 or 64");
  if (Attribute team = abi.get(teamTypeKey)) {
    auto ptr = LLVM::LLVMPointerType::get(getContext());
    auto type = dyn_cast<TypeAttr>(team);
    if (!type || (type.getValue() != ptr &&
                  !type.getValue().isSignlessInteger(32) &&
                  !type.getValue().isSignlessInteger(64)))
      return op->emitOpError("unsupported openshmem.c_abi.team_type");
  }

  return verifyCIntTarget(module, op, width.getValue().getZExtValue());
}

LogicalResult openshmem::verifyCIntTarget(ModuleOp module, Operation *op,
                                         unsigned bits) {
  auto cir = module->getAttr("cir.triple");
  auto target = module->getAttr("llvm.target_triple");
  if (cir && target && cir != target)
    return op->emitOpError("cir.triple conflicts with llvm.target_triple");
  auto name = dyn_cast_or_null<StringAttr>(target ? target : cir);
  auto layout = module->getAttrOfType<StringAttr>("llvm.data_layout");
  if (bits && (!name || (!module.getDataLayoutSpec() && !layout)))
    return op->emitOpError(
        "openshmem.c_abi requires a host triple and data layout");
  if (cir || target) {
    if (!name)
      return op->emitOpError("expected a string host target triple");
    // RV64, for example, requires signext on C int parameters and results.
    llvm::Triple triple(name.getValue());
    if (!triple.isOSLinux() || triple.getEnvironment() != llvm::Triple::GNU ||
        (!triple.isX86() && triple.getArch() != llvm::Triple::aarch64))
      return op->emitOpError("unsupported OpenSHMEM host target ") << name;
    if (bits && triple.getArchPointerBitWidth() != bits)
      return op->emitOpError("size_t_bits conflicts with target triple");
    bits = triple.getArchPointerBitWidth();
  }

  // The ABI alignment determines the stride of i32 array elements in LLVM.
  if (module.getDataLayoutSpec()) {
    auto *ctx = module.getContext();
    auto ptr = LLVM::LLVMPointerType::get(ctx);
    DataLayout dl(module);
    if (bits && dl.getTypeSizeInBits(ptr) != bits)
      return op->emitOpError("size_t_bits conflicts with module data layout");
    auto endian = dl.getEndianness();
    if ((endian && endian != StringAttr::get(ctx, "little")) ||
        dl.getTypeABIAlignment(IntegerType::get(ctx, 32)) != 4 ||
        (bits && (dl.getTypeABIAlignment(ptr) != bits / 8 ||
                  dl.getTypeIndexBitwidth(ptr) != bits)))
      return op->emitOpError("unsupported OpenSHMEM host data layout");
  }
  if (layout) {
    auto dl = llvm::DataLayout::parse(layout.getValue());
    if (!dl)
      return op->emitOpError() << llvm::toString(dl.takeError());
    if (bits && dl->getPointerSizeInBits() != bits)
      return op->emitOpError("size_t_bits conflicts with llvm.data_layout");
    if (!dl->isLittleEndian() || dl->getABIIntegerTypeAlignment(32).value() != 4 ||
        (bits && (dl->getIndexSizeInBits(0) != bits ||
                  dl->getPointerABIAlignment(0).value() != bits / 8)))
      return op->emitOpError("unsupported OpenSHMEM host data layout");
  }
  return success();
}
