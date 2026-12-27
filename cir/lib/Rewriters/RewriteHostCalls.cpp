//===- RewriteHostCalls.cpp - Checked OpenSHMEM host calls ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Utils.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/OpenSHMEM/IR/CABI.h"
#include "mlir/Dialect/OpenSHMEM/IR/OpenSHMEM.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/TargetParser/Triple.h"

using namespace mlir;
using namespace mlir::openshmem;

namespace mlir::openshmem::cir {

// CIR 21 only represents pointers in address space zero.
Type lowerHostScalar(Type type) {
  if (isa<::cir::PointerType>(type))
    return LLVM::LLVMPointerType::get(type.getContext());
  auto integer = dyn_cast<::cir::IntType>(type);
  if (!integer || (integer.getWidth() != 32 && integer.getWidth() != 64))
    return {};
  return IntegerType::get(type.getContext(), integer.getWidth());
}

static LogicalResult checkCall(::cir::CallOp call, ::cir::FuncOp decl,
                               const CSignature &sig, unsigned bits,
                               Type &team) {
  auto *ctx = call.getContext();
  auto cInt = ::cir::IntType::get(ctx, 32, true);
  auto element = ::cir::IntType::get(ctx, 32, sig.kind == "int");
  SmallVector<Type> inputs;
  auto actual = decl.getFunctionType();
  for (CArgument arg : sig.arguments) {
    switch (arg) {
    case CArgument::Team: {
      Type type = actual.getNumInputs() > inputs.size()
                      ? actual.getInput(inputs.size())
                      : Type();
      if (!type || !lowerHostScalar(type) || (team && team != type)) {
        auto diag =
            call.emitOpError()
            << "@" << sig.symbol
            << ": expected a consistent pointer or 32/64-bit integer team, got "
            << actual;
        diag.attachNote(decl.getLoc()) << "declared here";
        return failure();
      }
      team = type;
      inputs.push_back(type);
      break;
    }
    case CArgument::Destination:
    case CArgument::Source:
      inputs.push_back(::cir::PointerType::get(element));
      break;
    case CArgument::Count:
      inputs.push_back(::cir::IntType::get(ctx, bits, false));
      break;
    case CArgument::PE:
      inputs.push_back(cInt);
      break;
    }
  }
  Type result =
      sig.result == CResult::Int ? Type(cInt) : ::cir::VoidType::get(ctx);
  auto expected = ::cir::FuncType::get(inputs, result);
  if (actual != expected || !llvm::equal(inputs, call->getOperandTypes()) ||
      !llvm::equal(expected.getReturnTypes(), call->getResultTypes()) ||
      decl.getLinkage() != ::cir::GlobalLinkageKind::ExternalLinkage ||
      decl.getGlobalVisibility() != ::cir::VisibilityKind::Default ||
      decl.getComdat() || decl.getArgAttrsAttr() || decl.getResAttrsAttr() ||
      !decl->getDiscardableAttrs().empty() ||
      !call->getDiscardableAttrs().empty() || call.getNothrow() ||
      call.getSideEffect() != ::cir::SideEffect::All) {
    auto diag = call.emitOpError()
                << "@" << sig.symbol << ": expected external C declaration "
                << expected << " without additional ABI attributes; got "
                << actual << ", call " << call->getOperandTypes() << " -> "
                << call->getResultTypes();
    diag.attachNote(decl.getLoc()) << "declared here";
    return failure();
  }
  return success();
}

LogicalResult checkHostCalls(ModuleOp module) {
  auto triple = module->getAttrOfType<StringAttr>("cir.triple");
  unsigned bits =
      triple ? llvm::Triple(triple.getValue()).getArchPointerBitWidth() : 0;
  Type team;
  bool typed = false;
  SymbolTableCollection symbols;
  auto result = module.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (op != module.getOperation() && isa<ModuleOp>(op))
      return WalkResult::skip();
    auto call = dyn_cast<::cir::CallOp>(op);
    if (!call || !call.getCallee())
      return WalkResult::advance();
    const CSignature *sig = lookupCSignature(*call.getCallee());
    if (!sig)
      return WalkResult::advance();
    auto decl = symbols.lookupNearestSymbolFrom<::cir::FuncOp>(
        call, call.getCalleeAttr());
    if (!decl) {
      call.emitOpError() << "expected a declaration for @" << sig->symbol;
      return WalkResult::interrupt();
    }
    if (!decl.isDeclaration())
      return WalkResult::advance();
    if (failed(verifyHostPlacement(call)))
      return WalkResult::interrupt();
    if (!sig->kind.empty()) {
      if (bits != 32 && bits != 64) {
        call.emitOpError() << "expected host target for @" << sig->symbol;
        return WalkResult::interrupt();
      }
      typed = true;
    } else if (sig->result == CResult::Int &&
               failed(verifyCIntTarget(module, call))) {
      return WalkResult::interrupt();
    }
    if (failed(checkCall(call, decl, *sig, bits, team)))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (result.wasInterrupted())
    return failure();
  if (!typed)
    return success();

  Builder builder(module.getContext());
  NamedAttrList fields;
  if (auto old = module->getAttrOfType<DictionaryAttr>(cABIAttrName)) {
    auto width = old.getAs<IntegerAttr>(sizeTBitsKey);
    if (!width || width.getValue() != bits)
      return module.emitOpError("conflicting openshmem.c_abi.size_t_bits");
    fields.assign(old.getValue());
  } else {
    fields.set(sizeTBitsKey, builder.getI32IntegerAttr(bits));
  }
  if (team) {
    auto type = TypeAttr::get(lowerHostScalar(team));
    if (Attribute old = fields.set(teamTypeKey, type); old && old != type)
      return module.emitOpError("conflicting openshmem.c_abi.team_type");
  }
  auto abi = fields.getDictionary(module.getContext());
  auto *dialect = module.getContext()->getLoadedDialect<OpenSHMEMDialect>();
  if (failed(dialect->verifyOperationAttribute(
          module, builder.getNamedAttr(cABIAttrName, abi))))
    return failure();
  module->setAttr(cABIAttrName, abi);
  return success();
}

namespace {
struct RewriteHostCall : OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp call,
                                PatternRewriter &rewriter) const override {
    if (!call.getCallee())
      return failure();
    const CSignature *sig = lookupCSignature(*call.getCallee());
    if (!sig)
      return failure();
    Location loc = call.getLoc();
    OperationState state(loc, sig->operation);
    for (Value arg : call->getOperands()) {
      auto cast = rewriter.create<UnrealizedConversionCastOp>(
          loc, lowerHostScalar(arg.getType()), arg);
      state.addOperands(cast.getResult(0));
    }
    if (!sig->kind.empty())
      state.addAttribute("kind", rewriter.getStringAttr(sig->kind));
    if (sig->result == CResult::Int)
      state.addTypes(rewriter.getI32Type());
    Operation *op = rewriter.create(state);
    if (sig->result == CResult::Void)
      rewriter.eraseOp(call);
    else
      rewriter.replaceOpWithNewOp<UnrealizedConversionCastOp>(
          call, call->getResultTypes(), op->getResults());
    return success();
  }
};
} // namespace

void populateHostCallPatterns(RewritePatternSet &patterns) {
  patterns.add<RewriteHostCall>(patterns.getContext());
}
} // namespace mlir::openshmem::cir
