# Shared by the top-level and standalone component builds.
# Select each Clang independently; its C++ driver and LLVM tools default to
# siblings of the resolved compiler executable. All values may be overridden.
HOST_CC ?= clang
DEVICE_CC ?= clang
HOST_LLVM_BIN := $(dir $(realpath $(shell command -v $(HOST_CC))))
DEVICE_LLVM_BIN := $(dir $(realpath $(shell command -v $(DEVICE_CC))))
HOST_CXX ?= $(HOST_LLVM_BIN)clang++
DEVICE_CXX ?= $(DEVICE_LLVM_BIN)clang++
HOST_AR ?= $(HOST_LLVM_BIN)llvm-ar
HOST_NM ?= $(HOST_LLVM_BIN)llvm-nm
DEVICE_AR ?= $(DEVICE_LLVM_BIN)llvm-ar
DEVICE_OBJCOPY ?= $(DEVICE_LLVM_BIN)llvm-objcopy
DEVICE_OBJDUMP ?= $(DEVICE_LLVM_BIN)llvm-objdump
DEVICE_LD ?= $(DEVICE_LLVM_BIN)ld.lld
DYCC ?= dycc

export HOST_CC HOST_CXX HOST_AR HOST_NM
export DEVICE_CC DEVICE_CXX DEVICE_AR DEVICE_OBJCOPY DEVICE_OBJDUMP DEVICE_LD
export DYCC
