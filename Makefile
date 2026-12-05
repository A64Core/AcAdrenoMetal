# Copyright (c) 2026, A64Core Contributors. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

LLVM_VERSION       ?= 23.1.6
LLVM_TARBALL       := llvm-project-$(LLVM_VERSION).src.tar.xz
LLVM_URL           := https://github.com/llvm/llvm-project/releases/download/llvmorg-$(LLVM_VERSION)/$(LLVM_TARBALL)

BUILD_ROOT         ?= build
DEPS_DIR           ?= $(BUILD_ROOT)/deps
DIST_DIR           ?= dist

LLVM_ARM64_PREFIX  ?= $(shell brew --prefix llvm 2>/dev/null)
LLVM_ARM64E_PREFIX ?= $(DEPS_DIR)/llvm-$(LLVM_VERSION)-arm64e
LLVM_SRC_DIR       ?= $(DEPS_DIR)/llvm-src-$(LLVM_VERSION)
LLVM_BUILD_ARM64E  ?= $(DEPS_DIR)/llvm-build-arm64e

APPLE_CC           ?= $(shell xcrun -f clang)
APPLE_CXX          ?= $(shell xcrun -f clang++)
SDK_PATH           ?= $(shell xcrun --show-sdk-path)
LLVM_TBLGEN        ?= $(LLVM_ARM64_PREFIX)/bin/llvm-tblgen

BUILD_ARM64        := $(BUILD_ROOT)/arm64
BUILD_ARM64E       := $(BUILD_ROOT)/arm64e

.PHONY: all llvm-arm64e build-arm64 build-arm64e bundle test clean

all: bundle

# Build minimal backend-free LLVM 23 static libraries for macOS arm64e (idempotent).
llvm-arm64e: $(LLVM_ARM64E_PREFIX)/lib/cmake/llvm/LLVMConfig.cmake

$(LLVM_ARM64E_PREFIX)/lib/cmake/llvm/LLVMConfig.cmake:
	@if [ ! -x "$(LLVM_TBLGEN)" ]; then \
		echo "ERROR: Native arm64 llvm-tblgen not found at $(LLVM_TBLGEN). Set LLVM_ARM64_PREFIX or install Homebrew llvm."; \
		exit 1; \
	fi
	mkdir -p "$(DEPS_DIR)"
	@if [ ! -f "$(LLVM_SRC_DIR)/llvm/CMakeLists.txt" ]; then \
		echo "Downloading $(LLVM_URL)..."; \
		curl -fL --retry 3 "$(LLVM_URL)" -o "$(DEPS_DIR)/$(LLVM_TARBALL)"; \
		mkdir -p "$(LLVM_SRC_DIR)"; \
		tar -xf "$(DEPS_DIR)/$(LLVM_TARBALL)" -C "$(LLVM_SRC_DIR)" --strip-components=1 \
			"llvm-project-$(LLVM_VERSION).src/llvm" \
			"llvm-project-$(LLVM_VERSION).src/cmake" \
			"llvm-project-$(LLVM_VERSION).src/libc" \
			"llvm-project-$(LLVM_VERSION).src/third-party"; \
		rm -f "$(DEPS_DIR)/$(LLVM_TARBALL)"; \
	fi
	cmake -S "$(LLVM_SRC_DIR)/llvm" -B "$(LLVM_BUILD_ARM64E)" -G Ninja \
		-DCMAKE_BUILD_TYPE=Release \
		-DCMAKE_C_COMPILER="$(APPLE_CC)" \
		-DCMAKE_CXX_COMPILER="$(APPLE_CXX)" \
		-DCMAKE_OSX_ARCHITECTURES=arm64e \
		-DCMAKE_OSX_SYSROOT="$(SDK_PATH)" \
		-DCMAKE_INSTALL_PREFIX="$(CURDIR)/$(LLVM_ARM64E_PREFIX)" \
		-DLLVM_TABLEGEN="$(LLVM_TBLGEN)" \
		-DLLVM_TARGETS_TO_BUILD="" \
		-DLLVM_ENABLE_PROJECTS="" \
		-DLLVM_BUILD_TOOLS=OFF \
		-DLLVM_BUILD_UTILS=OFF \
		-DLLVM_INCLUDE_TOOLS=OFF \
		-DLLVM_INCLUDE_UTILS=OFF \
		-DLLVM_INCLUDE_TESTS=OFF \
		-DLLVM_INCLUDE_BENCHMARKS=OFF \
		-DLLVM_INCLUDE_EXAMPLES=OFF \
		-DLLVM_INCLUDE_DOCS=OFF \
		-DLLVM_ENABLE_ZLIB=OFF \
		-DLLVM_ENABLE_ZSTD=OFF \
		-DLLVM_ENABLE_LIBXML2=OFF \
		-DLLVM_ENABLE_TERMINFO=OFF \
		-DLLVM_ENABLE_CURSES=OFF \
		-DLLVM_ENABLE_RTTI=OFF \
		-DLLVM_ENABLE_EH=OFF \
		-DLLVM_ENABLE_PIC=ON
	ninja -C "$(LLVM_BUILD_ARM64E)" install
	rm -rf "$(LLVM_BUILD_ARM64E)" "$(LLVM_SRC_DIR)"

build-arm64:
	cmake -S . -B "$(BUILD_ARM64)" -G Ninja \
		-DCMAKE_BUILD_TYPE=Release \
		-DCMAKE_C_COMPILER="$(APPLE_CC)" \
		-DCMAKE_CXX_COMPILER="$(APPLE_CXX)" \
		-DCMAKE_OBJCXX_COMPILER="$(APPLE_CXX)" \
		-DCMAKE_OSX_ARCHITECTURES=arm64 \
		-DCMAKE_OSX_SYSROOT="$(SDK_PATH)" \
		-DLLVM_DIR="$(LLVM_ARM64_PREFIX)/lib/cmake/llvm"
	ninja -C "$(BUILD_ARM64)"

build-arm64e: llvm-arm64e
	cmake -S . -B "$(BUILD_ARM64E)" -G Ninja \
		-DCMAKE_BUILD_TYPE=Release \
		-DCMAKE_C_COMPILER="$(APPLE_CC)" \
		-DCMAKE_CXX_COMPILER="$(APPLE_CXX)" \
		-DCMAKE_OBJCXX_COMPILER="$(APPLE_CXX)" \
		-DCMAKE_OSX_ARCHITECTURES=arm64e \
		-DCMAKE_OSX_SYSROOT="$(SDK_PATH)" \
		-DLLVM_DIR="$(CURDIR)/$(LLVM_ARM64E_PREFIX)/lib/cmake/llvm"
	ninja -C "$(BUILD_ARM64E)" AcAdrenoMetal metal_api_smoke ac_metal_cts

bundle: build-arm64 build-arm64e
	rm -rf "$(DIST_DIR)"
	mkdir -p "$(DIST_DIR)"
	cp -R "$(BUILD_ARM64)/AcAdrenoMetal.bundle" "$(DIST_DIR)/AcAdrenoMetal.bundle"
	lipo -create \
		"$(BUILD_ARM64)/AcAdrenoMetal.bundle/Contents/MacOS/AcAdrenoMetal" \
		"$(BUILD_ARM64E)/AcAdrenoMetal.bundle/Contents/MacOS/AcAdrenoMetal" \
		-output "$(DIST_DIR)/AcAdrenoMetal.bundle/Contents/MacOS/AcAdrenoMetal"
	lipo -create \
		"$(BUILD_ARM64)/metal_api_smoke" \
		"$(BUILD_ARM64E)/metal_api_smoke" \
		-output "$(DIST_DIR)/metal_api_smoke"
	lipo -create \
		"$(BUILD_ARM64)/ac_metal_cts" \
		"$(BUILD_ARM64E)/ac_metal_cts" \
		-output "$(DIST_DIR)/ac_metal_cts"
	cp "$(BUILD_ARM64)/adreno_hw_smoke" "$(DIST_DIR)/adreno_hw_smoke"
	strip -x "$(DIST_DIR)/AcAdrenoMetal.bundle/Contents/MacOS/AcAdrenoMetal"
	strip -x "$(DIST_DIR)/metal_api_smoke"
	strip -x "$(DIST_DIR)/ac_metal_cts"
	strip -x "$(DIST_DIR)/adreno_hw_smoke"
	codesign --force --sign - "$(DIST_DIR)/AcAdrenoMetal.bundle/Contents/MacOS/AcAdrenoMetal"
	codesign --force --sign - "$(DIST_DIR)/metal_api_smoke"
	codesign --force --sign - "$(DIST_DIR)/ac_metal_cts"
	codesign --force --sign - "$(DIST_DIR)/adreno_hw_smoke"
	lipo -info "$(DIST_DIR)/AcAdrenoMetal.bundle/Contents/MacOS/AcAdrenoMetal"
	otool -L "$(DIST_DIR)/AcAdrenoMetal.bundle/Contents/MacOS/AcAdrenoMetal"
	lipo -info "$(DIST_DIR)/metal_api_smoke"
	otool -L "$(DIST_DIR)/metal_api_smoke"
	lipo -info "$(DIST_DIR)/ac_metal_cts"
	otool -L "$(DIST_DIR)/ac_metal_cts"

test: build-arm64
	ctest --test-dir "$(BUILD_ARM64)" --output-on-failure

clean:
	rm -rf "$(BUILD_ARM64)" "$(BUILD_ARM64E)" "$(DIST_DIR)"
