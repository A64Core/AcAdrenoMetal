# AcAdrenoMetal

Userspace Metal driver and AIR-to-ir3-to-PM4 compiler stack for Qualcomm Adreno A6xx GPUs on [A64Core](https://github.com/A64Core/A64CorePkg).

> [!WARNING]
> `AcAdrenoMetal` is in early alpha development and is not yet finalized.

## Architecture

- **AIR Frontend (`src/compiler/mtlb`, `src/compiler/air`)**: Parses Metal `.metallib` containers (including universal `0xCAFEBABE` fat libraries) and translates Apple AIR bitcode via LLVM 23 into structured Mesa NIR.
- **ir3 Backend (`src/compiler/ir3`, `third_party/mesa`)**: Compiles structured NIR into Adreno A6xx machine code and hardware state metadata using the upstream Mesa `nir` / `freedreno/ir3` compiler libraries (`third_party/mesa` Git submodule).
- **PM4 Command Stream & KMD Bridge (`src/hw`, `src/kmd`)**: Emits Adreno A6xx Compute and SYSMEM 3D PM4 command streams and submits them through [`AcQcomAdreno`](https://github.com/A64Core/AcQcomAdreno).

## Build

Requires CMake, Ninja, Python 3 (`mako`, `pyyaml`), and LLVM 23 (`Core`, `BitReader`, `Support`, `Transforms`).

```bash
git submodule update --init --recursive
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
```

## Credits

- [Mesa 3D](https://gitlab.freedesktop.org/mesa/mesa) -- `nir` and `freedreno/ir3` shader compiler libraries (`third_party/mesa`, `MIT`).
- [LLVM Project](https://llvm.org/) -- LLVM 23 bitcode reader and IR core (`Apache-2.0 WITH LLVM-exception`).

## License

BSD 3-Clause License (`BSD-3-Clause`). See [LICENSE](LICENSE).
