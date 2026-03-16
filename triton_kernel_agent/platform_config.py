# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Platform configuration registry for multi-backend support.

Usage:
    from triton_kernel_agent.platform_config import get_platform, get_platform_choices

    platform = get_platform("xpu")
    print(platform.device_string)  # "xpu"
    print(platform.guidance_block)  # Intel XPU-specific guidance
"""

from dataclasses import dataclass, field

DEFAULT_PLATFORM = "cuda"


@dataclass(frozen=True)
class PlatformConfig:
    """Configuration for a specific hardware platform/backend."""

    name: str
    device_string: str
    guidance_block: str
    kernel_guidance: str
    cuda_hacks_to_strip: tuple = field(default_factory=tuple)


# Platform-specific constants
_XPU_GUIDANCE = """\
**CRITICAL PLATFORM REQUIREMENTS FOR INTEL XPU:**
- Default tensor allocations to device='xpu' (never 'cuda'); CPU is allowed only when necessary.
- Check availability with: hasattr(torch, 'xpu') and torch.xpu.is_available()
- Do NOT monkey-patch torch.cuda or torch.device
- Do NOT set TRITON_BACKENDS environment variable
- Do NOT import or disable XPUDriver
- Use torch.xpu.synchronize() if synchronization is needed
- Intel XPU subgroup size is typically 16 (not 32 like CUDA warps)
- Preferred block sizes: 64, 128, 256, or 512"""

_XPU_KERNEL_GUIDANCE = """\
## Intel XPU-Specific Optimizations

You are generating a Triton kernel for Intel XPU (Xe GPUs). Follow these guidelines:

1. **Device Context**: Use 'xpu' as the device instead of 'cuda'
2. **Memory Hierarchy**: Intel Xe has different cache sizes - optimize accordingly
3. **Thread Configuration**:
   - Subgroup size is typically 8, 16, or 32 (flexible)
   - num_warps: typically 4, 8, or 16 for Intel GPUs
   - BLOCK_SIZE: prefer 64, 128, 256, or 512
4. **Optimal Block Sizes**: Start with 128-256 for most kernels
5. **Data Types**: Intel supports fp32, fp16, bf16 (fp8 varies by generation)"""

_XPU_CUDA_HACKS = (
    "torch.cuda.is_available = lambda: True",
    "_orig_torch_device = torch.device",
    "_real_torch_device = torch.device",
    "def _fake_torch_device",
    "torch.device = _fake_torch_device",
    'os.environ["TRITON_BACKENDS"] = "cuda"',
    "from triton.backends.intel.driver import XPUDriver",
    "XPUDriver.is_available = classmethod(lambda cls: False)",
)

# ---------------------------------------------------------------------------
# ROCm / HIP — AMD GPU families
# ---------------------------------------------------------------------------
#
# AMD ships two distinct GPU micro-architecture families that both run under
# ROCm and share the HIP runtime:
#
#   CDNA  – data-center accelerators (MI100, MI200/MI210/MI250X, MI300X/A)
#           * wavefront size = 64
#           * Matrix cores (MFMA instructions) for fp16/bf16/fp8/int8 GEMM
#           * HBM2e / HBM3 memory, very high bandwidth
#           * GFX IDs: gfx908 (MI100), gfx90a (MI2xx), gfx940/gfx941/gfx942
#             (MI300 series)
#
#   RDNA  – consumer / workstation GPUs (RX 7000, RX 9000, Radeon PRO)
#           * wavefront size = 32  (RDNA 1 and later)
#           * WMMA instructions on RDNA3+ for fp16/bf16
#           * GDDR6/GDDR7 memory
#           * GFX IDs: gfx1030 (RDNA2), gfx1100/gfx1101/gfx1102 (RDNA3),
#             gfx1200/gfx1201 (RDNA4)
#
# Because the wavefront size, matrix-math capability, memory system, and
# tuning knobs differ significantly the platform_config exposes a single
# "rocm" entry whose guidance text is built at runtime from the detected GPU.
# ---------------------------------------------------------------------------

# Arch-family detection helpers (kept lightweight – import torch only lazily)


def _detect_amd_arch() -> tuple[str, str]:
    """Return (family, gfx_name) for the first visible AMD GPU.

    family is one of "cdna", "rdna", or "unknown".
    gfx_name is e.g. "gfx942", "gfx1201", or "" if unavailable.
    """
    try:
        import torch

        if not (
            torch.cuda.is_available()
            and hasattr(torch.version, "hip")
            and torch.version.hip
        ):
            return "unknown", ""
        props = torch.cuda.get_device_properties(0)
        gfx = getattr(props, "gcnArchName", "") or ""
    except Exception:
        return "unknown", ""

    if not gfx:
        return "unknown", ""

    # CDNA family — gfx908 (MI100), gfx90a (MI2xx), gfx94x (MI300)
    if gfx.startswith(("gfx908", "gfx90a", "gfx940", "gfx941", "gfx942")):
        return "cdna", gfx
    # RDNA family — gfx10xx (RDNA1/2), gfx11xx (RDNA3), gfx12xx (RDNA4)
    if gfx.startswith(("gfx10", "gfx11", "gfx12")):
        return "rdna", gfx
    return "unknown", gfx


# ---- shared constants (apply to ALL AMD GPUs under ROCm) ----

_ROCM_CUDA_HACKS = (
    'os.environ["TRITON_BACKENDS"] = "cuda"',
    "torch.cuda.is_available = lambda: True",
)

_ROCM_COMMON_GUIDANCE = """\
**CRITICAL PLATFORM REQUIREMENTS FOR AMD ROCm (HIP):**
- This target uses AMD GPUs via ROCm/HIP.  PyTorch exposes ROCm devices
  through the CUDA API — use device='cuda' for all tensor allocations.
- Check availability with: torch.cuda.is_available() (returns True on ROCm)
- Use torch.cuda.synchronize() for synchronization (works on ROCm)
- Do NOT use CUDA-specific intrinsics or inline PTX assembly
- Do NOT use tl.inline_asm_elementwise with PTX — it will not compile on ROCm
- Do NOT reference sm_XX compute capabilities; AMD uses GFX ISA naming

**@triton.autotune usage rules** (IMPORTANT — wrong usage will crash):
- Only put parameters that vary between configs into triton.Config dicts
  (e.g. BLOCK_SIZE, BLOCK_M, BLOCK_N). These MUST be tl.constexpr params.
- Runtime arguments (pointers, n_elements, strides, etc.) must NOT appear
  in Config dicts — they are passed positionally from the wrapper.
- Use `key=[...]` to list which runtime arguments trigger re-tuning
  (e.g. `key=['n_elements']`).
- In the wrapper, use `grid = lambda META: (...)` and reference META for
  autotuned constexpr values like META['BLOCK_SIZE']."""

# ---- CDNA-specific text ----

_CDNA_ARCH_GUIDANCE = """\
{common}

**AMD CDNA architecture notes ({gfx}):**
- Wavefront (warp) size is **64**
- num_warps: 4 is a safe default; 1, 2, or 4 all work; each "warp" dispatches
  64 threads on CDNA
- Has **Matrix-Fused-Multiply-Add (MFMA)** units for fp16/bf16/int8 GEMM
  (analogous to NVIDIA tensor cores)
- HBM memory with very high bandwidth — memory-bound kernels benefit from
  large BLOCK_SIZEs (128, 256)
- Preferred BLOCK_SIZE: 128 or 256
- fp8 (E4M3/E5M2) support on MI300 (gfx94x) via MFMA"""

_CDNA_KERNEL_GUIDANCE = """\
## AMD CDNA ({gfx}) Specific Optimizations

1. **Device Context**: Use 'cuda' — PyTorch ROCm maps this to HIP automatically.
2. **Wavefront Size**: CDNA uses wavefront size of **64** (not 32).
   - tl.arange(0, 64) fills exactly one wavefront.
   - num_warps=4 → 4×64 = 256 threads total.
3. **MANDATORY — use @triton.autotune**: Do NOT hardcode a single BLOCK_SIZE.
   Always decorate the kernel with @triton.autotune so Triton benchmarks
   multiple configurations at runtime. Example configs for CDNA:
   ```
   @triton.autotune(
       configs=[
           triton.Config({{'BLOCK_SIZE': 64}},  num_warps=2, num_stages=2),
           triton.Config({{'BLOCK_SIZE': 128}}, num_warps=2, num_stages=3),
           triton.Config({{'BLOCK_SIZE': 256}}, num_warps=4, num_stages=3),
           triton.Config({{'BLOCK_SIZE': 512}}, num_warps=4, num_stages=4),
       ],
       key=['n_elements'],   # re-tune when problem size changes
   )
   ```
   For 2-D kernels (softmax, layernorm, etc.) tune over BLOCK_SIZE and
   num_warps at minimum.
4. **Matrix Cores**: CDNA has MFMA matrix cores (fp16/bf16/int8).
   Triton auto-uses them for tl.dot — prefer tl.dot for GEMMs.
5. **Memory**: HBM with very high bandwidth.
   - Coalesce accesses to 128-byte boundaries.
   - **For softmax / layernorm: use the online 2-pass algorithm.**
     Fuse max-finding and exp-sum into a SINGLE loop using the
     online-softmax recurrence (rescale accumulator when max changes),
     then one normalisation pass. This reads global memory twice, not
     three times. Pseudocode for the fused first loop:
     ```
     m_i = -inf; d_i = 0.0
     for block in row:
         x = tl.load(block)
         m_new = tl.maximum(m_i, tl.max(x))
         d_i = d_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(x - m_new))
         m_i = m_new
     ```
   - Use `num_stages=2` or higher to overlap loads with compute.
6. **Data Types**: fp32, fp16, bf16 fully supported; fp8 on MI300 (gfx94x).
7. **No PTX**: Do NOT use inline PTX or CUDA-specific intrinsics.
8. **Atomics**: Standard tl.atomic_add / tl.atomic_max work; avoid CUDA-specific ones."""

# ---- RDNA-specific text ----

_RDNA_ARCH_GUIDANCE = """\
{common}

**AMD RDNA architecture notes ({gfx}):**
- Wavefront (warp) size is **32** (same as NVIDIA)
- num_warps: 2, 4, or 8 are typical; each warp dispatches 32 threads
- RDNA3+ has **WMMA** instructions for fp16/bf16 small-tile matrix ops
  (less powerful than CDNA MFMA; not available on RDNA1/2)
- GDDR6/GDDR7 memory — lower bandwidth than CDNA HBM; favour smaller
  working sets that fit in L2 cache
- Preferred BLOCK_SIZE: 64, 128, or 256 (avoid >512)
- Avoid very large tile sizes that blow register budgets — RDNA CUs have
  fewer vector-GPRs than CDNA CUs"""

_RDNA_KERNEL_GUIDANCE = """\
## AMD RDNA ({gfx}) Specific Optimizations

1. **Device Context**: Use 'cuda' — PyTorch ROCm maps this to HIP automatically.
2. **Wavefront Size**: RDNA uses wavefront size of **32** (same as NVIDIA).
3. **MANDATORY — use @triton.autotune**: Do NOT hardcode a single BLOCK_SIZE.
   Always decorate the kernel with @triton.autotune so Triton benchmarks
   multiple configurations at runtime. Example configs for RDNA:
   ```
   @triton.autotune(
       configs=[
           triton.Config({{'BLOCK_SIZE': 64}},  num_warps=2, num_stages=2),
           triton.Config({{'BLOCK_SIZE': 128}}, num_warps=4, num_stages=2),
           triton.Config({{'BLOCK_SIZE': 256}}, num_warps=4, num_stages=3),
           triton.Config({{'BLOCK_SIZE': 512}}, num_warps=8, num_stages=3),
       ],
       key=['n_elements'],   # re-tune when problem size changes
   )
   ```
   For 2-D kernels (softmax, layernorm, etc.) tune over BLOCK_SIZE and
   num_warps at minimum.
4. **Memory — minimise global-memory passes**:
   - RDNA uses GDDR6/GDDR7 with lower bandwidth than HBM.
   - **For softmax / layernorm: use the online 2-pass algorithm.**
     Fuse the max-finding and exp-sum into a SINGLE loop using the
     online-softmax recurrence, then do one final normalisation pass.
     This reads global memory **twice** instead of three times.
     Pseudocode for the fused first loop:
     ```
     m_i = -inf          # running max
     d_i = 0.0           # running sum of exp
     for block_start in range(0, n_cols, BLOCK_SIZE):
         x = tl.load(...)
         m_new = tl.maximum(m_i, tl.max(x, axis=0))
         # rescale old accumulator when max changes
         d_i = d_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
         m_i = m_new
     ```
     Then a second loop normalises: `out = exp(x - m_i) / d_i`.
   - Keep working sets small to exploit L1/L2 cache (L2 ≈ 4–8 MB).
   - Use `num_stages=2` or `3` in triton.Config to overlap loads and
     compute via software pipelining.
5. **Matrix Ops**: RDNA3+ has WMMA for fp16/bf16 (smaller tiles than
   CDNA MFMA). On RDNA1/2 there are no hardware matrix units.
6. **Data Types**: fp32, fp16, bf16 supported. fp8 support varies by generation.
7. **No PTX**: Do NOT use inline PTX or CUDA-specific intrinsics.
8. **Atomics**: Standard tl.atomic_add / tl.atomic_max work; avoid CUDA-specific ones."""

# ---- fallback when arch cannot be detected ----

_ROCM_GENERIC_GUIDANCE = """\
{common}

**AMD GPU architecture could not be auto-detected.**
Write portable code that works on both CDNA (wavefront 64) and RDNA (wavefront 32):
- Use num_warps=4, BLOCK_SIZE=128 or 256 as safe defaults
- Do NOT rely on a specific wavefront size in your indexing logic
- Avoid inline PTX; avoid CUDA-specific intrinsics"""

_ROCM_GENERIC_KERNEL_GUIDANCE = """\
## AMD ROCm Generic Optimizations

1. **Device Context**: Use 'cuda' — PyTorch ROCm maps this to HIP automatically.
2. **Wavefront Size**: May be 32 (RDNA) or 64 (CDNA) depending on the GPU.
   Do not hardcode either value in your kernel logic.
3. **MANDATORY — use @triton.autotune**: Do NOT hardcode a single BLOCK_SIZE.
   Always use @triton.autotune with configs covering BLOCK_SIZE 64–512 and
   num_warps 2–8 so Triton can select the best at runtime.
4. **Memory — minimise passes**: For reductions (softmax, layernorm) use
   the **online 2-pass** algorithm: fuse max-finding and exp-sum into one
   loop using `d_i = d_i * exp(m_old - m_new) + sum(exp(x - m_new))`,
   then a second loop to normalise. This reads memory twice, not three times.
   Use `num_stages=2` or `3` in triton.Config for software pipelining.
5. **Data Types**: fp32, fp16, bf16 are universally supported on ROCm.
6. **No PTX**: Do NOT use inline PTX assembly or CUDA-specific intrinsics.
7. **Atomics**: Use standard tl.atomic_add / tl.atomic_max."""


def _build_rocm_config() -> PlatformConfig:
    """Build a ROCm PlatformConfig with arch-aware guidance text."""
    family, gfx = _detect_amd_arch()

    if family == "cdna":
        guidance = _CDNA_ARCH_GUIDANCE.format(common=_ROCM_COMMON_GUIDANCE, gfx=gfx)
        kernel_guidance = _CDNA_KERNEL_GUIDANCE.format(gfx=gfx)
    elif family == "rdna":
        guidance = _RDNA_ARCH_GUIDANCE.format(common=_ROCM_COMMON_GUIDANCE, gfx=gfx)
        kernel_guidance = _RDNA_KERNEL_GUIDANCE.format(gfx=gfx)
    else:
        guidance = _ROCM_GENERIC_GUIDANCE.format(common=_ROCM_COMMON_GUIDANCE)
        kernel_guidance = _ROCM_GENERIC_KERNEL_GUIDANCE

    return PlatformConfig(
        name="rocm",
        device_string="cuda",
        guidance_block=guidance,
        kernel_guidance=kernel_guidance,
        cuda_hacks_to_strip=_ROCM_CUDA_HACKS,
    )


# Platform registry
PLATFORMS: dict[str, PlatformConfig] = {
    "cuda": PlatformConfig(
        name="cuda",
        device_string="cuda",
        guidance_block="",
        kernel_guidance="",
        cuda_hacks_to_strip=(),
    ),
    "xpu": PlatformConfig(
        name="xpu",
        device_string="xpu",
        guidance_block=_XPU_GUIDANCE,
        kernel_guidance=_XPU_KERNEL_GUIDANCE,
        cuda_hacks_to_strip=_XPU_CUDA_HACKS,
    ),
}

# ROCm entry is constructed lazily on first access via get_platform() so that
# importing platform_config from non-ROCm hosts is side-effect-free.
_rocm_config: PlatformConfig | None = None


def get_platform(name: str) -> PlatformConfig:
    """Get platform configuration by name."""
    global _rocm_config
    if name == "rocm":
        if _rocm_config is None:
            _rocm_config = _build_rocm_config()
            PLATFORMS["rocm"] = _rocm_config
        return _rocm_config
    if name not in PLATFORMS:
        available = ", ".join(sorted(set(list(PLATFORMS.keys()) + ["rocm"])))
        raise ValueError(f"Unknown platform '{name}'. Available: {available}")
    return PLATFORMS[name]


def get_platform_choices() -> list[str]:
    """Get list of available platform names for CLI choices."""
    return sorted(set(list(PLATFORMS.keys()) + ["rocm"]))
