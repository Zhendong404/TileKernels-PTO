"""Per-token cast-and-cast-back on the PTO Parallel pipeline.

Port of `per_token_cast_and_cast_back_vmi.py`: everything outside `T.SimdVF`
(the block-shape search, the buffer versions, the `T.Persistent` traversal and
the `T.copy` staging) is unchanged, and the VMI intrinsics of each region are
re-expressed as `T.Parallel` lane programs. One region per pass, so the passes
do not pay extra VF calls.

The helpers keep the ASC/VMI names, order and signatures. What changes inside
a region: the VMI source reduces all `tile_k // num_per_channels` groups of a
tile with one `vcmax(group=...)` and applies pre-broadcast scales to a
128/256-element strip, while the Parallel path has neither a grouped reduction
nor a group broadcast. Each group therefore becomes one Parallel unit and the
tile loop of a helper unrolls over its groups; the scale reads become
lane-uniform loads that the lane arithmetic broadcasts, so `load_sf` /
`load_sf_dintlv` + `vbrc` collapse into the index expression, and
`cast_and_cast_back_bf16_no_round` is the generic path with a bf16 store.
`per_token_cast_pto` follows the same shape.

Open issue -- frontend bug, filed as PTO-ISA/tilelang#96, kept as a reproducer:
a lane-uniform value inside SIMD_VF
is folded into *scalar* code, so `get_sf_from_inv` (one scale per group) emits a
scalar `pto.bitcast`, and the CCE backend has no `bf16 = bitcast i16` /
`f32 = bitcast i32` selection. The vector forms (`vinterpret_cast`) are fine, and
`T.fill` already broadcasts before casting for the same reason. This file keeps
the VMI-faithful form so the failure is reproducible; the working variant stores
both power-of-two scales in `compute_sf` (`patches/workaround-store-sf.patch`).

Two steps have no Parallel form yet, both marked TODO(tilelang):
  * the fp4 (`e2m1`) lanes -- `VerifyParallelToPTO` rejects sub-byte element
    types, so the `float4_e2m1fn` round trip only lowers once the frontend
    exposes packed fp4;
  * the fp32 divide of the non-rounded scale -- the Parallel `/` is the ISA
    hardware divide, which is not correctly rounded (see `compute_sf`).
"""

import tilelang
from tilelang.ascend import language as T
from tilelang.transform import PassConfigKey

from tile_kernels.config import get_max_ub_per_vector_core
from tile_kernels.quant.common import CastOutputConfig
from tile_kernels.utils import align

# BF16 bit-field constants for power-of-two round_sf (ASC values).
_ABS_MASK_BF16 = 0x7FFF
_BF16_EXP_BIAS = 0x7F00
_EXP_MASK_F32 = 0x7F800000
_F32_EXP_BIAS = 0x7F000000

# Match TileLang ASC's default for a bare S.vdiv: precise FP32 division unless a
# caller explicitly enables fast math for the whole kernel.
FAST_MATH = False
PTO_FAST_MATH = {PassConfigKey.TL_ENABLE_FAST_MATH: FAST_MATH}


def _get_block_shape(hidden: int, dtype: T.dtype, num_stages: int, num_per_channels: int) -> tuple[int, int]:
    """Choose the widest valid block_k and largest UB-fitting block_m (ASC)."""
    stage_budget = get_max_ub_per_vector_core(use_simt=False) // num_stages

    alignment = 256 if hidden % 256 == 0 else 128
    for block_k in range(hidden, alignment - 1, -alignment):
        if hidden % block_k != 0:
            continue
        for block_m in range(32, 0, -1):
            num_sf = align(block_m * align(block_k // num_per_channels, 8), 64)
            ub_usage = block_m * block_k * dtype.bits // 4 + num_sf * 12
            if ub_usage <= stage_budget:
                return block_m, block_k

@tilelang.jit(target='pto', pass_configs=PTO_FAST_MATH)
def get_per_token_cast_and_cast_back_kernel_pto(
    hidden: int,
    token_stride: int,
    dtype: T.dtype,
    out_config: CastOutputConfig,
    num_vec_cores: int,
):
    """PTO Parallel entry; mirrors get_per_token_cast_and_cast_back_kernel_vmi.

    The only structural differences from the VMI source of truth are the
    logical `T.Parallel` bodies inside the three T.SimdVF regions.
    """
    num_per_channels = out_config.sf_block[1]
    is_bf16_in = dtype == T.bfloat16
    assert dtype in (T.bfloat16, T.float32), 'Ascend per-token cast and cast-back only supports bf16 or fp32 input'
    assert (num_per_channels, out_config.use_e4m3_sf) in ((16, True), (32, False)), 'Ascend supports per-16 with E4M3 SF or per-32 without E4M3 SF'
    assert hidden % 128 == 0, 'Ascend per-token cast and cast-back hidden must be a multiple of 128'

    is_fp4_out = out_config.dtype == T.float4_e2m1fn
    round_sf = out_config.round_sf
    quant_max = 6.0 if is_fp4_out else 448.0
    round_carry = 0x003FFFFF if is_fp4_out else 0x001FFFFF
    quant_max_exp = 0x01000000 if is_fp4_out else 0x04000000

    num_stages = 3

    block_m, block_k = _get_block_shape(hidden, dtype, num_stages, num_per_channels)
    # Pad only the final four scales when a row has a 128-element tail.
    num_groups = align(block_k // num_per_channels, 8)

    num_sf = align(block_m * num_groups, 64)
    use_bf16_sf = is_bf16_in and round_sf
    sf_inv_dtype = T.bfloat16 if use_bf16_sf else T.float32
    use_bf16_dequant = is_bf16_in and out_config.use_e4m3_sf
    sf_dtype = T.bfloat16 if use_bf16_dequant else T.float32

    num_tokens = T.dynamic('num_tokens')

    # Lane programs. A region keeps 64 logical lanes (one 256-byte register of
    # f32, half of one for bf16): every Parallel unit below is one scale group
    # wide (16 or 32 lanes), so a wider region only pads the masked-off lanes.
    sf_lanes = 64
    value_lanes = 64

    @T.macro
    def get_sf_from_inv(sf_inv):
        """Recover power-of-two scales from inverse scales using exponent bits."""
        if use_bf16_sf:
            return T.reinterpret(T.uint16(_BF16_EXP_BIAS) - T.reinterpret(sf_inv, T.uint16), T.bfloat16)
        return T.reinterpret(_F32_EXP_BIAS - T.reinterpret(sf_inv, T.uint32), T.float32)

    @T.macro
    def collect_amax_tile(x_ub, amax_ub, row, col, tile_k):
        """Compute and store the maximum absolute value of each scale group in one tile.

        The VMI source reduces all `tile_k // num_per_channels` groups with one
        `vcmax(group=...)`; the Parallel path has no grouped reduction, so the
        tile becomes one reducer epoch per group.
        """
        sf_offset = row * num_groups + col // num_per_channels
        for group in range(tile_k // num_per_channels):
            acc = T.alloc_reducer((1,), T.float32, op='max')
            amax = T.alloc_local((1,), T.float32)
            # The clamp is the reducer's logical seed: the maximum over clamped
            # |x| equals the clamp of the maximum, and `compute_sf` clamps again.
            T.reducer_init(acc, out_config.clamp_min_value)
            for lane in T.Parallel(num_per_channels):
                if is_bf16_in:
                    abs_bf16 = T.reinterpret(
                        T.reinterpret(x_ub[row, col + group * num_per_channels + lane], T.uint16) & _ABS_MASK_BF16,
                        T.bfloat16,
                    )
                    T.reducer_update(acc[0], T.cast(abs_bf16, T.float32))
                else:
                    T.reducer_update(acc[0], T.abs(x_ub[row, col + group * num_per_channels + lane]))
            T.finalize_reducer(acc, amax)
            amax_ub[sf_offset + group] = amax[0]

    @T.macro
    def collect_amax(x_ub, amax_ub):
        """Collect per-group maxima across all rows and tiles in the UB block."""
        with T.SimdVF(lanes=sf_lanes):
            tile_k = num_per_channels * 8
            for row in T.serial(block_m):
                # A zero-trip strip loop (block_k < tile_k) would leave its reducer
                # epoch unfinalized; the tail below covers that row instead.
                if block_k // tile_k:
                    for tile in T.serial(block_k // tile_k):
                        collect_amax_tile(x_ub, amax_ub, row, tile * tile_k, tile_k)
                if block_k % tile_k:
                    collect_amax_tile(x_ub, amax_ub, row, block_k - 128, 128)

    @T.macro
    def compute_sf(amax_ub, sf_ub, sf_inv_ub):
        """Compute scales and inverse scales from group maxima in the requested scale format."""
        with T.SimdVF(lanes=sf_lanes):
            for sf_batch in T.serial(num_sf // sf_lanes):
                for lane in T.Parallel(sf_lanes):
                    index = sf_batch * sf_lanes + lane
                    clamped_amax = T.max(amax_ub[index], out_config.clamp_min_value)
                    if round_sf:
                        rounded_amax_exp_u32 = (T.reinterpret(clamped_amax, T.uint32) + round_carry) & _EXP_MASK_F32
                        # `T.uint32` is load-bearing: the bias sum exceeds int32.
                        sf_inv = T.reinterpret(T.uint32(_F32_EXP_BIAS + quant_max_exp) - rounded_amax_exp_u32, T.float32)
                        sf_inv_ub[index] = T.cast(sf_inv, T.bfloat16) if use_bf16_sf else sf_inv
                    else:
                        # TODO(tilelang): `/` is the ISA hardware divide here and is
                        # not correctly rounded; the VMI source asks for the 'exact'
                        # tier, which the Parallel frontend does not expose yet.
                        sf = clamped_amax / quant_max
                        if out_config.use_e4m3_sf:
                            sf_f32 = T.cast(
                                T.cast(T.min(sf, 448.0), T.float8_e4m3fn, round='rn', sat=True), T.float32
                            )
                            sf_ub[index] = T.cast(sf_f32, T.bfloat16) if use_bf16_dequant else sf_f32
                            sf_inv_ub[index] = 1.0 / sf_f32
                        else:
                            sf_ub[index] = sf
                            sf_inv_ub[index] = quant_max / clamped_amax

    @T.macro
    def clamp_e4m3(values):
        """Clamp normalized values to the finite E4M3 range."""
        # Rounding SF down can make normalized values exceed E4M3's finite range.
        return T.min(T.max(values, -448.0), 448.0)

    @T.macro
    def f32_to_bf16_round_odd(value):
        """Round-half-to-odd f32 -> bf16 (source: the `vunzip`/`vor`/`vmin` of the VMI pair)."""
        bits = T.reinterpret(value, T.uint32)
        low = bits & 0xFFFF
        # uint32 lanes: a plain `1`/`0` select would need an extra reinterpret
        # before the `|` below, and `vmin(low, 1)` has no integer form here.
        sticky = T.Select(low != T.uint32(0), T.uint32(1), T.uint32(0))
        return T.reinterpret(T.cast((bits >> 16) | sticky, T.uint16, sat=False), T.bfloat16)

    @T.macro
    def cast_and_cast_back_f32_pair(scaled, sf):
        """Round-trip one f32 lane through e4m3/fp4 and rescale by sf."""
        if is_fp4_out:
            # TODO(tilelang): fp4 has no element addressing on the PTO Parallel
            # path yet, so these lanes only lower once the frontend exposes
            # packed fp4 (same gap as `per_token_cast_pto`).
            scaled_bf16 = f32_to_bf16_round_odd(scaled)
            recovered = T.cast(T.cast(scaled_bf16, T.float4_e2m1fn, round='rn'), T.bfloat16)
            if use_bf16_dequant:
                return recovered * sf
            return T.cast(recovered, T.float32) * sf
        cast_back = T.cast(
            T.cast(clamp_e4m3(scaled) if out_config.use_e4m3_sf else scaled, T.float8_e4m3fn, round='rn', sat=True),
            T.float32,
        )
        if use_bf16_dequant:
            return T.cast(cast_back, T.bfloat16, round='rz', sat=False) * sf
        return cast_back * sf

    @T.macro
    def cast_and_cast_back_bf16(scaled, sf):
        """bf16 round_sf lane: bf16 -> e4m3/e2m1 -> bf16, rescaled by bf16 sf."""
        if is_fp4_out:
            recovered = T.cast(T.cast(scaled, T.float4_e2m1fn, round='rn'), T.bfloat16)
        else:
            quantized = T.cast(T.cast(scaled, T.float32), T.float8_e4m3fn, round='rn', sat=True)
            recovered = T.cast(T.cast(quantized, T.float32), T.bfloat16, round='rz', sat=False)
        return recovered * sf

    @T.macro
    def cast_and_cast_back(x_ub, out_ub, row, col, sf, sf_inv):
        """Load, scale, quantize, dequantize, and store one scale group of values.

        Source: the per-strip `cast_and_cast_back` body. `sf`/`sf_inv` arrive in
        their storage dtype, so a bf16 sf keeps the final multiply in bf16.
        """
        for lane in T.Parallel(num_per_channels):
            if is_bf16_in:
                values = T.cast(x_ub[row, col + lane], T.float32)
            else:
                values = x_ub[row, col + lane]
            scaled = values * sf_inv
            output = cast_and_cast_back_f32_pair(scaled, sf)
            if use_bf16_dequant:
                out_ub[row, col + lane] = output
            elif is_bf16_in:
                out_ub[row, col + lane] = T.cast(output, T.bfloat16)
            else:
                out_ub[row, col + lane] = output

    @T.macro
    def cast_and_cast_back_tile(x_ub, sf_ub, sf_inv_ub, out_ub, row, col, tile_k):
        """Quantize and dequantize one per-32 tile of `tile_k` values.

        Source: `cast_and_cast_back_per32_tile`, which also serves the per-16
        form. The VMI macro receives the scales pre-broadcast (`sf_inv_bias` is
        not needed either, the exponent bias is a scalar here); a group is one
        Parallel unit, so the tile unrolls into one unit per group.
        """
        sf_offset = row * num_groups + col // num_per_channels
        for group in range(tile_k // num_per_channels):
            group_col = col + group * num_per_channels
            group_sf = sf_offset + group
            if use_bf16_sf:
                # bf16 round_sf: the whole round trip stays in the bf16 domain.
                for lane in T.Parallel(num_per_channels):
                    sf_inv = sf_inv_ub[group_sf]
                    scaled = x_ub[row, group_col + lane] * sf_inv
                    out_ub[row, group_col + lane] = cast_and_cast_back_bf16(scaled, get_sf_from_inv(sf_inv))
            else:
                if round_sf:
                    sf = get_sf_from_inv(sf_inv_ub[group_sf])
                else:
                    sf = sf_ub[group_sf]
                cast_and_cast_back(x_ub, out_ub, row, group_col, sf, sf_inv_ub[group_sf])

    @T.macro
    def cast_and_cast_back_per16(x_ub, sf_ub, sf_inv_ub, out_ub):
        """Process each row with per-16 scaling in tiles of 128 elements."""
        with T.SimdVF(lanes=value_lanes):
            for row in T.serial(block_m):
                for tile in T.serial(block_k // 128):
                    cast_and_cast_back_tile(x_ub, sf_ub, sf_inv_ub, out_ub, row, tile * 128, 128)

    @T.macro
    def cast_and_cast_back_per32(x_ub, sf_ub, sf_inv_ub, out_ub):
        """Process each row with per-32 scaling, including any 128-element tail."""
        with T.SimdVF(lanes=value_lanes):
            for row in T.serial(block_m):
                for tile in T.serial(block_k // 256):
                    cast_and_cast_back_tile(x_ub, sf_ub, sf_inv_ub, out_ub, row, tile * 256, 256)
                if block_k % 256:
                    cast_and_cast_back_tile(x_ub, sf_ub, sf_inv_ub, out_ub, row, block_k - 128, 128)

    @T.prim_func
    def per_token_cast_and_cast_back_kernel(x: T.StridedTensor[(num_tokens, hidden), (token_stride, 1), dtype]):
        with T.Kernel(num_vec_cores) as core_id:
            x_ub = T.alloc_shared((block_m, block_k), dtype)
            amax_ub = T.alloc_shared((num_sf,), T.float32)
            sf_ub = T.alloc_shared((num_sf,), sf_dtype)
            sf_inv_ub = T.alloc_shared((num_sf,), sf_inv_dtype)
            out_ub = T.alloc_shared((block_m, block_k), dtype)
            versions = {x_ub: num_stages, amax_ub: num_stages, sf_inv_ub: num_stages, out_ub: num_stages}
            if not round_sf:
                versions[sf_ub] = num_stages
            T.annotate_buffer_versions(versions)

            for pid_token, pid_hidden in T.Persistent(
                [T.ceildiv(num_tokens, block_m), hidden // block_k],
                num_vec_cores,
                core_id,
                group_size=1,
                num_stages=num_stages,
                annotations={'enable_offset': True},
            ):
                T.copy(x[pid_token * block_m, pid_hidden * block_k], x_ub)
                collect_amax(x_ub, amax_ub)
                compute_sf(amax_ub, sf_ub, sf_inv_ub)
                if num_per_channels == 16:
                    cast_and_cast_back_per16(x_ub, sf_ub, sf_inv_ub, out_ub)
                else:
                    cast_and_cast_back_per32(x_ub, sf_ub, sf_inv_ub, out_ub)
                T.copy(out_ub, x[pid_token * block_m, pid_hidden * block_k])

    return per_token_cast_and_cast_back_kernel
