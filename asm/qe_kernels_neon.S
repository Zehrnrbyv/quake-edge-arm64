/*
 * Hand-tuned ARM64 (AArch64) SIMD Assembly kernels for quake-edge INT8 1D-CNN.
 *
 * Implements two assembly tiers for the hot quantized GEMV + ReLU + Q20 kernel:
 *   1. qe_qgemv_relu_i8_neon_asm : Baseline ARMv8.0 NEON (smull/sadalp, portable
 *      across all 64-bit ARM CPUs).
 *   2. qe_qgemv_relu_i8_sdot_asm : Hardware-specific ARMv8.2-A Dot-Product (sdot),
 *      processing 16 INT8 MACs per instruction with 4-row register tiling and
 *      32-byte inner-loop unrolling (128 MACs per inner iteration).
 *   3. qe_dot_i8_sdot_asm        : Hardware SDOT INT8 dot product for Dense layer.
 *
 * Calling convention (AAPCS64):
 *   x0 = const int8_t  *patch    (contiguous input slice, len = d_len)
 *   x1 = const int8_t  *weights  (row-major [c_out][d_len])
 *   x2 = const int32_t *bias     ([c_out])
 *   x3 = int8_t        *out      ([c_out], post-ReLU quantized [0..127])
 *   w4 = int            c_out    (multiple of 4: 16 or 32)
 *   w5 = int            d_len    (multiple of 16: 32, 80, or 160)
 *   w6 = int32_t        mult     (Q20 fixed-point requantization multiplier)
 *
 * All registers used (x0-x7, x9-x14, v0-v5, v16-v26) are caller-saved per
 * AAPCS64, eliminating stack frame setup and register save/restore overhead.
 */

    .text
    .arch armv8.2-a+dotprod

/* ============================================================================
 * 1) Hardware-specific ARMv8.2-A SDOT kernel (4-output-channel register tiled)
 * ============================================================================ */
    .global qe_qgemv_relu_i8_sdot_asm
    .type   qe_qgemv_relu_i8_sdot_asm, %function
    .p2align 4
qe_qgemv_relu_i8_sdot_asm:
    cmp     w4, #4
    b.lt    .Lsdot_done

    sxtw    x5, w5                      // 64-bit row stride (d_len)
    dup     v24.4s, w6                  // v24 = [mult, mult, mult, mult]
    mov     w7, #127
    dup     v25.4s, w7                  // v25 = [127, 127, 127, 127] (INT8 upper clamp)
    movi    v26.4s, #0                  // v26 = [0, 0, 0, 0] (ReLU lower clamp)

.Lsdot_row_loop:
    mov     x9, x0                      // x9  = &patch[0]
    mov     x10, x1                     // x10 = &weights[oc + 0][0]
    add     x11, x10, x5                // x11 = &weights[oc + 1][0]
    add     x12, x11, x5                // x12 = &weights[oc + 2][0]
    add     x13, x12, x5                // x13 = &weights[oc + 3][0]
    add     x1,  x13, x5                // advance base pointer for next 4 rows
    mov     x14, x5                     // remaining bytes = d_len

    // Zero 4 x 128-bit INT32 accumulator vectors (16 lanes total)
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0

    cmp     x14, #32
    b.lt    .Lsdot_tail16

.Lsdot_loop32:
    // Load 32 bytes of input patch ONCE (post-indexed addressing)
    ldp     q0, q1, [x9], #32

    // Tile across 4 output channels: 4 rows x 32 MACs = 128 MACs per iteration
    ldp     q2, q3, [x10], #32
    sdot    v16.4s, v0.16b, v2.16b
    sdot    v16.4s, v1.16b, v3.16b

    ldp     q4, q5, [x11], #32
    sdot    v17.4s, v0.16b, v4.16b
    sdot    v17.4s, v1.16b, v5.16b

    ldp     q2, q3, [x12], #32
    sdot    v18.4s, v0.16b, v2.16b
    sdot    v18.4s, v1.16b, v3.16b

    ldp     q4, q5, [x13], #32
    sdot    v19.4s, v0.16b, v4.16b
    sdot    v19.4s, v1.16b, v5.16b

    sub     x14, x14, #32
    cmp     x14, #32
    b.ge    .Lsdot_loop32

.Lsdot_tail16:
    cbz     x14, .Lsdot_epilogue
    ldr     q0, [x9], #16
    ldr     q2, [x10], #16
    sdot    v16.4s, v0.16b, v2.16b
    ldr     q3, [x11], #16
    sdot    v17.4s, v0.16b, v3.16b
    ldr     q4, [x12], #16
    sdot    v18.4s, v0.16b, v4.16b
    ldr     q5, [x13], #16
    sdot    v19.4s, v0.16b, v5.16b

.Lsdot_epilogue:
    // Horizontal pairwise sum of 4 accumulator vectors -> v16.4s = [sum0, sum1, sum2, sum3]
    addp    v16.4s, v16.4s, v17.4s
    addp    v18.4s, v18.4s, v19.4s
    addp    v16.4s, v16.4s, v18.4s

    // Add 4 INT32 biases and apply branchless ReLU: max(acc, 0)
    ldr     q20, [x2], #16
    add     v16.4s, v16.4s, v20.4s
    smax    v16.4s, v16.4s, v26.4s

    // Bit-exact Q20 rounded requantization: ((int64)acc * mult + (1<<19)) >> 20
    smull   v22.2d, v16.2s, v24.2s      // lanes 0, 1 -> 64-bit product
    smull2  v23.2d, v16.4s, v24.4s      // lanes 2, 3 -> 64-bit product
    rshrn   v22.2s, v22.2d, #20         // rounded >> 20 & narrow -> low 2 x int32
    rshrn2  v22.4s, v23.2d, #20         // rounded >> 20 & narrow -> high 2 x int32

    // Saturate to [0, 127], pack 4 x int32 -> 4 x int8, and store 4 bytes
    smin    v22.4s, v22.4s, v25.4s
    xtn     v22.4h, v22.4s
    xtn     v22.8b, v22.8h
    str     s22, [x3], #4

    subs    w4, w4, #4
    b.gt    .Lsdot_row_loop

.Lsdot_done:
    ret
    .size   qe_qgemv_relu_i8_sdot_asm, .-qe_qgemv_relu_i8_sdot_asm


/* ============================================================================
 * 2) Baseline ARMv8.0 NEON kernel (smull + sadalp, no dotprod extension)
 * ============================================================================ */
    .global qe_qgemv_relu_i8_neon_asm
    .type   qe_qgemv_relu_i8_neon_asm, %function
    .p2align 4
qe_qgemv_relu_i8_neon_asm:
    cmp     w4, #4
    b.lt    .Lneon_done

    sxtw    x5, w5
    dup     v24.4s, w6
    mov     w7, #127
    dup     v25.4s, w7
    movi    v26.4s, #0

.Lneon_row_loop:
    mov     x9, x0
    mov     x10, x1
    add     x11, x10, x5
    add     x12, x11, x5
    add     x13, x12, x5
    add     x1,  x13, x5
    mov     x14, x5

    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0

.Lneon_loop16:
    ldr     q0, [x9], #16               // load 16 input bytes once

    // Row 0: widening int8*int8 -> int16, pairwise accumulate -> int32 (overflow-free)
    ldr     q1, [x10], #16
    smull   v2.8h, v0.8b, v1.8b
    smull2  v3.8h, v0.16b, v1.16b
    sadalp  v16.4s, v2.8h
    sadalp  v16.4s, v3.8h

    // Row 1
    ldr     q1, [x11], #16
    smull   v2.8h, v0.8b, v1.8b
    smull2  v3.8h, v0.16b, v1.16b
    sadalp  v17.4s, v2.8h
    sadalp  v17.4s, v3.8h

    // Row 2
    ldr     q1, [x12], #16
    smull   v2.8h, v0.8b, v1.8b
    smull2  v3.8h, v0.16b, v1.16b
    sadalp  v18.4s, v2.8h
    sadalp  v18.4s, v3.8h

    // Row 3
    ldr     q1, [x13], #16
    smull   v2.8h, v0.8b, v1.8b
    smull2  v3.8h, v0.16b, v1.16b
    sadalp  v19.4s, v2.8h
    sadalp  v19.4s, v3.8h

    subs    x14, x14, #16
    b.gt    .Lneon_loop16

    // Identical vectorized reduction, bias, ReLU, and Q20 requantization epilogue
    addp    v16.4s, v16.4s, v17.4s
    addp    v18.4s, v18.4s, v19.4s
    addp    v16.4s, v16.4s, v18.4s

    ldr     q20, [x2], #16
    add     v16.4s, v16.4s, v20.4s
    smax    v16.4s, v16.4s, v26.4s

    smull   v22.2d, v16.2s, v24.2s
    smull2  v23.2d, v16.4s, v24.4s
    rshrn   v22.2s, v22.2d, #20
    rshrn2  v22.4s, v23.2d, #20

    smin    v22.4s, v22.4s, v25.4s
    xtn     v22.4h, v22.4s
    xtn     v22.8b, v22.8h
    str     s22, [x3], #4

    subs    w4, w4, #4
    b.gt    .Lneon_row_loop

.Lneon_done:
    ret
    .size   qe_qgemv_relu_i8_neon_asm, .-qe_qgemv_relu_i8_neon_asm


/* ============================================================================
 * 3) Hardware SDOT INT8 dot product: int32_t qe_dot_i8_sdot_asm(a, b, len)
 *    x0 = a, x1 = b, w2 = len (multiple of 16) -> w0 = sum
 * ============================================================================ */
    .global qe_dot_i8_sdot_asm
    .type   qe_dot_i8_sdot_asm, %function
    .p2align 4
qe_dot_i8_sdot_asm:
    movi    v0.4s, #0
    cmp     w2, #16
    b.lt    .Ldot_reduce

.Ldot_loop16:
    ldr     q1, [x0], #16
    ldr     q2, [x1], #16
    sdot    v0.4s, v1.16b, v2.16b
    subs    w2, w2, #16
    b.gt    .Ldot_loop16

.Ldot_reduce:
    addv    s0, v0.4s                   // horizontal sum of 4 x int32 -> s0
    fmov    w0, s0                      // return value in w0
    ret
    .size   qe_dot_i8_sdot_asm, .-qe_dot_i8_sdot_asm
