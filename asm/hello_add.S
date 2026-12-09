// Toolchain smoke test.
// int64_t asm_add(int64_t a, int64_t b);
// AArch64 calling convention (AAPCS64): arguments in x0, x1; result in x0.

    .text
    .global asm_add
    .type   asm_add, %function
asm_add:
    add     x0, x0, x1      // x0 <- x0 + x1  (3-address register instruction)
    ret                     // return to address in link register (x30)
    .size   asm_add, .-asm_add
