#include <stdio.h>
#include <stdint.h>

int64_t asm_add(int64_t a, int64_t b);

int main(void)
{
#if defined(__aarch64__)
    const char *arch = "AArch64";
#else
    const char *arch = "unknown";
#endif
    int64_t r = asm_add(40, 2);
    printf("Running on %s, asm_add(40, 2) = %lld\n", arch, (long long)r);
    return r == 42 ? 0 : 1;
}
