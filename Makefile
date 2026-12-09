# quake-edge build system
# Cross-compiles hybrid C + ARM64 NEON/SDOT assembly for AArch64 and runs under QEMU.

ifeq ($(origin CC),default)
CC := aarch64-linux-gnu-gcc
endif
QEMU       ?= qemu-aarch64
# -cpu max enables ARMv8.2-A Dot-Product (SDOT) instructions in QEMU
QEMU_FLAGS ?= -cpu max
CFLAGS     ?= -O2 -Wall -Wextra -std=c11 -march=armv8.2-a+dotprod
CFLAGS     += -Iinclude -D_DEFAULT_SOURCE
LDFLAGS    ?= -static
LDLIBS     := -lm

BUILD    := build
ASM_SRCS := asm/qe_kernels_neon.S
CNN_SRCS := src/qe_cnn.c src/qe_kernels_c.c $(ASM_SRCS)
APP_SRCS := src/main.c src/qe_io.c src/qe_stalta.c $(CNN_SRCS)
REC      ?= data/khmn.qew

.PHONY: all test bench demo hello run-hello run clean

all: $(BUILD)/quake-edge $(BUILD)/test_cnn $(BUILD)/bench_kernels

$(BUILD)/quake-edge: $(APP_SRCS) $(wildcard include/*.h) | $(BUILD)
	$(CC) $(CFLAGS) $(APP_SRCS) -o $@ $(LDFLAGS) $(LDLIBS)

$(BUILD)/test_cnn: tests/test_cnn.c $(CNN_SRCS) $(wildcard include/*.h) tests/golden_cnn.h | $(BUILD)
	$(CC) $(CFLAGS) tests/test_cnn.c $(CNN_SRCS) -o $@ $(LDFLAGS) $(LDLIBS)

$(BUILD)/bench_kernels: benchmarks/bench_kernels.c $(CNN_SRCS) $(wildcard include/*.h) tests/golden_cnn.h | $(BUILD)
	$(CC) $(CFLAGS) benchmarks/bench_kernels.c $(CNN_SRCS) -o $@ $(LDFLAGS) $(LDLIBS)

test: $(BUILD)/test_cnn
	$(QEMU) $(QEMU_FLAGS) $<

bench: $(BUILD)/bench_kernels
	$(QEMU) $(QEMU_FLAGS) $<

run: $(BUILD)/quake-edge
	$(QEMU) $(QEMU_FLAGS) $< $(REC) $(BUILD)/ratios.f32

demo: $(BUILD)/quake-edge
	$(QEMU) $(QEMU_FLAGS) $< data/khmn.qew
	$(QEMU) $(QEMU_FLAGS) $< data/kmrs.qew
	$(QEMU) $(QEMU_FLAGS) $< data/krts.qew
	$(QEMU) $(QEMU_FLAGS) $< data/false_alarms.qew

# --- Toolchain smoke test: C calls an ARM64 assembly function ---
$(BUILD)/hello: tests/hello.c asm/hello_add.S | $(BUILD)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

hello: $(BUILD)/hello

run-hello: $(BUILD)/hello
	$(QEMU) $(QEMU_FLAGS) $<

$(BUILD):
	mkdir -p $(BUILD)

clean:
	rm -rf $(BUILD)
