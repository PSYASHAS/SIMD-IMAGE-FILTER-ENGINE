# ============================================================================
# SIMD Image Filter Engine - Makefile
# Supports Linux / Ubuntu / WSL2 (ELF64) and Windows MinGW/w64devkit (WIN64)
# ============================================================================

CC      := gcc
NASM    := nasm

CFLAGS  := -Wall -Wextra -Werror -O2 -std=c11 -Iinclude
LDFLAGS :=

ifeq ($(OS),Windows_NT)
    NASM_FMT     := -f win64 -DWIN64
    NASM_DBG     := -g -F cv8
    EXE_EXT      := .exe
    RM_RF        := rm -rf
    MKDIR_P      := mkdir -p
    PTHREAD_FLAG :=
else
    NASM_FMT     := -f elf64 -DELF64
    NASM_DBG     := -g -F dwarf
    EXE_EXT      :=
    RM_RF        := rm -rf
    MKDIR_P      := mkdir -p
    PTHREAD_FLAG := -pthread
    CFLAGS       += $(PTHREAD_FLAG)
    LDFLAGS      += $(PTHREAD_FLAG) -lm
endif

NASMFLAGS := $(NASM_FMT) -Iinclude/

BUILD_DIR      := build
TSAN_BUILD_DIR := build_tsan
TARGET         := simd_filter$(EXE_EXT)
TEST_BIN       := test_runner$(EXE_EXT)
TSAN_TEST_BIN  := test_runner_tsan$(EXE_EXT)

C_LIB_SRCS := src/pgm.c src/bench.c src/ref_filters.c src/c_autovec.c src/dispatch.c src/mt.c src/pipeline.c src/analyze.c src/adaptive.c src/quality.c
ASM_SRCS   := $(wildcard src/*.asm)

C_LIB_OBJS      := $(patsubst src/%.c,$(BUILD_DIR)/%.o,$(C_LIB_SRCS))
ASM_OBJS        := $(patsubst src/%.asm,$(BUILD_DIR)/%.asm.o,$(ASM_SRCS))
MAIN_OBJ        := $(BUILD_DIR)/main.o
TEST_OBJ        := $(BUILD_DIR)/test_runner.o

TSAN_C_LIB_OBJS := $(patsubst src/%.c,$(TSAN_BUILD_DIR)/%.o,$(C_LIB_SRCS))
TSAN_ASM_OBJS   := $(patsubst src/%.asm,$(TSAN_BUILD_DIR)/%.asm.o,$(ASM_SRCS))
TSAN_TEST_OBJ   := $(TSAN_BUILD_DIR)/test_runner.o
TSAN_CFLAGS     := -Wall -Wextra -Werror -g -O1 -pthread -fsanitize=thread -std=c11 -Iinclude
TSAN_LDFLAGS    := -pthread -fsanitize=thread -lm

.PHONY: all debug tsan test bench bench-phase18 clean help

all: $(TARGET)

debug: CFLAGS := -Wall -Wextra -Werror -g -O0 $(PTHREAD_FLAG) -std=c11 -Iinclude
debug: NASMFLAGS += $(NASM_DBG)
debug: clean all $(TEST_BIN)

tsan: $(TSAN_TEST_BIN)
	TSAN_OPTIONS=allocator_may_return_null=1 ./$(TSAN_TEST_BIN)

$(BUILD_DIR):
	$(MKDIR_P) $(BUILD_DIR)

$(TSAN_BUILD_DIR):
	$(MKDIR_P) $(TSAN_BUILD_DIR)

$(TSAN_BUILD_DIR)/ref_filters.o: src/ref_filters.c | $(TSAN_BUILD_DIR)
	$(CC) $(TSAN_CFLAGS) -fno-tree-vectorize -c $< -o $@

$(TSAN_BUILD_DIR)/c_autovec.o: src/c_autovec.c | $(TSAN_BUILD_DIR)
	$(CC) -Wall -Wextra -Werror -O3 -msse2 -ftree-vectorize -std=c11 -Iinclude -c $< -o $@

$(TSAN_BUILD_DIR)/%.o: src/%.c | $(TSAN_BUILD_DIR)
	$(CC) $(TSAN_CFLAGS) -c $< -o $@

$(TSAN_BUILD_DIR)/%.asm.o: src/%.asm include/abi_macros.inc | $(TSAN_BUILD_DIR)
	$(NASM) $(NASMFLAGS) $< -o $@

$(TSAN_BUILD_DIR)/test_runner.o: tests/test_runner.c | $(TSAN_BUILD_DIR)
	$(CC) $(TSAN_CFLAGS) -c $< -o $@

$(TSAN_TEST_BIN): $(TSAN_TEST_OBJ) $(TSAN_C_LIB_OBJS) $(TSAN_ASM_OBJS)
	$(CC) $(TSAN_CFLAGS) $^ -o $@ $(TSAN_LDFLAGS)

# True scalar C baseline: disable GCC auto-vectorization so ref_* stays scalar
$(BUILD_DIR)/ref_filters.o: src/ref_filters.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -fno-tree-vectorize -c $< -o $@

# Bonus GCC auto-vectorized C comparison (-O3 with -ftree-vectorize)
$(BUILD_DIR)/c_autovec.o: src/c_autovec.c | $(BUILD_DIR)
	$(CC) -Wall -Wextra -Werror -O3 -msse2 -ftree-vectorize -std=c11 -Iinclude -c $< -o $@

$(BUILD_DIR)/%.o: src/%.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.asm.o: src/%.asm include/abi_macros.inc | $(BUILD_DIR)
	$(NASM) $(NASMFLAGS) $< -o $@

$(BUILD_DIR)/test_runner.o: tests/test_runner.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(TARGET): $(MAIN_OBJ) $(C_LIB_OBJS) $(ASM_OBJS)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

$(TEST_BIN): $(TEST_OBJ) $(C_LIB_OBJS) $(ASM_OBJS)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

test: $(TARGET) $(TEST_BIN)
	./$(TEST_BIN)
	./$(TARGET) --copy -i tests/images/photo_real_512x512.pgm -o output/_test_copy.pgm
	cmp -s tests/images/photo_real_512x512.pgm output/_test_copy.pgm
	./$(TARGET) --apply-all -i tests/images/odd_17x13.pgm -m simd -n 1
	./$(TARGET) --apply-all -i tests/images/odd_17x13.pgm --force scalar -n 1
	./$(TARGET) --apply-all -i tests/images/odd_17x13.pgm --force sse2 -n 1
	./$(TARGET) --bench-all -i tests/images/odd_17x13.pgm --force sse2 -n 2
	./$(TARGET) --pipeline gauss,bc,sharpen -i tests/images/odd_17x13.pgm -o output/_test_pipe.pgm -b 20 -c 120 -n 2
	./$(TARGET) --pipeline photo-enhance -i tests/images/odd_17x13.pgm -o output/_test_pipe.pgm --fuse -b 15 -c 120 -n 2
	./$(TARGET) --pipeline photo-enhance -i tests/images/odd_17x13.pgm -o output/_test_pipe.pgm --fuse-compare -b 15 -c 120 -n 2
	./$(TARGET) --analyze -i tests/images/photo_real_512x512.pgm
	./$(TARGET) --auto -i tests/images/photo_real_512x512.pgm -o output/_test_auto.pgm
	./$(TARGET) --quality -i tests/images/photo_real_512x512.pgm
	./$(TARGET) --threads 12 -i tests/images/tiny_1x1.pgm -f 2 -o output/_test_tiny.pgm
	! ./$(TARGET) --threads 0 -i tests/images/tiny_1x1.pgm -f 1
	! ./$(TARGET) --threads 999 -i tests/images/tiny_1x1.pgm -f 1
	! ./$(TARGET) --threads abc -i tests/images/tiny_1x1.pgm -f 1
	! ./$(TARGET) --pipeline badstage -i tests/images/tiny_3x3.pgm
	! ./$(TARGET) --pipeline "gauss," -i tests/images/tiny_3x3.pgm
	! ./$(TARGET) --pipeline "" -i tests/images/tiny_3x3.pgm
	$(MAKE) tsan
	rm -f output/_test_copy.pgm output/_test_pipe.pgm output/_test_auto.pgm output/_test_tiny.pgm output/inverted.pgm output/sobel.pgm output/blurred.pgm output/sharpened.pgm output/adjusted.pgm

bench: $(TARGET)
	$(MKDIR_P) benchmarks
	./$(TARGET) --bench-csv benchmarks/benchmark_results.csv -n 25

bench-phase18: $(TARGET)
	$(MKDIR_P) benchmarks
	./$(TARGET) --bench-phase18 benchmarks/phase18_extended.csv -w 5 -n 25

clean:
	$(RM_RF) $(BUILD_DIR) $(TSAN_BUILD_DIR) $(TARGET) $(TEST_BIN) $(TSAN_TEST_BIN) output/_test_*.pgm

help:
	@echo "Targets:"
	@echo "  all           - Build $(TARGET) (default)"
	@echo "  debug         - Build with DWARF/CV8 debug symbols for gdb"
	@echo "  tsan          - Build and run isolated ThreadSanitizer test suite"
	@echo "  test          - Build and run full verification suite + CLI errors + TSan"
	@echo "  bench         - Run Phase 7 512/2048/4096 median benchmark & export CSV"
	@echo "  bench-phase18 - Run Phase 18 extended dashboard benchmark & export unified CSV"
	@echo "  clean         - Remove build artifacts"
