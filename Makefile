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

BUILD_DIR := build
TARGET    := simd_filter$(EXE_EXT)
TEST_BIN  := test_runner$(EXE_EXT)

C_LIB_SRCS := src/pgm.c src/bench.c src/ref_filters.c src/c_autovec.c src/dispatch.c src/mt.c src/pipeline.c src/analyze.c src/adaptive.c src/quality.c
ASM_SRCS   := $(wildcard src/*.asm)

C_LIB_OBJS := $(patsubst src/%.c,$(BUILD_DIR)/%.o,$(C_LIB_SRCS))
ASM_OBJS   := $(patsubst src/%.asm,$(BUILD_DIR)/%.asm.o,$(ASM_SRCS))
MAIN_OBJ   := $(BUILD_DIR)/main.o
TEST_OBJ   := $(BUILD_DIR)/test_runner.o

.PHONY: all debug tsan test bench bench-phase18 clean help

all: $(TARGET)

debug: CFLAGS := -Wall -Wextra -Werror -g -O0 $(PTHREAD_FLAG) -std=c11 -Iinclude
debug: NASMFLAGS += $(NASM_DBG)
debug: clean all $(TEST_BIN)

tsan: CFLAGS := -Wall -Wextra -Werror -g -O1 -pthread -fsanitize=thread -std=c11 -Iinclude
tsan: LDFLAGS := -pthread -fsanitize=thread -lm
tsan: clean $(TEST_BIN)
	TSAN_OPTIONS=allocator_may_return_null=1 ./$(TEST_BIN)

$(BUILD_DIR):
	$(MKDIR_P) $(BUILD_DIR)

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
	rm -f output/_test_copy.pgm output/_test_pipe.pgm output/_test_auto.pgm output/inverted.pgm output/sobel.pgm output/blurred.pgm output/sharpened.pgm output/adjusted.pgm

bench: $(TARGET)
	$(MKDIR_P) benchmarks
	./$(TARGET) --bench-csv benchmarks/benchmark_results.csv -n 25

bench-phase18: $(TARGET)
	$(MKDIR_P) benchmarks
	./$(TARGET) --bench-phase18 benchmarks/phase18_extended.csv -w 5 -n 25

clean:
	$(RM_RF) $(BUILD_DIR) $(TARGET) $(TEST_BIN) output/_test_*.pgm

help:
	@echo "Targets:"
	@echo "  all    - Build $(TARGET) (default)"
	@echo "  debug  - Build with DWARF/CV8 debug symbols for gdb"
	@echo "  test   - Build and run full byte-exact verification suite"
	@echo "  bench  - Run 512/2048/4096 median benchmark & export CSV"
	@echo "  clean  - Remove build artifacts"
