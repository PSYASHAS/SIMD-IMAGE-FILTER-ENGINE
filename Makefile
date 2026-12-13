# ============================================================================
# SIMD Image Filter Engine - Makefile
# Supports Linux / Ubuntu / WSL2 (ELF64) and Windows MinGW/w64devkit (WIN64)
# ============================================================================

CC      := gcc
NASM    := nasm

CFLAGS  := -Wall -Wextra -Werror -O2 -std=c11 -Iinclude
LDFLAGS :=

ifeq ($(OS),Windows_NT)
    NASM_FMT := -f win64 -DWIN64
    NASM_DBG := -g -F cv8
    EXE_EXT  := .exe
    RM_RF    := rm -rf
    MKDIR_P  := mkdir -p
else
    NASM_FMT := -f elf64 -DELF64
    NASM_DBG := -g -F dwarf
    EXE_EXT  :=
    RM_RF    := rm -rf
    MKDIR_P  := mkdir -p
endif

NASMFLAGS := $(NASM_FMT) -Iinclude/

BUILD_DIR := build
TARGET    := simd_filter$(EXE_EXT)
TEST_BIN  := test_runner$(EXE_EXT)

C_LIB_SRCS := src/pgm.c src/bench.c src/ref_filters.c
ASM_SRCS   := $(wildcard src/*.asm)

C_LIB_OBJS := $(patsubst src/%.c,$(BUILD_DIR)/%.o,$(C_LIB_SRCS))
ASM_OBJS   := $(patsubst src/%.asm,$(BUILD_DIR)/%.asm.o,$(ASM_SRCS))
MAIN_OBJ   := $(BUILD_DIR)/main.o
TEST_OBJ   := $(BUILD_DIR)/test_runner.o

.PHONY: all debug test clean help

all: $(TARGET)

debug: CFLAGS := -Wall -Wextra -Werror -g -O0 -std=c11 -Iinclude
debug: NASMFLAGS += $(NASM_DBG)
debug: clean all $(TEST_BIN)

$(BUILD_DIR):
	$(MKDIR_P) $(BUILD_DIR)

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

test: $(TEST_BIN)
	./$(TEST_BIN)

clean:
	$(RM_RF) $(BUILD_DIR) $(TARGET) $(TEST_BIN) output/_test_*.pgm

help:
	@echo "Targets:"
	@echo "  all    - Build $(TARGET) (default)"
	@echo "  debug  - Build with DWARF debug symbols for gdb"
	@echo "  test   - Build and run Phase 0 test suite"
	@echo "  clean  - Remove build artifacts"
