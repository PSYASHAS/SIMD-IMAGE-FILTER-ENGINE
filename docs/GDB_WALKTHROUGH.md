# GDB Register Walkthrough (Ubuntu WSL2 ELF64)

This walkthrough shows how to inspect general-purpose pointers, loop counters, memory bytes, and 128-bit SSE2 `XMM` registers while the assembly filter loops execute.

## 1. Build with Debug Symbols (`DWARF`)
```bash
make debug
```
This compiles C with `-g -O0` and assembles NASM with `-g -F dwarf`.

---

## 2. Walkthrough A: 4×-Unrolled SSE2 Pixel Inversion (`invert_simd`)

Launch `gdb`:
```bash
gdb ./simd_filter
```
Commands inside `gdb`:
```gdb
break invert_simd.aligned_vec64_loop
run -i tests/images/photo_real_512x512.pgm -f 1 -m simd -n 1 -o output/inverted.pgm
x/5i $rip
info registers rdi rsi rcx rdx r8 r9
stepi 5
info registers xmm0 xmm1 xmm4
x/16bx $rdi
stepi 4
x/16bx $rsi
```

### Captured Live Output (`docs/gdb_invert.txt`)
1. **Entry to `invert_simd.aligned_vec64_loop`** (`512×512` = `262,144` pixels):
   - Both `rdi` (`0x7ffff7f6c010`) and `rsi` (`0x7ffff7f2b010`) end in `0x0`, confirming **16-byte alignment** from `aligned_alloc(16, ...)`.
   - `rcx = 262144`, `rdx = 512`, `r8 = 0` (byte offset), `r9 = 262144` (64-byte loop bound).
2. **After `movdqa` loads + `pxor xmm0, xmm4`**:
   - `x/16bx $rdi` (first 16 input bytes):
     `0x2b 0x26 0x29 0x1e 0x22 0x17 0x1c 0x19 0x18 0x19 0x18 0x17 0x15 0x15 0x17 0x18`
   - `xmm4.v16_int8` (`0xFF` broadcast mask):
     `{0xff <repeats 16 times>}`
   - `xmm0.v16_int8` (inverted 16 pixels in parallel):
     `{0xd4, 0xd9, 0xd6, 0xe1, 0xdd, 0xe8, 0xe3, 0xe6, 0xe7, 0xe6, 0xe7, 0xe8, 0xea, 0xea, 0xe8, 0xe7}`
     Notice `0x2b ^ 0xff = 0xd4`, `0x26 ^ 0xff = 0xd9`, `0x29 ^ 0xff = 0xd6` (`255 - pixel`).
3. **After `movdqa [rsi + r8], xmm0`**:
   - `x/16bx $rsi`:
     `0xd4 0xd9 0xd6 0xe1 0xdd 0xe8 0xe3 0xe6 0xe7 0xe6 0xe7 0xe8 0xea 0xea 0xe8 0xe7`

---

## 3. Walkthrough B: 3×3 Sobel Convolution (`sobel_simd`) on Odd Size (`17×13`)

Commands inside `gdb`:
```gdb
break sobel_simd.simd_vec_loop
run -i tests/images/odd_17x13.pgm -f 2 -m simd -n 1 -o output/sobel.pgm
x/6i $rip
info registers rbx rcx rdx r8 r9 r10 r11 r12 r13
stepi 10
info registers xmm0 xmm1 xmm2 xmm3 xmm4 xmm5
```

### Captured Live Output (`docs/gdb_sobel.txt`)
1. **Row Pointers & Loop Bounds (`odd_17x13.pgm`)**:
   - `r12 = 17` (`width`), `r13 = 13` (`height`), `rbx = 1` (row `y = 1`), `rcx = 1` (col `x = 1`), `rdx = 3` (`w - 14`, safe 16-byte `movdqu` limit).
   - `r8  = 0x555555564220` (`src` row `y-1`)
   - `r9  = 0x555555564231` (`src` row `y`, exactly `+17` bytes = `0x11`!)
   - `r10 = 0x555555564242` (`src` row `y+1`, exactly `+17` bytes = `0x11`!)
   - `r11 = 0x555555563521` (`dst` row `y`)
2. **Widened 16-bit Neighborhood Lanes (`xmm5 = 0`)**:
   - `xmm0.v8_int16` (`p00`, offset `-1`): `{0x0, 0x1a, 0x26, 0x30, 0x3c, 0x5b, 0x64, 0x79}`
   - `xmm2.v8_int16` (`p01`, offset ` 0`, via `psrldq 1`): `{0x1a, 0x26, 0x30, 0x3c, 0x5b, 0x64, 0x79, 0x8b}`
   - `xmm1.v8_int16` (`p02`, offset `+1`, via `psrldq 1`): `{0x26, 0x30, 0x3c, 0x5b, 0x64, 0x79, 0x8b, 0x95}`
   - `xmm5.v8_int16` (`0` zero register): `{0x0 <repeats 8 times>}`

Raw batch captures are archived in [gdb_invert.txt](gdb_invert.txt) and [gdb_sobel.txt](gdb_sobel.txt).
