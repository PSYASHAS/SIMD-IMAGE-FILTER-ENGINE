#!/usr/bin/env bash
# End-to-end Phase 9 Demo Script (Ubuntu / WSL2)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== 1. Build Release Binary ==="
make clean
make

echo ""
echo "=== 2. Run Automated Verification Suite (make test) ==="
make test

echo ""
echo "=== 3. Batch Apply All 5 Filters to Real Photo (output/*.pgm) ==="
./simd_filter --apply-all -i tests/images/photo_real_512x512.pgm -m simd -n 50

echo ""
echo "=== 4. Scalar vs SSE2 vs AVX2 Comparison on Sobel (512x512) ==="
./simd_filter -i tests/images/photo_real_512x512.pgm -f 2 -m both -n 200 -o output/sobel.pgm

echo ""
echo "=== 5. Alignment Benchmark (movdqa vs movdqu) ==="
./simd_filter --bench-align -n 100

echo ""
echo "=== Demo Complete! Generated outputs in output/: ==="
ls -lh output/*.pgm
