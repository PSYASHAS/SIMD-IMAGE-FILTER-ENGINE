#!/usr/bin/env bash
# End-to-end Phase 20 Demo Script (Ubuntu / WSL2)
# Runs auto-enhance on a dark image and a noisy image, prints adaptive decisions,
# and displays the Phase 18 scalability chart.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== 1. Build Release Binary ==="
make

echo ""
echo "=== 2. Run Auto-Enhance on Dark Image (512x512) ==="
./simd_filter --auto -i tests/images/demo_dark_512x512.pgm -o output/demo_dark_auto.pgm

echo ""
echo "=== 3. Run Auto-Enhance on Noisy Image (512x512) ==="
./simd_filter --auto -i tests/images/demo_noisy_512x512.pgm -o output/demo_noisy_auto.pgm

echo ""
echo "=== 4. Fused vs Unfused Pipeline Comparison (photo-enhance, 512x512) ==="
./simd_filter --pipeline photo-enhance -i tests/images/photo_real_512x512.pgm -o output/demo_pipeline.pgm --fuse-compare -b 15 -c 120

echo ""
echo "=== 5. Scalability Chart ==="
CHART_PATH="$ROOT_DIR/benchmarks/phase18_scalability.png"
if [[ -f "$CHART_PATH" ]]; then
    echo "Scalability chart ready: $CHART_PATH"
    if [[ "${DEMO_NO_OPEN:-0}" != "1" ]]; then
        if command -v wslview >/dev/null 2>&1; then
            wslview "$CHART_PATH" >/dev/null 2>&1 || true
        elif command -v xdg-open >/dev/null 2>&1; then
            xdg-open "$CHART_PATH" >/dev/null 2>&1 || true
        else
            echo "(No GUI viewer found; open benchmarks/phase18_scalability.png directly.)"
        fi
    fi
else
    echo "Scalability chart missing — run 'make bench-phase18 && python3 scripts/plot_phase18.py'."
fi

echo ""
echo "=== Demo Complete! Outputs in output/: ==="
ls -lh output/demo_*.pgm
