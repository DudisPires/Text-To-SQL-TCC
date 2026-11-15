#!/usr/bin/env bash
# Reproduz as análises offline a partir dos run.json já gravados (sem GPU, sem gerar nada).
# Pré-requisitos: results/runs/<slug>/run.json, venv com requirements.txt e o recurso
# punkt_tab do nltk (ver README.md). Pode ser chamado de qualquer pasta.
set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SRC_DIR"

export HF_HUB_CACHE=../hf_cache
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=""
PY=../venv/bin/python

for step in analysis.reeval analysis.official_em analysis.legacy_extraction analysis.figures; do
    echo "=== python -m $step"
    "$PY" -m "$step"
done

echo "=== concluído: results/reeval/ e results/figures/"
