#!/usr/bin/env bash
# Executa todos os scripts de teste (não seguem o padrão pytest), sem GPU.
# Sai com código diferente de zero se algum falhar. Pode ser chamado de qualquer pasta.
set -uo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SRC_DIR"

export HF_HUB_CACHE=../hf_cache
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=""
PY=../venv/bin/python

failed=()
log="$(mktemp)"
for t in tests/test_*.py; do
    echo "=== $t"
    if "$PY" "$t" > "$log" 2>&1; then
        tail -n 1 "$log"
        echo "--- OK"
    else
        tail -n 20 "$log"
        echo "--- FALHOU"
        failed+=("$t")
    fi
done
rm -f "$log"

echo
if [ ${#failed[@]} -eq 0 ]; then
    echo "Todos os testes passaram."
    exit 0
fi
echo "Falharam (${#failed[@]}): ${failed[*]}"
exit 1
