import json
import sys
from collections import Counter


def inspect_pipeline_errors(results_path):

    with open(results_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = data["results"]

    failures = [r for r in results if r.get("error")]

    print(f"\nModelo: {data['summary']['model']}")
    print(f"Total de pipeline_error: {len(failures)} de {len(results)} amostras\n")

    if not failures:
        print("Nenhum erro de pipeline encontrado.")
        return

    # Agrupa por tipo de mensagem de erro para identificar padrão comum
    # (mantém só a primeira linha/trecho inicial para agrupar variações da mesma causa)
    error_types = Counter()
    for r in failures:
        msg = r["error"].splitlines()[0][:80]
        error_types[msg] += 1

    print("--- Tipos de erro mais frequentes ---")
    for msg, count in error_types.most_common(10):
        print(f"({count}x) {msg}")

    print("\n--- Exemplos completos (até 10) ---")
    for r in failures[:10]:
        print(f"\nÍndice: {r.get('index', '?')}")
        print(f"Erro: {r['error']}")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "results/summary_all_models.json"
    inspect_pipeline_errors(path)