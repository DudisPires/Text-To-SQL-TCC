import json
import sys


def analyze(results_path):

    with open(results_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = data["results"]

    categories = {
        "correct": [],
        "sql_invalid": [],       # erro de sintaxe/execução no SQL gerado
        "wrong_result": [],      # SQL válido, mas resultado diferente do gold
    }

    for r in results:
        if r.get("error"):
            # falha no próprio pipeline (não chegou a gerar/executar)
            categories.setdefault("pipeline_error", []).append(r)
            continue

        if r.get("execution_match"):
            categories["correct"].append(r)
        elif r.get("execution_error"):
            categories["sql_invalid"].append(r)
        else:
            categories["wrong_result"].append(r)

    total = len(results)

    print(f"\nModelo: {data['summary']['model']}")
    print(f"Total de amostras: {total}\n")

    for cat, items in categories.items():
        pct = 100 * len(items) / total if total else 0
        print(f"{cat}: {len(items)} ({pct:.1f}%)")

    print("\n--- Exemplos de SQL inválido (erro de execução) ---")
    for r in categories["sql_invalid"][:5]:
        print(f"\nPergunta: {r['question']}")
        print(f"Gerado:   {r['predicted_sql']}")
        print(f"Erro:     {r['execution_error']}")

    print("\n--- Exemplos de resultado errado (SQL rodou, resposta diferente) ---")
    for r in categories["wrong_result"][:5]:
        print(f"\nPergunta:  {r['question']}")
        print(f"Gerado:    {r['predicted_sql']}")
        print(f"Esperado:  {r['gold_sql']}")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "results/summary_all_models.json"
    analyze(path)
