"""
Compara duas condições de avaliação do mesmo modelo usando apenas as
perguntas que couberam no contexto em AMBAS (status != "context_overflow"),
para que a diferença de métricas não venha de conjuntos de perguntas
diferentes.

Uso:
    python -m analysis.compare_conditions DIR_A DIR_B
        pareia os arquivos de rodada com o mesmo nome (mesmo modelo, k e
        estratégia) nos dois diretórios;

    python -m analysis.compare_conditions RODADA_A.json RODADA_B.json
        compara duas rodadas específicas (ex: k=3 e k=6 do mesmo diretório).
"""

import json
import os
import sys


def load_run(path):

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    model = data.get("run_config", {}).get("model") or data["summary"]["model"]

    by_index = {}
    for position, r in enumerate(data["results"]):
        by_index[r.get("index", position)] = r

    return model, by_index


def fits(result):

    return result.get("status") != "context_overflow"


def rate(results, key):

    if not results:
        return float("nan")

    return sum(1 for r in results if r.get(key)) / len(results)


def compare(path_a, path_b):

    model_a, runs_a = load_run(path_a)
    model_b, runs_b = load_run(path_b)

    if model_a != model_b:
        raise ValueError(
            f"Modelos diferentes: {model_a} ({path_a}) x {model_b} ({path_b})"
        )

    shared = sorted(set(runs_a) & set(runs_b))

    for index in shared:
        if runs_a[index].get("question") != runs_b[index].get("question"):
            raise ValueError(f"Pergunta diferente no índice {index}")

    common = [index for index in shared if fits(runs_a[index]) and fits(runs_b[index])]

    a = [runs_a[index] for index in common]
    b = [runs_b[index] for index in common]

    return {
        "model": model_a,
        "n_a": len(runs_a),
        "n_b": len(runs_b),
        "n_common": len(common),
        "ex_a": rate(a, "execution_match"),
        "ex_b": rate(b, "execution_match"),
        "em_a": rate(a, "exact_match"),
        "em_b": rate(b, "exact_match"),
    }


def run_files(directory):

    return {
        name for name in os.listdir(directory)
        if name.endswith(".json") and name != "summary_all_runs.json"
    }


def pairs(path_a, path_b):

    if os.path.isfile(path_a) and os.path.isfile(path_b):
        return [(os.path.basename(path_a), path_a, path_b)]

    if os.path.isdir(path_a) and os.path.isdir(path_b):
        names = sorted(run_files(path_a) & run_files(path_b))
        if not names:
            raise ValueError("Nenhum arquivo de rodada em comum entre os diretórios.")
        return [
            (name, os.path.join(path_a, name), os.path.join(path_b, name))
            for name in names
        ]

    raise ValueError("Passe dois diretórios ou dois arquivos JSON.")


def main():

    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)

    path_a, path_b = sys.argv[1], sys.argv[2]

    print(f"A = {path_a}")
    print(f"B = {path_b}\n")
    print(
        f"{'rodada':52} {'N_A':>4} {'N_B':>4} {'N_comum':>7} "
        f"{'EX_A':>6} {'EX_B':>6} {'EM_A':>6} {'EM_B':>6}"
    )

    for name, file_a, file_b in pairs(path_a, path_b):
        c = compare(file_a, file_b)
        print(
            f"{name:52} {c['n_a']:>4} {c['n_b']:>4} {c['n_common']:>7} "
            f"{c['ex_a']:>6.3f} {c['ex_b']:>6.3f} "
            f"{c['em_a']:>6.3f} {c['em_b']:>6.3f}"
        )


if __name__ == "__main__":
    main()
