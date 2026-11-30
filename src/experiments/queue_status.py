"""
Status da fila, sem GPU: lê o manifesto e os resultados e imprime, por
entrada, fase, configuração, feitas/alvo, % concluído e horas acumuladas;
depois as horas por fase e o histórico de sessões (results/session_log.csv).

As horas somam o sample_time_s das amostras de cada faixa: numa
configuração que aparece em C1 (N=300) e C2 (N=500), as posições 1-300 da
permutação contam para C1 e 301-500 para C2.

Uso (a partir de src/):
    ../venv/bin/python -m experiments.queue_status
"""

import argparse
import csv
import json
import os
import sys

from experiments import paths, runner
from experiments.run_queue import load_manifest


def main(argv=None):

    parser = argparse.ArgumentParser(description="Status da fila de experimentos.")
    parser.add_argument("--manifest", default=paths.queue_manifest_path())
    parser.add_argument("--runs-root", default=paths.runs_root())
    parser.add_argument("--session-log", default=paths.session_log_path())
    args = parser.parse_args(argv)

    phases, entries = load_manifest(args.manifest)

    with open(runner.spider_paths()["dataset_path"], encoding="utf-8") as f:
        n_dev = len(json.load(f))

    previous_target = {}
    rows = []

    for phase in phases:
        for entry in [e for e in entries if e["phase"] == phase]:

            spec = entry["spec"]
            data = runner.load_run(runner.config_path(spec, runs_root=args.runs_root))
            order_seed = (data or {}).get("run_config", {}).get(
                "order_seed", int(os.environ.get("EVAL_ORDER_SEED", 42))
            )
            order = runner.question_order(n_dev, order_seed)

            start = previous_target.get(spec, 0)
            target = entry["n_target"]
            band = set(order[start:target])

            done = runner.count_done(data, order, target)
            hours = sum(
                r.get("sample_time_s") or 0
                for r in (data or {}).get("results", [])
                if r["index"] in band
            ) / 3600

            rows.append((phase, spec.slug, done, target, hours))
            previous_target[spec] = max(start, target)

    width = max(len(r[1]) for r in rows)
    print(f"{'fase':5} {'configuração':{width}} {'feitas/alvo':>12} {'%':>6} {'horas':>7}")
    for phase, slug, done, target, hours in rows:
        print(
            f"{phase:5} {slug:{width}} {f'{done}/{target}':>12} "
            f"{100 * done / target:>5.1f}% {hours:>7.2f}"
        )

    print(f"\n{'fase':5} {'entradas':>8} {'concluídas':>10} {'feitas/alvo':>14} {'%':>6} {'horas':>7}")
    for phase in phases:
        mine = [r for r in rows if r[0] == phase]
        done = sum(r[2] for r in mine)
        target = sum(r[3] for r in mine)
        complete = sum(1 for r in mine if r[2] >= r[3])
        hours = sum(r[4] for r in mine)
        print(
            f"{phase:5} {len(mine):>8} {complete:>10} {f'{done}/{target}':>14} "
            f"{100 * done / target:>5.1f}% {hours:>7.2f}"
        )
    print(f"{'total':5} {len(rows):>8} {sum(1 for r in rows if r[2] >= r[3]):>10} "
          f"{f'{sum(r[2] for r in rows)}/{sum(r[3] for r in rows)}':>14} "
          f"{100 * sum(r[2] for r in rows) / sum(r[3] for r in rows):>5.1f}% "
          f"{sum(r[4] for r in rows):>7.2f}")

    if os.path.exists(args.session_log):
        with open(args.session_log, newline="", encoding="utf-8") as f:
            sessions = list(csv.DictReader(f))
        wall_h = sum(float(s["elapsed_min"]) for s in sessions) / 60
        print(f"\nSessões: {len(sessions)}, {wall_h:.2f} h de relógio no total.")
        for s in sessions[-5:]:
            samples = sum(json.loads(s["samples_by_config"] or "{}").values())
            print(
                f"  {s['start']} -> {s['end']}  {float(s['elapsed_min']):6.1f} min  "
                f"{s['stop_reason']:24} {samples} amostras"
            )
    else:
        print(f"\nNenhuma sessão registrada ainda ({args.session_log}).")

    return 0


if __name__ == "__main__":
    sys.exit(main())
