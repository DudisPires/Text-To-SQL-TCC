"""
Executa a fila de experimentos de um manifesto (queue.json) em sessões
curtas, interrompíveis e retomáveis.

- Fases na ordem de prioridade do manifesto; dentro de uma fase, as
  entradas são agrupadas por modelo (cada modelo é carregado uma vez e a
  VRAM é liberada ao trocar de modelo).
- Pula o que já atingiu o N alvo; estende arquivos existentes.
- Respeita EVAL_TIME_BUDGET_MIN (padrão 110) e SIGINT/SIGTERM.
- Ao final, imprime o resumo e acrescenta uma linha a results/session_log.csv.

Uso (a partir de src/):
    HF_HUB_CACHE=../hf_cache HF_HUB_OFFLINE=1 ../venv/bin/python -m experiments.run_queue
"""

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timedelta

from experiments import paths, runner


SEED = 42

SESSION_LOG_FIELDS = [
    "start", "end", "elapsed_min", "stop_reason", "git_commit", "git_dirty",
    "samples_by_config",
]


def load_manifest(path):
    """
    Lê e valida o manifesto. Retorna (fases, entradas), com cada entrada
    acrescida de "spec" (RunSpec) e "n_target".
    """

    with open(path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    phases = manifest["phases"]
    if len(set(phases)) != len(phases):
        raise ValueError("Fases repetidas no manifesto.")

    entries = []
    seen = set()

    for i, raw in enumerate(manifest["entries"]):

        if raw["phase"] not in phases:
            raise ValueError(f"Entrada {i}: fase desconhecida {raw['phase']!r}")

        k = int(raw["k"])
        strategy = raw.get("strategy") or "none"

        if k == 0 and strategy != "none":
            raise ValueError(
                f"Entrada {i}: k=0 roda uma vez só por modelo e formato; "
                f"use strategy 'none' (recebido {strategy!r})."
            )

        spec = runner.RunSpec(
            model=raw["model"],
            prompt_format=raw["format"],
            n_shots=k,
            strategy=strategy,
            schema=raw.get("schema", "simple"),
            max_per_db=raw.get("max_per_db"),
        )

        key = (raw["phase"], spec)
        if key in seen:
            raise ValueError(f"Entrada {i}: configuração repetida na fase {raw['phase']}: {spec.slug}")
        seen.add(key)

        entries.append({"phase": raw["phase"], "spec": spec, "n_target": int(raw["n_target"])})

    return phases, entries


def entry_label(entry):

    return f"{entry['phase']}:{entry['spec'].slug}"


def classify(entries, runs_root, order):
    """(entrada, feitas) para cada entrada do manifesto."""

    status = []
    for entry in entries:
        data = runner.load_run(runner.config_path(entry["spec"], runs_root=runs_root))
        status.append((entry, runner.count_done(data, order, entry["n_target"])))
    return status


def append_session_log(path, row):

    os.makedirs(os.path.dirname(path), exist_ok=True)
    new_file = not os.path.exists(path)

    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SESSION_LOG_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def print_summary(status):

    complete = [e for e, done in status if done >= e["n_target"]]
    partial = [(e, done) for e, done in status if 0 < done < e["n_target"]]
    pending = [e for e, done in status if done == 0]

    print("\n" + "=" * 80)
    print(
        f"Resumo da fila: {len(complete)} concluídas, {len(partial)} parciais, "
        f"{len(pending)} pendentes (de {len(status)} entradas)"
    )
    for entry, done in partial:
        print(f"  parcial  {entry_label(entry)}: {done}/{entry['n_target']}")
    if pending:
        print(f"  próxima pendente: {entry_label(pending[0])}")


def main(argv=None):

    parser = argparse.ArgumentParser(description="Executa a fila de experimentos.")
    parser.add_argument("--manifest", default=paths.queue_manifest_path())
    parser.add_argument("--runs-root", default=paths.runs_root())
    parser.add_argument("--session-log", default=paths.session_log_path())
    parser.add_argument(
        "--force-resume",
        action="store_true",
        help="retoma mesmo se campos não essenciais do run_config (ex: git_commit) diferirem",
    )
    args = parser.parse_args(argv)

    # Início do processo (inclui imports), o mesmo marco do orçamento de tempo.
    started_at = datetime.now() - timedelta(seconds=runner.process_elapsed_s())

    budget_min = float(os.environ.get("EVAL_TIME_BUDGET_MIN", 110))
    order_seed = int(os.environ.get("EVAL_ORDER_SEED", 42))

    controller = runner.StopController(budget_min)
    controller.install_signals()

    print(f"Manifesto:   {args.manifest}")
    print(f"Resultados:  {args.runs_root}")
    print(f"Session log: {args.session_log}")
    print(f"Orçamento:   {budget_min:g} min (order_seed={order_seed})")

    git = runner.git_state()
    runner.report_git_state(git)

    phases, entries = load_manifest(args.manifest)

    p = runner.spider_paths()
    with open(p["dataset_path"], encoding="utf-8") as f:
        order = runner.question_order(len(json.load(f)), order_seed)

    samples_by_config = {}
    stop_reason = None
    spider = None
    loaded_model = None

    try:
        for phase in phases:

            if controller.should_stop():
                break

            pending = [
                (entry, done) for entry, done in classify(
                    [e for e in entries if e["phase"] == phase], args.runs_root, order
                )
                if done < entry["n_target"]
            ]

            if not pending:
                continue

            print(f"\n######## Fase {phase}: {len(pending)} configuração(ões) pendente(s)")

            # Agrupa por modelo, na ordem em que aparecem na fase.
            models = list(dict.fromkeys(entry["spec"].model for entry, _ in pending))

            for model_name in models:

                if controller.should_stop():
                    break

                if loaded_model != model_name:
                    if loaded_model is not None:
                        runner.free_gpu_memory(loaded_model)
                        loaded_model = None
                    if not runner.load_model(model_name, controller):
                        break
                    loaded_model = model_name

                if spider is None:
                    needs_few_shot = any(
                        e["spec"].n_shots > 0 for e, done in classify(entries, args.runs_root, order)
                        if done < e["n_target"]
                    )
                    spider = runner.build_spider(needs_few_shot, SEED)

                spider.model_name = model_name

                for entry, _ in pending:

                    spec = entry["spec"]
                    if spec.model != model_name:
                        continue
                    if controller.should_stop():
                        break

                    if spec.n_shots > 0 and spider.few_shot_bank is None:
                        raise RuntimeError("Banco few-shot ausente para uma entrada com k > 0.")

                    run_config = runner.build_run_config(
                        spec,
                        entry["n_target"],
                        seed=SEED,
                        order_seed=order_seed,
                        split=runner.split_name(p["dataset_path"]),
                        few_shot_split=runner.split_name(p["few_shot_source_path"]),
                        git=git,
                    )

                    outcome = runner.run_configuration(
                        spider,
                        spec,
                        entry["n_target"],
                        run_config,
                        runner.config_path(spec, runs_root=args.runs_root),
                        order,
                        controller,
                        force_resume=args.force_resume,
                    )

                    if outcome["done_now"]:
                        samples_by_config[spec.slug] = (
                            samples_by_config.get(spec.slug, 0) + outcome["done_now"]
                        )

        stop_reason = controller.reason or "concluida"

    except runner.ResumeRefused as e:
        print(f"\nERRO: {e}")
        stop_reason = "erro_retomada_recusada"

    finally:
        controller.restore_signals()

        if loaded_model is not None:
            runner.free_gpu_memory(loaded_model)

        ended_at = datetime.now()

        append_session_log(args.session_log, {
            "start": started_at.isoformat(timespec="seconds"),
            "end": ended_at.isoformat(timespec="seconds"),
            "elapsed_min": round((ended_at - started_at).total_seconds() / 60, 2),
            "stop_reason": stop_reason or "interrompida",
            "git_commit": git.commit,
            "git_dirty": git.dirty,
            "samples_by_config": json.dumps(samples_by_config, ensure_ascii=False),
        })

    print_summary(classify(entries, args.runs_root, order))
    print(f"\nSessão encerrada: {stop_reason}. Registro em {args.session_log}")

    return 0 if stop_reason != "erro_retomada_recusada" else 2


if __name__ == "__main__":
    sys.exit(main())
