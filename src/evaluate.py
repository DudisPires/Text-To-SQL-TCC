"""
Varredura modelos x k x estratégia, retomável e com orçamento de tempo.

Uso (a partir de src/):
    HF_HUB_CACHE=../hf_cache HF_HUB_OFFLINE=1 ../venv/bin/python evaluate.py [--force-resume]

Variáveis de ambiente: EVAL_MODELS, EVAL_SHOT_SETTINGS, EVAL_SHOT_SETTINGS_BY_MODEL,
EVAL_STRATEGIES, EVAL_N_SAMPLES (os N primeiros da permutação do dev),
EVAL_PROMPT_FORMAT, EVAL_MAX_PER_DB, EVAL_MIN_GEN_BUDGET, EVAL_ORDER_SEED,
EVAL_TIME_BUDGET_MIN, EVAL_RUNS_ROOT e EVAL_RESULTS_DIR (modo de
compatibilidade: layout plano antigo, com summary_all_runs.json e gráficos).

Para filas de experimentos em sessões curtas, use `python -m experiments.run_queue`.
"""

import argparse
import os
import sys

from pipeline import PROMPT_FORMAT
from spider_files.few_shot_examples import parse_max_per_db

from experiments import runner


SEED = 42


MODELS = [
    "microsoft/phi-2",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "Qwen/Qwen2.5-3B-Instruct"
]

# Permite rodar subconjuntos sem editar o arquivo, ex:
# EVAL_MODELS=Qwen/Qwen2.5-3B-Instruct EVAL_N_SAMPLES=10 python evaluate.py
if os.environ.get("EVAL_MODELS"):
    MODELS = os.environ["EVAL_MODELS"].split(",")


SHOT_SETTINGS = [0, 1, 3, 4, 6]

FEW_SHOT_STRATEGIES = [
    "random",
    "similarity"
]

if os.environ.get("EVAL_SHOT_SETTINGS"):
    SHOT_SETTINGS = [
        int(n) for n in os.environ["EVAL_SHOT_SETTINGS"].split(",")
    ]

if os.environ.get("EVAL_STRATEGIES"):
    FEW_SHOT_STRATEGIES = os.environ["EVAL_STRATEGIES"].split(",")


def parse_shot_settings_by_model(value):
    """
    "modelo=0,1,2;outro=0,3" -> {"modelo": [0, 1, 2], "outro": [0, 3]}
    """

    settings = {}

    for entry in value.split(";"):

        entry = entry.strip()

        if not entry:
            continue

        model, shots = entry.split("=")
        settings[model.strip()] = [int(n) for n in shots.split(",")]

    return settings


# Lista de k específica por modelo, ex:
# EVAL_SHOT_SETTINGS_BY_MODEL="microsoft/phi-2=0,1,2,3;Qwen/Qwen2.5-3B-Instruct=0,1,3,4,6,8,10"
# Modelos sem entrada usam SHOT_SETTINGS (padrão ou EVAL_SHOT_SETTINGS).
SHOT_SETTINGS_BY_MODEL = parse_shot_settings_by_model(
    os.environ.get("EVAL_SHOT_SETTINGS_BY_MODEL", "")
)


# Os N primeiros da permutação fixa do dev (EVAL_ORDER_SEED).
N_SAMPLES = int(os.environ.get("EVAL_N_SAMPLES", 5))

ORDER_SEED = int(os.environ.get("EVAL_ORDER_SEED", 42))

# Orçamento de tempo do processo, incluindo o carregamento dos modelos.
TIME_BUDGET_MIN = float(os.environ.get("EVAL_TIME_BUDGET_MIN", 110))

# Máximo de exemplos few-shot vindos do mesmo banco por pergunta.
MAX_PER_DB = parse_max_per_db(os.environ.get("EVAL_MAX_PER_DB"))

# Modo de compatibilidade: com EVAL_RESULTS_DIR explícito, usa o layout plano
# antigo (<dir>/<modelo>_<k>shot_<estratégia>.json). Sem ele, uma pasta por
# configuração em results/runs/ (ou EVAL_RUNS_ROOT).
RESULTS_DIR = os.environ.get("EVAL_RESULTS_DIR")


def specs_for(model_name):

    for n_shots in SHOT_SETTINGS_BY_MODEL.get(model_name, SHOT_SETTINGS):

        # Zero-shot não possui estratégia de seleção.
        strategies = ["none"] if n_shots == 0 else FEW_SHOT_STRATEGIES

        for strategy in strategies:
            yield runner.RunSpec(
                model=model_name,
                prompt_format=PROMPT_FORMAT,
                n_shots=n_shots,
                strategy=strategy,
                max_per_db=MAX_PER_DB,
            )


def main(argv=None):

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--force-resume",
        action="store_true",
        help="retoma mesmo se campos não essenciais do run_config (ex: git_commit) diferirem",
    )
    args = parser.parse_args(argv)

    controller = runner.StopController(TIME_BUDGET_MIN)
    controller.install_signals()

    git = runner.git_state()
    runner.report_git_state(git)

    p = runner.spider_paths()
    needs_few_shot = any(spec.n_shots > 0 for m in MODELS for spec in specs_for(m))

    print(
        f"Resultados em: {RESULTS_DIR or runner.paths.runs_root()} | "
        f"N={N_SAMPLES} (order_seed={ORDER_SEED}) | orçamento={TIME_BUDGET_MIN:g} min"
    )

    spider = None
    all_results = {}

    try:
        for model_name in MODELS:

            if not runner.load_model(model_name, controller):
                break

            print("\n" + "=" * 80)
            print(f"MODEL: {model_name}")
            print("=" * 80)

            if spider is None:
                spider = runner.build_spider(needs_few_shot, SEED)
                order = runner.question_order(len(spider.dataset.dataset), ORDER_SEED)

            spider.model_name = model_name

            for spec in specs_for(model_name):

                if controller.should_stop():
                    break

                run_config = runner.build_run_config(
                    spec,
                    N_SAMPLES,
                    seed=SEED,
                    order_seed=ORDER_SEED,
                    split=runner.split_name(p["dataset_path"]),
                    few_shot_split=runner.split_name(p["few_shot_source_path"]),
                    git=git,
                )
                path = runner.config_path(spec, results_dir=RESULTS_DIR)

                runner.run_configuration(
                    spider, spec, N_SAMPLES, run_config, path, order,
                    controller, force_resume=args.force_resume,
                )

                summary = runner.load_run(path)["summary"] if os.path.exists(path) else None
                if summary:
                    print(f"\nResumo {spec.slug}:")
                    print(summary)
                    all_results[os.path.splitext(os.path.basename(path))[0]] = summary

            runner.free_gpu_memory(model_name)

            if controller.should_stop():
                break

    except runner.ResumeRefused as e:
        print(f"\nERRO: {e}")
        return 2

    finally:
        controller.restore_signals()

    if RESULTS_DIR and all_results:
        from plot_results import generate_plots

        runner.save_json(os.path.join(RESULTS_DIR, "summary_all_runs.json"), all_results)
        generate_plots(RESULTS_DIR)

    stop = controller.reason or "concluida"
    print(f"\nAvaliação encerrada ({stop}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
