
import json
import os
import subprocess
import traceback
import gc
import torch
import transformers

from spider_files.spider_pipeline import SpiderPipeline
from model_loader import unload_model
from plot_results import generate_plots
from pipeline import (
    GEN_CONFIG,
    MIN_GEN_BUDGET,
    PROMPT_FORMAT,
    print_generation_config,
)
from metrics import summarize_results
from spider_files.few_shot_examples import parse_max_per_db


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


N_SAMPLES = int(os.environ.get("EVAL_N_SAMPLES", 5))


# Máximo de exemplos few-shot vindos do mesmo banco por pergunta.
MAX_PER_DB = parse_max_per_db(os.environ.get("EVAL_MAX_PER_DB"))


DATASET_PATH = "/home/eduardo-monteiro/faculdade/IC/Text-to-SQL-Projeto-de-IC-/data/datasets/archive/spider/dev.json"

TABLES_PATH = "/home/eduardo-monteiro/faculdade/IC/Text-to-SQL-Projeto-de-IC-/data/datasets/archive/spider/tables.json"

DATABASES_ROOT = "/home/eduardo-monteiro/faculdade/IC/Text-to-SQL-Projeto-de-IC-/data/datasets/archive/spider/database"

FEW_SHOT_SOURCE_PATH = "/home/eduardo-monteiro/faculdade/IC/Text-to-SQL-Projeto-de-IC-/data/datasets/archive/spider/train_spider.json"


RESULTS_DIR = os.environ.get(
    "EVAL_RESULTS_DIR",
    os.path.join(
        "results",
        f"fewshot_sweep_{N_SAMPLES}samples_{PROMPT_FORMAT}"
        + (f"_maxdb{MAX_PER_DB}" if MAX_PER_DB is not None else "")
    )
)

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)


def save_json(path, data):
    """
    Grava em arquivo temporário e só então renomeia.
    """

    tmp_path = path + ".tmp"

    with open(
        tmp_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2
        )

    os.replace(
        tmp_path,
        path
    )


def free_gpu_memory(model_name):

    try:

        unload_model(model_name)

    except Exception:

        print(
            f"Aviso: falha ao descarregar "
            f"{model_name}."
        )

        print(
            traceback.format_exc()
        )

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()


def git_state():
    """
    (hash do commit atual, git_dirty). git_dirty é True se houver mudança em
    arquivo versionado ou arquivo não versionado dentro de src/ -- results/,
    hf_cache/ e data/datasets/ ficam de fora. (None, None) se o git não
    estiver disponível.
    """

    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def git(*args):
        return subprocess.run(
            ["git", "-C", repo_dir, *args],
            capture_output=True, text=True, check=True
        ).stdout

    try:
        commit = git("rev-parse", "HEAD").strip()
        tracked_changes = git("status", "--porcelain", "--untracked-files=no").strip()
        untracked_src = git(
            "ls-files", "--others", "--exclude-standard", "--", "src"
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None, None

    return commit, bool(tracked_changes or untracked_src)


GIT_COMMIT, GIT_DIRTY = git_state()

if GIT_DIRTY:
    print(
        f"AVISO: git_dirty=True -- há alterações não commitadas; "
        f"o commit {GIT_COMMIT} não representa todo o código desta rodada."
    )


def split_name(path):

    return os.path.splitext(
        os.path.basename(path)
    )[0]


# Seed global (random, numpy, torch) definida uma única vez, antes de
# carregar qualquer modelo.
transformers.set_seed(SEED)


all_results = {}

previous_model = None


for model_name in MODELS:

    if previous_model is not None:

        free_gpu_memory(
            previous_model
        )

    previous_model = model_name

    print(
        "\n" + "=" * 80
    )

    print(
        f"MODEL: {model_name}"
    )

    print(
        "=" * 80
    )

    try:

        pipeline = SpiderPipeline(
            dataset_path=DATASET_PATH,
            tables_path=TABLES_PATH,
            databases_root=DATABASES_ROOT,
            model_name=model_name,
            few_shot_source_path=FEW_SHOT_SOURCE_PATH,
            seed=SEED,
            max_per_db=MAX_PER_DB
        )

        print_generation_config(model_name)

    except Exception:

        print(
            f"ERRO ao carregar {model_name}, "
            f"pulando este modelo."
        )

        print(
            traceback.format_exc()
        )

        continue


    for n_shots in SHOT_SETTINGS_BY_MODEL.get(model_name, SHOT_SETTINGS):

        # Zero-shot não possui estratégia de seleção.
        if n_shots == 0:

            strategies = ["none"]

        else:

            strategies = FEW_SHOT_STRATEGIES


        for strategy in strategies:

            run_id = (
                f"{model_name.replace('/', '_')}_"
                f"{n_shots}shot_"
                f"{strategy}"
            )

            result_path = os.path.join(
                RESULTS_DIR,
                f"{run_id}.json"
            )

            print(
                f"\n--- {model_name} | "
                f"{n_shots}-shot | "
                f"strategy={strategy} ---"
            )


            run_config = {
                "seed": SEED,
                "gen_config": GEN_CONFIG,
                "prompt_format": PROMPT_FORMAT,
                "min_gen_budget": MIN_GEN_BUDGET,
                "max_per_db": MAX_PER_DB,
                "model": model_name,
                "split": split_name(DATASET_PATH),
                "few_shot_split": split_name(FEW_SHOT_SOURCE_PATH),
                "n_samples": N_SAMPLES,
                "transformers_version": transformers.__version__,
                "git_commit": GIT_COMMIT,
                "git_dirty": GIT_DIRTY,
            }


            model_results = []


            for i in range(N_SAMPLES):

                try:

                    result = pipeline.evaluate_sample(
                        i,
                        n_shots=n_shots,
                        few_shot_strategy=(
                            "random"
                            if strategy == "none"
                            else strategy
                        )
                    )

                except Exception as e:

                    result = {
                        "index": i,
                        "status": "pipeline_error",
                        "error": str(e),
                        "error_type": type(e).__name__,
                        "traceback": traceback.format_exc(),
                    }

                    print(
                        f"[{i+1}/{N_SAMPLES}] "
                        f"ERRO "
                        f"({type(e).__name__}): "
                        f"{str(e)[:120]}"
                    )

                else:

                    if result["status"] == "context_overflow":
                        status = (
                            f"OVERFLOW ({result['prompt_tokens']}"
                            f"/{result['context_limit']} tokens)"
                        )
                    elif result.get("execution_match"):
                        status = "OK"
                    else:
                        status = "FAIL"

                    print(
                        f"[{i+1}/{N_SAMPLES}] "
                        f"{status} - "
                        f"{result.get('question', '')[:60]}"
                    )


                model_results.append(
                    result
                )


                partial_summary = {
                    "model": model_name,
                    "n_shots": n_shots,
                    "few_shot_strategy": strategy,
                    "n_samples_planned": N_SAMPLES,
                    **summarize_results(model_results),
                }


                save_json(
                    result_path,
                    {
                        "run_config": run_config,
                        "summary": partial_summary,
                        "results": model_results
                    }
                )


            # Métricas sobre todas as amostras (overflow conta como falha)
            # e só sobre as que couberam no contexto (*_fit, com n_fit).
            summary = {
                "model": model_name,
                "n_shots": n_shots,
                "few_shot_strategy": strategy,
                **summarize_results(model_results),
            }


            print(
                f"\nResumo {model_name} "
                f"(n_shots={n_shots}, "
                f"strategy={strategy}):"
            )

            print(
                summary
            )


            save_json(
                result_path,
                {
                    "run_config": run_config,
                    "summary": summary,
                    "results": model_results
                }
            )


            all_results[run_id] = summary

    free_gpu_memory(model_name)


save_json(
    os.path.join(
        RESULTS_DIR,
        "summary_all_runs.json"
    ),
    all_results
)


print(
    "\nAvaliação completa. "
    f"Resultados salvos em {RESULTS_DIR}/"
)


generate_plots(RESULTS_DIR)
