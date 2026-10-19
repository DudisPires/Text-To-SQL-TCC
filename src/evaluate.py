
import json
import os
import traceback
import gc
import torch
import transformers

from spider_files.spider_pipeline import SpiderPipeline
from model_loader import unload_model
from plot_results import generate_plots
from pipeline import GEN_CONFIG, PROMPT_FORMAT, print_generation_config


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


N_SAMPLES = int(os.environ.get("EVAL_N_SAMPLES", 5))


DATASET_PATH = "/home/eduardo-monteiro/faculdade/IC/Text-to-SQL-Projeto-de-IC-/data/datasets/archive/spider/dev.json"

TABLES_PATH = "/home/eduardo-monteiro/faculdade/IC/Text-to-SQL-Projeto-de-IC-/data/datasets/archive/spider/tables.json"

DATABASES_ROOT = "/home/eduardo-monteiro/faculdade/IC/Text-to-SQL-Projeto-de-IC-/data/datasets/archive/spider/database"

FEW_SHOT_SOURCE_PATH = "/home/eduardo-monteiro/faculdade/IC/Text-to-SQL-Projeto-de-IC-/data/datasets/archive/spider/train_spider.json"


RESULTS_DIR = os.environ.get(
    "EVAL_RESULTS_DIR",
    os.path.join(
        "results",
        f"fewshot_sweep_{N_SAMPLES}samples_{PROMPT_FORMAT}"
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
            seed=SEED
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


    for n_shots in SHOT_SETTINGS:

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
                "model": model_name,
                "split": split_name(DATASET_PATH),
                "few_shot_split": split_name(FEW_SHOT_SOURCE_PATH),
                "n_samples": N_SAMPLES,
                "transformers_version": transformers.__version__,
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

                    status = (
                        "OK"
                        if result.get(
                            "execution_match"
                        )
                        else "FAIL"
                    )

                    print(
                        f"[{i+1}/{N_SAMPLES}] "
                        f"{status} - "
                        f"{result.get('question', '')[:60]}"
                    )


                model_results.append(
                    result
                )


                n_exact_partial = sum(
                    1
                    for r in model_results
                    if r.get("exact_match")
                )

                n_exec_partial = sum(
                    1
                    for r in model_results
                    if r.get("execution_match")
                )

                n_done = len(
                    model_results
                )


                partial_summary = {

                    "model": model_name,

                    "n_shots": n_shots,

                    "few_shot_strategy": strategy,

                    "n_samples": n_done,

                    "n_samples_planned": N_SAMPLES,

                    "exact_match_accuracy":
                        n_exact_partial / n_done,

                    "execution_accuracy":
                        n_exec_partial / n_done,

                    "pipeline_errors": sum(
                        1 for r in model_results
                        if r.get("error")
                    ),

                }


                save_json(
                    result_path,
                    {
                        "run_config": run_config,
                        "summary": partial_summary,
                        "results": model_results
                    }
                )


            n_exact = sum(
                1
                for r in model_results
                if r.get("exact_match")
            )

            n_exec = sum(
                1
                for r in model_results
                if r.get("execution_match")
            )

            n_errors = sum(
                1
                for r in model_results
                if r.get("error")
            )


            summary = {

                "model": model_name,

                "n_shots": n_shots,

                "few_shot_strategy": strategy,

                "n_samples": N_SAMPLES,

                "exact_match_accuracy":
                    n_exact / N_SAMPLES,

                "execution_accuracy":
                    n_exec / N_SAMPLES,

                "pipeline_errors":
                    n_errors,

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
