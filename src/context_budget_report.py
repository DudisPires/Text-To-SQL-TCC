"""
Mede quanto do limite de contexto de cada modelo o prompt "model_specific"
ocupa no Spider dev inteiro, para cada k e estratégia few-shot.

Usa apenas tokenizers e configs (nenhum modelo de geração é carregado). O
FewShotExampleBank carrega o modelo de embeddings na CPU para a seleção por
similaridade, como na avaliação.

Uso (respeita HF_HUB_OFFLINE e HF_HUB_CACHE), a partir de src/:
    HF_HUB_CACHE=../hf_cache HF_HUB_OFFLINE=1 ../venv/bin/python context_budget_report.py

Respeita EVAL_MAX_PER_DB (diversidade por banco na seleção few-shot).

Saídas:
    results/context_budget.csv        -- uma linha por modelo, k e estratégia
    results/context_budget_by_db.csv  -- Phi-2, k=3, por banco (db_id)

Modo de comparação da restrição max_per_db (desligada x 1), para Phi-2 e
TinyLlama, k = 1, 2, 3, 4, 6, nas duas estratégias:
    ../venv/bin/python context_budget_report.py --compare-maxdb
    -> results/context_budget_maxdb.csv
"""

import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np

# O formato é lido de EVAL_PROMPT_FORMAT na importação de pipeline.py.
os.environ["EVAL_PROMPT_FORMAT"] = "model_specific"

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)

from transformers import AutoConfig, AutoTokenizer

import pipeline
from spider_files.spider_pipeline import SpiderPipeline
from spider_files.few_shot_examples import parse_max_per_db

assert pipeline.PROMPT_FORMAT == "model_specific", pipeline.PROMPT_FORMAT


REPO_DIR = os.path.dirname(SRC_DIR)

SPIDER_DIR = os.path.join(REPO_DIR, "data", "datasets", "archive", "spider")

RESULTS_DIR = os.path.join(REPO_DIR, "results")

MODELS = [
    "microsoft/phi-2",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "Qwen/Qwen2.5-3B-Instruct",
]

SHOT_SETTINGS = [0, 1, 3, 4, 6]

FEW_SHOT_STRATEGIES = ["random", "similarity"]

SEED = 42

# Orçamento mínimo de tokens que precisa sobrar para a geração.
MIN_GENERATION_BUDGET = 128

BY_DB_MODEL = "microsoft/phi-2"
BY_DB_K = 3

COMPARE_MODELS = [
    "microsoft/phi-2",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
]
COMPARE_SHOT_SETTINGS = [1, 2, 3, 4, 6]
COMPARE_MAX_PER_DB = [None, 1]


def build_parts(spider, index, n_shots, strategy):
    """
    Mesma seleção de exemplos e montagem de conteúdo de
    SpiderPipeline.evaluate_sample, sem a geração.
    """

    sample = spider.dataset.get_example(index)
    question = sample["question"]
    schema = spider.dataset.schema_to_text(sample["db_id"])

    examples = None

    if n_shots > 0:
        if strategy == "random":
            examples = spider.few_shot_bank.sample(n_shots, index, question)
        elif strategy == "similarity":
            examples = spider.few_shot_bank.sample_similar(question, n_shots)
        else:
            raise ValueError(f"Estratégia few-shot desconhecida: {strategy}")

    return spider.prompt_builder.build_parts(question, schema, examples=examples)


def combinations():

    for k in SHOT_SETTINGS:
        for strategy in (["none"] if k == 0 else FEW_SHOT_STRATEGIES):
            yield k, strategy


def pct(mask):

    return 100.0 * float(np.mean(mask))


def build_spider(max_per_db):

    return SpiderPipeline(
        dataset_path=os.path.join(SPIDER_DIR, "dev.json"),
        tables_path=os.path.join(SPIDER_DIR, "tables.json"),
        databases_root=os.path.join(SPIDER_DIR, "database"),
        model_name=None,
        few_shot_source_path=os.path.join(SPIDER_DIR, "train_spider.json"),
        seed=SEED,
        max_per_db=max_per_db,
    )


def prompt_token_counts(spider, tokenizer, k, strategy):
    """
    Tokens do prompt final (mesmo texto e tokenização de generate_sql) de
    cada pergunta do dev.
    """

    texts = [
        pipeline.build_model_input(
            tokenizer, build_parts(spider, i, k, strategy)
        )
        for i in range(len(spider.dataset.dataset))
    ]

    return np.array([len(ids) for ids in tokenizer(texts)["input_ids"]])


def compare_max_per_db():

    spider = build_spider(max_per_db=None)

    tokenizers = {m: AutoTokenizer.from_pretrained(m) for m in COMPARE_MODELS}
    limits = {
        m: AutoConfig.from_pretrained(m).max_position_embeddings
        for m in COMPARE_MODELS
    }

    rows = []

    for model_name in COMPARE_MODELS:
        for k in COMPARE_SHOT_SETTINGS:
            for strategy in FEW_SHOT_STRATEGIES:

                row = {"model": model_name, "k": k, "strategy": strategy}

                for max_per_db in COMPARE_MAX_PER_DB:

                    # Mesmo banco de exemplos (e embeddings); só a restrição muda.
                    spider.few_shot_bank.max_per_db = max_per_db
                    print(f"{model_name} k={k} {strategy} max_per_db={max_per_db}")

                    n_tokens = prompt_token_counts(
                        spider, tokenizers[model_name], k, strategy
                    )
                    overflow = [
                        pipeline.generation_budget(int(n), limits[model_name]) is None
                        for n in n_tokens
                    ]

                    tag = "off" if max_per_db is None else f"maxdb{max_per_db}"
                    row[f"mean_{tag}"] = round(float(n_tokens.mean()), 1)
                    row[f"p95_{tag}"] = round(float(np.percentile(n_tokens, 95)), 1)
                    row[f"pct_overflow_{tag}"] = round(pct(overflow), 2)

                rows.append(row)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "context_budget_maxdb.csv")

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Salvo: {path}")

    print(
        f"\n=== max_per_db desligado x 1 (overflow = orçamento < "
        f"{pipeline.MIN_GEN_BUDGET}) ==="
    )
    print(
        f"{'modelo':36} {'k':>2} {'estratégia':11} "
        f"{'média off':>9} {'média 1':>8} {'p95 off':>8} {'p95 1':>7} "
        f"{'%ovf off':>8} {'%ovf 1':>7}"
    )
    for r in rows:
        print(
            f"{r['model']:36} {r['k']:>2} {r['strategy']:11} "
            f"{r['mean_off']:>9} {r['mean_maxdb1']:>8} "
            f"{r['p95_off']:>8} {r['p95_maxdb1']:>7} "
            f"{r['pct_overflow_off']:>8} {r['pct_overflow_maxdb1']:>7}"
        )


def main():

    limits = {}
    tokenizers = {}

    print("Limite de contexto (config.max_position_embeddings):")
    for model_name in MODELS:
        limits[model_name] = AutoConfig.from_pretrained(model_name).max_position_embeddings
        tokenizers[model_name] = AutoTokenizer.from_pretrained(model_name)
        print(f"  {model_name}: {limits[model_name]}")

    spider = build_spider(
        max_per_db=parse_max_per_db(os.environ.get("EVAL_MAX_PER_DB"))
    )

    n_questions = len(spider.dataset.dataset)
    db_ids = [spider.dataset.get_example(i)["db_id"] for i in range(n_questions)]

    # O conteúdo do prompt não depende do modelo: monta uma vez por (k, estratégia).
    parts_by_combo = {}
    for k, strategy in combinations():
        print(f"Montando prompts: k={k}, strategy={strategy}")
        parts_by_combo[(k, strategy)] = [
            build_parts(spider, i, k, strategy) for i in range(n_questions)
        ]

    summary_rows = []
    tokens_by_db_model = {}

    for model_name in MODELS:

        tokenizer = tokenizers[model_name]
        limit = limits[model_name]

        for (k, strategy), parts_list in parts_by_combo.items():

            # Mesmo texto final e mesma tokenização usados em generate_sql.
            texts = [
                pipeline.build_model_input(tokenizer, parts)
                for parts in parts_list
            ]
            n_tokens = np.array(
                [len(ids) for ids in tokenizer(texts)["input_ids"]]
            )

            summary_rows.append({
                "model": model_name,
                "max_position_embeddings": limit,
                "k": k,
                "strategy": strategy,
                "n_questions": n_questions,
                "mean_tokens": round(float(n_tokens.mean()), 1),
                "median_tokens": float(np.median(n_tokens)),
                "p95_tokens": round(float(np.percentile(n_tokens, 95)), 1),
                "max_tokens": int(n_tokens.max()),
                "pct_budget_lt_128": round(
                    pct(limit - n_tokens < MIN_GENERATION_BUDGET), 2
                ),
                "pct_over_limit": round(pct(n_tokens > limit), 2),
            })

            if model_name == BY_DB_MODEL and k == BY_DB_K:
                tokens_by_db_model[strategy] = n_tokens

    by_db_rows = []
    tokenizer = tokenizers[BY_DB_MODEL]
    limit = limits[BY_DB_MODEL]

    for strategy, n_tokens in tokens_by_db_model.items():

        per_db = defaultdict(list)
        for db_id, n in zip(db_ids, n_tokens):
            per_db[db_id].append(int(n))

        rows = []
        for db_id, values in per_db.items():
            values = np.array(values)
            schema_tokens = len(tokenizer(
                spider.dataset.schema_to_text(db_id),
                add_special_tokens=False
            )["input_ids"])
            rows.append({
                "model": BY_DB_MODEL,
                "k": BY_DB_K,
                "strategy": strategy,
                "db_id": db_id,
                "n_questions": len(values),
                "n_over_limit": int((values > limit).sum()),
                "n_budget_lt_128": int(
                    (limit - values < MIN_GENERATION_BUDGET).sum()
                ),
                "schema_tokens": schema_tokens,
                "mean_prompt_tokens": round(float(values.mean()), 1),
                "max_prompt_tokens": int(values.max()),
            })

        rows.sort(key=lambda r: (
            -r["n_over_limit"], -r["n_budget_lt_128"], -r["schema_tokens"]
        ))
        by_db_rows.extend(rows)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    for filename, rows in (
        ("context_budget.csv", summary_rows),
        ("context_budget_by_db.csv", by_db_rows),
    ):
        path = os.path.join(RESULTS_DIR, filename)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Salvo: {path}")

    print("\n=== Orçamento de contexto (prompt model_specific, dev inteiro) ===")
    print(
        f"{'modelo':36} {'limite':>6} {'k':>2} {'estratégia':11} "
        f"{'média':>7} {'mediana':>7} {'p95':>7} {'máx':>6} "
        f"{'%<128':>7} {'%>lim':>7}"
    )
    for r in summary_rows:
        print(
            f"{r['model']:36} {r['max_position_embeddings']:>6} {r['k']:>2} "
            f"{r['strategy']:11} {r['mean_tokens']:>7} {r['median_tokens']:>7} "
            f"{r['p95_tokens']:>7} {r['max_tokens']:>6} "
            f"{r['pct_budget_lt_128']:>7} {r['pct_over_limit']:>7}"
        )

    print(f"\n=== {BY_DB_MODEL}, k={BY_DB_K}: bancos com mais perguntas acima do limite ({limit}) ===")
    print(
        f"{'estratégia':11} {'db_id':28} {'perg.':>5} {'>lim':>5} {'<128':>5} "
        f"{'schema':>6} {'média':>7} {'máx':>6}"
    )
    for strategy in tokens_by_db_model:
        rows = [r for r in by_db_rows if r["strategy"] == strategy][:10]
        for r in rows:
            print(
                f"{strategy:11} {r['db_id']:28} {r['n_questions']:>5} "
                f"{r['n_over_limit']:>5} {r['n_budget_lt_128']:>5} "
                f"{r['schema_tokens']:>6} {r['mean_prompt_tokens']:>7} "
                f"{r['max_prompt_tokens']:>6}"
            )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--compare-maxdb",
        action="store_true",
        help="compara max_per_db desligado x 1 (Phi-2 e TinyLlama)",
    )

    if parser.parse_args().compare_maxdb:
        compare_max_per_db()
    else:
        main()
