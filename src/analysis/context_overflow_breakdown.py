"""
Diagnóstico das perguntas que viram "context_overflow" no Phi-2 com k=3 e
seleção por similaridade: quantos tokens cada bloco de exemplo ocupa
(schema, pergunta, SQL), de qual banco veio cada exemplo e quanto o schema
da pergunta avaliada ocupa.

Usa apenas tokenizer e config (sem GPU) e a mesma regra de overflow da
avaliação (pipeline.generation_budget, com EVAL_MIN_GEN_BUDGET).

Uso (a partir de src/):
    HF_HUB_CACHE=../hf_cache HF_HUB_OFFLINE=1 ../venv/bin/python -m analysis.context_overflow_breakdown

Saída: results/context_overflow_breakdown.csv (uma linha por pergunta e exemplo)
"""

import csv
import os
from collections import Counter

import numpy as np
from transformers import AutoConfig, AutoTokenizer

from analysis import context_budget_report as budget
from analysis.context_budget_report import pipeline


MODEL = "microsoft/phi-2"
K = 3
STRATEGY = "similarity"


def count(tokenizer, text):

    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def main():

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    limit = AutoConfig.from_pretrained(MODEL).max_position_embeddings

    spider = budget.SpiderPipeline(
        dataset_path=os.path.join(budget.SPIDER_DIR, "dev.json"),
        tables_path=os.path.join(budget.SPIDER_DIR, "tables.json"),
        databases_root=os.path.join(budget.SPIDER_DIR, "database"),
        model_name=None,
        few_shot_source_path=os.path.join(budget.SPIDER_DIR, "train_spider.json"),
        seed=budget.SEED,
    )

    rows = []
    n_questions = len(spider.dataset.dataset)

    for index in range(n_questions):

        parts = budget.build_parts(spider, index, K, STRATEGY)
        input_text = pipeline.build_model_input(tokenizer, parts)
        prompt_tokens = len(tokenizer(input_text)["input_ids"])

        if pipeline.generation_budget(prompt_tokens, limit) is not None:
            continue

        sample = spider.dataset.get_example(index)
        question = sample["question"]

        # Mesmos exemplos que build_parts usou, agora com o db_id de origem.
        examples = spider.few_shot_bank.sample_similar(question, K)

        target_schema_tokens = count(
            tokenizer, spider.dataset.schema_to_text(sample["db_id"])
        )

        for position, ex in enumerate(examples, start=1):
            sql = ex["sql"].strip().rstrip(";").strip() + ";"
            rows.append({
                "index": index,
                "db_id": sample["db_id"],
                "question": question,
                "prompt_tokens": prompt_tokens,
                "context_limit": limit,
                "budget": limit - prompt_tokens,
                "target_schema_tokens": target_schema_tokens,
                "example_position": position,
                "example_db_id": ex["db_id"],
                "example_schema_tokens": count(tokenizer, ex["schema"]),
                "example_question_tokens": count(tokenizer, ex["question"]),
                "example_sql_tokens": count(tokenizer, sql),
                "example_db_schema_tokens": count(
                    tokenizer, spider.dataset.schema_to_text(ex["db_id"])
                ),
            })

    path = os.path.join(budget.RESULTS_DIR, "context_overflow_breakdown.csv")
    os.makedirs(budget.RESULTS_DIR, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    overflow_indices = sorted({r["index"] for r in rows})
    per_question = {}
    for r in rows:
        q = per_question.setdefault(r["index"], {
            "prompt": r["prompt_tokens"],
            "target_schema": r["target_schema_tokens"],
            "ex_schema": 0, "ex_question": 0, "ex_sql": 0,
        })
        q["ex_schema"] += r["example_schema_tokens"]
        q["ex_question"] += r["example_question_tokens"]
        q["ex_sql"] += r["example_sql_tokens"]

    def mean(key):
        return float(np.mean([q[key] for q in per_question.values()]))

    print(f"\n=== {MODEL}, k={K}, {STRATEGY}: perguntas em context_overflow ===")
    print(
        f"Limite {limit}, orçamento mínimo {pipeline.MIN_GEN_BUDGET}: "
        f"{len(overflow_indices)}/{n_questions} perguntas "
        f"({100 * len(overflow_indices) / n_questions:.1f}%)"
    )
    print(f"Salvo: {path} ({len(rows)} linhas)\n")

    prompt_mean = mean("prompt")
    print("Tokens médios por pergunta em overflow:")
    for label, key in (
        ("prompt inteiro", "prompt"),
        ("schemas dos 3 exemplos", "ex_schema"),
        ("perguntas dos 3 exemplos", "ex_question"),
        ("SQLs dos 3 exemplos", "ex_sql"),
        ("schema da pergunta avaliada", "target_schema"),
    ):
        value = mean(key)
        print(f"  {label:30} {value:8.1f}  ({100 * value / prompt_mean:5.1f}% do prompt)")

    same_db = sum(1 for r in rows if r["example_db_id"] == r["db_id"])
    print(f"\nExemplos vindos do mesmo banco da pergunta avaliada: {same_db}/{len(rows)}")

    source_dbs = Counter(r["example_db_id"] for r in rows)
    schema_by_db = {r["example_db_id"]: r["example_db_schema_tokens"] for r in rows}
    print("\nBancos de origem dos exemplos mais frequentes:")
    print(f"  {'example_db_id':32} {'vezes':>5} {'tokens do schema':>16}")
    for db_id, n in source_dbs.most_common(10):
        print(f"  {db_id:32} {n:>5} {schema_by_db[db_id]:>16}")

    print("\nPrimeiras 3 perguntas em overflow (um exemplo por linha):")
    print(
        f"  {'idx':>4} {'db_id':22} {'prompt':>6} {'ex':>2} {'example_db_id':28} "
        f"{'schema':>6} {'perg.':>5} {'sql':>4}"
    )
    for r in [r for r in rows if r["index"] in overflow_indices[:3]]:
        print(
            f"  {r['index']:>4} {r['db_id']:22} {r['prompt_tokens']:>6} "
            f"{r['example_position']:>2} {r['example_db_id']:28} "
            f"{r['example_schema_tokens']:>6} {r['example_question_tokens']:>5} "
            f"{r['example_sql_tokens']:>4}"
        )


if __name__ == "__main__":
    main()
