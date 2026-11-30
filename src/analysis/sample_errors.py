"""
Amostras determinísticas de uma configuração e categoria (taxonomia v2), para
ilustrar erros no texto.

Uso (a partir de src/):
    ../venv/bin/python -m analysis.sample_errors --model qwen --format model_specific \
        --k 0 --strategy none --category wrong_result --n 8 --seed 1 [--md arquivo.md]

--model aceita o nome completo, o nome curto (Qwen2.5-3B) ou um trecho (qwen, phi, tinyllama).
--strategy: none (k=0), random/aleatoria ou similarity/similaridade.
--category: correct, wrong_result, sql_invalid, context_overflow, pipeline_error.
"""

import argparse
import json
import os
import random
import sys

from analysis import reeval

STRATEGY_ALIASES = {
    "none": "none", "nenhuma": "none",
    "random": "random", "aleatoria": "random", "aleatória": "random",
    "similarity": "similarity", "similaridade": "similarity",
}


def find_slug(model, fmt, k, strategy, runs_root=reeval.RUNS_ROOT):

    strategy = STRATEGY_ALIASES[strategy.lower()]
    candidates = []
    for slug in sorted(os.listdir(runs_root)):
        path = os.path.join(runs_root, slug, "run.json")
        if not os.path.exists(path):
            continue
        parts = slug.split("__")
        model_slug, f, kk, st = parts[0], parts[1], parts[2], parts[3]
        model_full = model_slug.replace("_", "/", 1)
        short = reeval.short_model(model_full)
        if model.lower() not in (model_full.lower(), short.lower()) and model.lower() not in model_slug.lower():
            continue
        if f == fmt and kk == f"k{k}" and st == strategy:
            candidates.append(slug)
    if len(candidates) != 1:
        raise SystemExit(f"configuração ambígua ou inexistente ({len(candidates)} encontradas): {candidates}")
    return candidates[0]


def collect(slug, category, n, seed, runs_root=reeval.RUNS_ROOT, out_dir=reeval.OUT_DIR):
    """Escolha determinística: ordena por índice original e sorteia com random.Random(seed)."""

    with open(os.path.join(out_dir, f"reeval_{slug}.json"), encoding="utf-8") as f:
        samples = {s["index"]: s for s in json.load(f)["results"]}
    with open(os.path.join(runs_root, slug, "run.json"), encoding="utf-8") as f:
        run = {int(r["index"]): r for r in json.load(f)["results"]}
    dev = reeval.load_dev()

    pool = sorted(i for i, s in samples.items() if s["category_v2"] == category)
    chosen = sorted(random.Random(seed).sample(pool, min(n, len(pool))))
    out = []
    for idx in chosen:
        s, r = samples[idx], run[idx]
        out.append({
            "index": idx,
            "db_id": dev[idx]["db_id"],
            "question": dev[idx]["question"],
            "gold_sql": dev[idx]["query"],
            "predicted_sql": r.get("predicted_sql"),
            "error": s["pred_error_v2"] or s.get("pipeline_error_v1"),
            "n_rows_gold": s["n_rows_gold"],
            "n_rows_pred": s["n_rows_pred"],
        })
    return out, len(pool)


def to_text(slug, category, items, pool):

    lines = [f"{slug} | categoria={category} | {len(items)} de {len(pool) if isinstance(pool, list) else pool}"]
    for it in items:
        lines += [
            "-" * 78,
            f"[{it['index']}] {it['db_id']}: {it['question']}",
            f"  gold : {it['gold_sql']}",
            f"  prev.: {it['predicted_sql']}",
            f"  erro : {it['error']}",
            f"  linhas gold={it['n_rows_gold']} prevista={it['n_rows_pred']}",
        ]
    return "\n".join(lines)


def to_markdown(slug, category, items, pool, seed):

    lines = [f"# Amostras: `{slug}`", "",
             f"Categoria **{category}**: {len(items)} de {pool} (seed={seed}).", ""]
    for it in items:
        lines += [
            f"## [{it['index']}] {it['db_id']}", "",
            f"**Pergunta:** {it['question']}", "",
            "**SQL de referência:**", "", "```sql", it["gold_sql"], "```", "",
            "**SQL prevista:**", "", "```sql", str(it["predicted_sql"]), "```", "",
            f"**Erro:** {it['error'] or '-'}  ",
            f"**Linhas:** referência={it['n_rows_gold']}, prevista={it['n_rows_pred']}", "",
        ]
    return "\n".join(lines)


def main(argv=None):

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--format", default="model_specific", choices=("legacy", "model_specific"))
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--strategy", default="none")
    ap.add_argument("--category", required=True, choices=reeval.ERROR_CATEGORIES)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--md", help="grava as amostras neste arquivo Markdown")
    args = ap.parse_args(argv)

    slug = find_slug(args.model, args.format, args.k, args.strategy)
    items, pool = collect(slug, args.category, args.n, args.seed)
    print(to_text(slug, args.category, items, pool))
    if args.md:
        with open(args.md, "w", encoding="utf-8") as f:
            f.write(to_markdown(slug, args.category, items, pool, args.seed) + "\n")
        print(f"\nMarkdown gravado em {args.md}", file=sys.stderr)


if __name__ == "__main__":
    main()
