"""
Exact Set Match oficial do Spider (etype "match") por amostra, reaproveitando
evaluation.py/process_sql.py do repositório oficial (taoyds/spider), que já
estão em data/datasets/spider/ (clone git; commit e licença no manifesto).

- gold: campo "query" do dev.json; previsão: predicted_sql gravado, sem ";" final;
- mesmo fluxo de evaluation.evaluate(): get_sql -> build_valid_col_units ->
  rebuild_sql_val -> rebuild_sql_col (kmap do tables.json) -> eval_exact_match;
- qualquer exceção ao interpretar a previsão = "não casou" (contada como
  não interpretada); overflow e pipeline_error sem SQL = não casou (não contam
  como não interpretadas);
- nível de dificuldade por pergunta (eval_hardness da gold).

Saídas (results/reeval/): em_oficial.json, em_oficial_sanidade.json,
em_oficial_por_nivel.csv, em_oficial_exemplos_qwen.md; ao fim, reescreve
resumo*.csv com as colunas EM_oficial e n_nao_interpretadas.

Uso (a partir de src/):
    HF_HUB_CACHE=../hf_cache HF_HUB_OFFLINE=1 ../venv/bin/python -m analysis.official_em
"""

import contextlib
import copy
import io
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict

from analysis import reeval

SPIDER_REPO = os.path.join(reeval.REPO_ROOT, "data", "datasets", "spider")
TABLES_PATH = os.path.join(reeval.SPIDER_DIR, "tables.json")
OUT_PATH = os.path.join(reeval.OUT_DIR, "em_oficial.json")
LEVELS = ("easy", "medium", "hard", "extra")


def import_official():
    """Importa evaluation/process_sql do clone oficial (pasta fora de src/)."""

    if SPIDER_REPO not in sys.path:
        sys.path.insert(0, SPIDER_REPO)
    import evaluation  # noqa: WPS433
    import process_sql  # noqa: WPS433
    return evaluation, process_sql


def official_source():

    def git(*args):
        try:
            return subprocess.run(["git", "-C", SPIDER_REPO, *args], capture_output=True,
                                  text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    return {
        "caminho": os.path.relpath(SPIDER_REPO, reeval.REPO_ROOT),
        "origem": git("remote", "get-url", "origin"),
        "commit": git("rev-parse", "HEAD"),
        "data_commit": git("log", "-1", "--format=%cI"),
        "licenca": "Apache-2.0 (arquivo LICENSE do repositório)",
    }


class OfficialMatcher:

    def __init__(self, databases_root=reeval.DATABASES_ROOT, tables_path=TABLES_PATH):
        self.ev, self.ps = import_official()
        with open(tables_path, encoding="utf-8") as f:
            tables = json.load(f)
        self.kmaps = {t["db_id"]: self.ev.build_foreign_key_map(t) for t in tables}
        self.databases_root = databases_root
        self._schemas = {}
        self._gold_cache = {}

    def schema(self, db_id):
        if db_id not in self._schemas:
            self._schemas[db_id] = self.ps.Schema(self.ps.get_schema(reeval.db_path(db_id, self.databases_root)))
        return self._schemas[db_id]

    def parse(self, db_id, sql):
        """SQL -> estrutura reconstruída (valores e colunas), como em evaluate()."""

        schema = self.schema(db_id)
        parsed = self.ps.get_sql(schema, sql)
        valid = self.ev.build_valid_col_units(parsed["from"]["table_units"], schema)
        parsed = self.ev.rebuild_sql_val(parsed)
        return self.ev.rebuild_sql_col(valid, parsed, self.kmaps[db_id])

    def gold(self, db_id, gold_sql):
        """(estrutura reconstruída, dificuldade), em cache; devolve cópia profunda."""

        key = (db_id, gold_sql)
        if key not in self._gold_cache:
            raw = self.ps.get_sql(self.schema(db_id), gold_sql)
            hardness = self.ev.Evaluator().eval_hardness(raw)
            self._gold_cache[key] = (self.parse(db_id, gold_sql), hardness)
        g, h = self._gold_cache[key]
        return copy.deepcopy(g), h

    def match(self, db_id, pred_sql, gold_sql):
        """(casou, interpretada)."""

        g_sql, _ = self.gold(db_id, gold_sql)
        pred = strip_semicolon(pred_sql)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                p_sql = self.parse(db_id, pred)
        except Exception:  # noqa: BLE001 -- falha do analisador = não casou
            return False, False
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                score = self.ev.Evaluator().eval_exact_match(p_sql, g_sql)
        except Exception:  # noqa: BLE001
            return False, False
        return bool(score), True


def strip_semicolon(sql):

    return (sql or "").strip().rstrip(";").strip()


def sanity(matcher, dev):
    """Gold contra ela mesma nas 1034 perguntas."""

    failures = []
    hardness = {}
    for i, ex in enumerate(dev):
        try:
            _, h = matcher.gold(ex["db_id"], ex["query"])
            hardness[i] = h
        except Exception as e:  # noqa: BLE001
            failures.append({"index": i, "db_id": ex["db_id"], "query": ex["query"],
                             "motivo": f"gold não interpretada: {type(e).__name__}: {e}"})
            continue
        ok, parsed = matcher.match(ex["db_id"], ex["query"], ex["query"])
        if not ok:
            failures.append({"index": i, "db_id": ex["db_id"], "query": ex["query"],
                             "motivo": "não casou consigo mesma" if parsed else "previsão (=gold) não interpretada"})
    return failures, hardness


def main(log=print):

    dev = reeval.load_dev()
    matcher = OfficialMatcher()

    failures, hardness = sanity(matcher, dev)
    n_ok = len(dev) - len(failures)
    log(f"SANIDADE gold x gold: {n_ok}/{len(dev)} = {100 * n_ok / len(dev):.2f}%")
    for f in failures:
        log(f"  falha idx {f['index']} ({f['db_id']}): {f['motivo']} | {f['query']}")
    with open(os.path.join(reeval.OUT_DIR, "em_oficial_sanidade.json"), "w", encoding="utf-8") as fh:
        json.dump({"n": len(dev), "n_ok": n_ok, "falhas": failures,
                   "fonte": official_source()}, fh, ensure_ascii=False, indent=2)
    if failures:
        log("Sanidade falhou: parando (o EM oficial não é calculado).")
        return None

    runs_out = {}
    for path in sorted(os.listdir(reeval.RUNS_ROOT)):
        run_path = os.path.join(reeval.RUNS_ROOT, path, "run.json")
        if not os.path.exists(run_path):
            continue
        with open(run_path, encoding="utf-8") as f:
            data = json.load(f)
        per_index = {}
        n_unparsed = 0
        for r in data["results"]:
            idx = int(r["index"])
            ex = dev[idx]
            pred = r.get("predicted_sql")
            if pred is None or r.get("status") == "context_overflow":
                per_index[idx] = {"em_oficial": False, "interpretada": None}
                continue
            ok, parsed = matcher.match(ex["db_id"], pred, ex["query"])
            n_unparsed += not parsed
            per_index[idx] = {"em_oficial": ok, "interpretada": parsed}
        runs_out[path] = per_index
        n = len(per_index)
        log(f"  {path}: EM oficial = {sum(v['em_oficial'] for v in per_index.values()) / n:.4f} "
            f"| não interpretadas = {n_unparsed}")

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({"fonte": official_source(), "hardness": hardness, "runs": runs_out}, f, indent=1)

    by_level_rows = per_level(runs_out, hardness)
    reeval.write_csv(
        os.path.join(reeval.OUT_DIR, "em_oficial_por_nivel.csv"), by_level_rows,
        ["modelo", "nivel", "n", "EX_v2", "EM_oficial", "EM_v1", "EM_v2"],
    )
    for row in by_level_rows:
        log(f"  {row['modelo']:<15} {row['nivel']:<7} n={row['n']:>4} EX={row['EX_v2']:.3f} "
            f"EM_of={row['EM_oficial']:.3f} EM_v1={row['EM_v1']:.3f} EM_v2={row['EM_v2']:.3f}")

    write_qwen_examples(dev, runs_out)

    # Reescreve os resumos com EM_oficial e n_nao_interpretadas.
    reeval.write_summaries(reeval.load_reeval_runs(), reeval.question_order(len(dev)))
    log("resumo.csv, resumo_500.csv e resumo_300.csv atualizados com EM_oficial.")
    return runs_out


def per_level(runs_out, hardness):
    """EX e EM oficial por nível nas configurações k=0 model_specific (1034)."""

    rows = []
    for meta, samples in reeval.load_reeval_runs():
        if meta["format"] != "model_specific" or meta["k"] != 0:
            continue
        official = runs_out[meta["slug"]]
        groups = defaultdict(list)
        for s in samples:
            groups[hardness[s["index"]]].append(s)
            groups["todas"].append(s)
        for level in (*LEVELS, "todas"):
            items = groups[level]
            valid = [s for s in items if not s["gold_error"]]
            rows.append({
                "modelo": meta["model_short"], "nivel": level, "n": len(items),
                "EX_v2": sum(s["execution_match_v2"] for s in valid) / len(valid),
                "EM_oficial": sum(official[s["index"]]["em_oficial"] for s in items) / len(items),
                "EM_v1": sum(s["em_v1"] for s in items) / len(items),
                "EM_v2": sum(s["em_v2"] for s in items) / len(items),
            })
    return rows


def write_qwen_examples(dev, runs_out, n=5):
    """5 previsões reais do Qwen (k=6 similaridade), escolhendo casos em que os vereditos divergem."""

    slug = next(s for s in runs_out if s.startswith("Qwen") and "__k6__similarity" in s)
    with open(os.path.join(reeval.RUNS_ROOT, slug, "run.json"), encoding="utf-8") as f:
        preds = {int(r["index"]): r.get("predicted_sql") for r in json.load(f)["results"]}
    picks = {"oficial=sim, textual=não": [], "oficial=não, textual=sim": [], "ambos=sim": []}
    for idx, v in runs_out[slug].items():
        pred = preds.get(idx)
        if pred is None:
            continue
        textual = reeval.em_v2(pred, dev[idx]["query"])
        if v["em_oficial"] and not textual:
            picks["oficial=sim, textual=não"].append(idx)
        elif textual and not v["em_oficial"]:
            picks["oficial=não, textual=sim"].append(idx)
        elif textual and v["em_oficial"]:
            picks["ambos=sim"].append(idx)
    chosen = (picks["oficial=sim, textual=não"][:3] + picks["oficial=não, textual=sim"][:1]
              + picks["ambos=sim"][:1])
    chosen = chosen[:n]

    lines = [f"# EM oficial x textual -- Qwen2.5-3B, k=6 similaridade ({slug})", ""]
    counts = {k: len(v) for k, v in picks.items()}
    lines.append(f"Contagens: {counts}")
    lines.append("")
    lines.append("| idx | gold | prevista | EM v1 | EM v2 | EM oficial |")
    lines.append("|---|---|---|---|---|---|")
    for idx in chosen:
        pred = preds[idx]
        gold = dev[idx]["query"]
        lines.append(
            f"| {idx} | `{gold}` | `{pred}` | {reeval.em_v1(pred, gold)} | {reeval.em_v2(pred, gold)} "
            f"| {runs_out[slug][idx]['em_oficial']} |"
        )
    with open(os.path.join(reeval.OUT_DIR, "em_oficial_exemplos_qwen.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
