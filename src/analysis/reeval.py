"""
Reavaliação offline dos runs (results/runs/<slug>/run.json), sem GPU e sem
gerar nada: usa o predicted_sql já gravado, reexecuta previsão e gold com
funções corrigidas e grava tudo em results/reeval/.

Diferenças em relação à avaliação gravada durante a geração (v1):
- comparação como multiconjunto (Counter), sem sorted: tipos mistos
  (str/int/float/None) não levantam exceção;
- a ordem das linhas só importa quando a gold tem ORDER BY no nível externo;
- banco aberto somente leitura e text_factory tolerante a UTF-8 inválido;
- limite determinístico de instruções da VM do SQLite (progress handler);
- EM v2 com normalização textual mais tolerante;
- flags por pergunta: gold_empty e gold_error (gold executada uma vez só).

Os runs nunca são alterados. Uso (a partir de src/):
    HF_HUB_CACHE=../hf_cache HF_HUB_OFFLINE=1 ../venv/bin/python -m analysis.reeval
"""

import csv
import datetime
import glob
import json
import math
import os
import random
import re
import sqlite3
import subprocess
import sys
import urllib.parse
from collections import Counter, defaultdict

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from metrics import ERROR_CATEGORIES, classify_result, exact_match  # noqa: E402

METRIC_VERSION = "reeval-v2.0"

SPIDER_DIR = os.path.join(REPO_ROOT, "data", "datasets", "archive", "spider")
DATABASES_ROOT = os.path.join(SPIDER_DIR, "database")
DEV_PATH = os.path.join(SPIDER_DIR, "dev.json")
RUNS_ROOT = os.path.join(REPO_ROOT, "results", "runs")
OUT_DIR = os.path.join(REPO_ROOT, "results", "reeval")

ORDER_SEED = 42

# O progress handler é chamado a cada PROGRESS_GRANULARITY instruções da VM;
# os passos são contados em múltiplos desse valor (determinístico).
PROGRESS_GRANULARITY = 1000
MIN_STEP_LIMIT = 50_000_000
STEP_LIMIT_FACTOR = 100

INTERRUPTED_MSG = "interrupted: limite de passos da VM do SQLite excedido"


# ---------------------------------------------------------------------------
# Execução


def db_path(db_id, databases_root=DATABASES_ROOT):

    return os.path.join(databases_root, db_id, f"{db_id}.sqlite")


def _connect_ro(path):

    uri = "file:" + urllib.parse.quote(os.path.abspath(path)) + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.text_factory = lambda b: b.decode("utf-8", "replace")
    return conn


def execute(db_id, sql, step_limit=None, databases_root=DATABASES_ROOT, path=None):
    """
    Executa `sql` no banco `db_id` em modo somente leitura.

    step_limit: máximo de instruções da VM (None = sem limite). Ao exceder,
    a consulta é interrompida e vira erro (INTERRUPTED_MSG).

    Retorna (linhas, erro): linhas é lista de tuplas ou None; erro é None ou
    a mensagem da exceção.
    """

    rows, error, _ = execute_counting(db_id, sql, step_limit, databases_root, path)
    return rows, error


def execute_counting(db_id, sql, step_limit=None, databases_root=DATABASES_ROOT, path=None):
    """Como execute, mas devolve também os passos da VM (múltiplos de PROGRESS_GRANULARITY)."""

    path = path or db_path(db_id, databases_root)
    if not os.path.exists(path):
        return None, f"banco não encontrado: {path}", 0

    calls = [0]
    limit_calls = None if step_limit is None else max(1, int(step_limit) // PROGRESS_GRANULARITY)

    def handler():
        calls[0] += 1
        return 1 if limit_calls is not None and calls[0] >= limit_calls else 0

    conn = None
    try:
        conn = _connect_ro(path)
        conn.set_progress_handler(handler, PROGRESS_GRANULARITY)
        cursor = conn.cursor()
        cursor.execute(sql)
        rows = cursor.fetchall()
        return rows, None, calls[0] * PROGRESS_GRANULARITY
    except Exception as e:  # noqa: BLE001 -- qualquer falha da previsão é "erro"
        msg = str(e)
        if limit_calls is not None and calls[0] >= limit_calls and "interrupt" in msg.lower():
            msg = INTERRUPTED_MSG
        return None, msg, calls[0] * PROGRESS_GRANULARITY
    finally:
        if conn is not None:
            conn.close()


# ---------------------------------------------------------------------------
# Comparação


def rows_equal(pred, gold, order_matters=False):
    """
    Multiconjunto de tuplas (Counter): nunca ordena, então tipos mistos não
    levantam exceção. Com order_matters, compara as listas na ordem.
    """

    if pred is None or gold is None:
        return False
    pred = [tuple(r) for r in pred]
    gold = [tuple(r) for r in gold]
    if order_matters:
        return pred == gold
    return Counter(pred) == Counter(gold)


def _strip_literals(sql):
    """Troca o conteúdo de literais entre aspas (simples, duplas, crase) por espaço."""

    out = []
    i, n = 0, len(sql)
    while i < n:
        ch = sql[i]
        if ch in ("'", '"', "`"):
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                if sql[i] == quote:
                    if i + 1 < n and sql[i + 1] == quote:  # aspas escapadas ''
                        i += 2
                        continue
                    break
                i += 1
            i += 1
            out.append(" ")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def order_matters(gold_sql):
    """True somente se houver ORDER BY no nível mais externo (fora de parênteses e literais)."""

    text = _strip_literals(gold_sql or "")
    depth = 0
    top = []
    for ch in text:
        if ch == "(":
            depth += 1
            top.append(" ")
        elif ch == ")":
            depth = max(0, depth - 1)
            top.append(" ")
        else:
            top.append(ch if depth == 0 else " ")
    return re.search(r"\border\s+by\b", "".join(top), re.IGNORECASE) is not None


def sort_raises(rows):
    """True se sorted(rows) levantaria TypeError (tipos mistos), caso em que a comparação da v1 falhava."""

    if rows is None:
        return False
    try:
        sorted(rows)
        return False
    except TypeError:
        return True


def em_v1(pred, gold):

    return exact_match(pred or "", gold or "")


def normalize_v2(sql):

    s = (sql or "").strip()
    s = re.sub(r"[\s;]+$", "", s)
    s = s.replace('"', "'").lower()
    s = " ".join(s.split())
    s = re.sub(r"\s+,", ",", s)
    return s


def em_v2(pred, gold):

    if pred is None:
        return False
    return normalize_v2(pred) == normalize_v2(gold)


# ---------------------------------------------------------------------------
# Estatística


def wilson(k, n, z=1.959963984540054):
    """Intervalo de Wilson (95%) para k sucessos em n."""

    if n == 0:
        return (None, None)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b, c):
    """p-valor bilateral exato (binomial com p=0,5) para os discordantes b e c."""

    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


# ---------------------------------------------------------------------------
# Taxonomia


def classify_v2(record, pred_error, match_v2):
    """
    Mesmas 5 categorias. pipeline_error só quando a avaliação original levantou
    exceção e não há SQL prevista gravada; context_overflow e status preservados.
    """

    if record.get("status") == "context_overflow":
        return "context_overflow"
    if record.get("error") and record.get("predicted_sql") is None:
        return "pipeline_error"
    if pred_error is not None:
        return "sql_invalid"
    return "correct" if match_v2 else "wrong_result"


ERROR_PATTERNS = [
    ("no such column", re.compile(r"no such column", re.I)),
    ("no such table", re.compile(r"no such table", re.I)),
    ("ambiguous column name", re.compile(r"ambiguous column name", re.I)),
    ("syntax error", re.compile(r"syntax error", re.I)),
    ("incomplete input", re.compile(r"incomplete input", re.I)),
    ("only one statement", re.compile(r"only execute one statement", re.I)),
    ("unrecognized token", re.compile(r"unrecognized token", re.I)),
    ("misuse of aggregate", re.compile(r"misuse of aggregate", re.I)),
]
ERROR_CATEGORY_NAMES = [name for name, _ in ERROR_PATTERNS] + ["outros"]


def error_category(msg):

    for name, pattern in ERROR_PATTERNS:
        if pattern.search(msg or ""):
            return name
    return "outros"


def normalize_error_message(msg):
    """Mensagem genérica (sem nomes próprios) para agrupar os 'outros'."""

    msg = re.sub(r":\s.*$", ": ...", msg or "")
    msg = re.sub(r'"[^"]*"', '"..."', msg)
    return msg[:120]


# ---------------------------------------------------------------------------
# Carga


def question_order(n_questions, order_seed=ORDER_SEED):
    """Mesma permutação de experiments.runner.question_order (sem importar torch)."""

    order = list(range(n_questions))
    random.Random(order_seed).shuffle(order)
    return order


def load_dev(path=DEV_PATH):

    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run_meta(run_config):

    model = run_config["model"]
    return {
        "model": model,
        "model_short": short_model(model),
        "format": run_config["prompt_format"],
        "k": int(run_config["n_shots"]),
        "strategy": run_config["few_shot_strategy"],
    }


def short_model(model):

    m = model.lower()
    if "qwen" in m:
        return "Qwen2.5-3B"
    if "phi-2" in m:
        return "Phi-2"
    if "tinyllama" in m:
        return "TinyLlama-1.1B"
    return model


def git_head():

    try:
        return subprocess.run(
            ["git", "-C", REPO_ROOT, "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


# ---------------------------------------------------------------------------
# Golds


def evaluate_golds(dev, log=print):
    """
    Executa cada gold uma única vez, sem limite, medindo os passos da VM.
    Retorna (golds por índice, step_limit).
    """

    golds = {}
    max_steps = 0
    for i, ex in enumerate(dev):
        rows, err, steps = execute_counting(ex["db_id"], ex["query"], step_limit=None)
        max_steps = max(max_steps, steps)
        golds[i] = {
            "rows": rows,
            "error": err,
            "steps": steps,
            "order_matters": order_matters(ex["query"]),
        }
    step_limit = max(MIN_STEP_LIMIT, STEP_LIMIT_FACTOR * max_steps)
    log(f"Golds: {len(golds)} | máx. passos da VM = {max_steps:,} | limite = {step_limit:,}")
    return golds, step_limit, max_steps


# ---------------------------------------------------------------------------
# Reavaliação de um run


def has_replacement(rows):

    if not rows:
        return False
    return any(isinstance(v, str) and "�" in v for r in rows for v in r)


class PredCache:
    """Memoiza a execução das previsões por (db_id, sql) entre runs."""

    def __init__(self, step_limit):
        self.step_limit = step_limit
        self.cache = {}

    def run(self, db_id, sql):
        key = (db_id, sql)
        if key not in self.cache:
            self.cache[key] = execute(db_id, sql, step_limit=self.step_limit)
        return self.cache[key]


def reeval_run(data, dev, golds, cache):
    """Lista de registros por amostra (na ordem do run.json)."""

    out = []
    for r in data["results"]:
        idx = int(r["index"])
        ex = dev[idx]
        gold = golds[idx]
        has_pred = r.get("predicted_sql") is not None
        overflow = r.get("status") == "context_overflow"

        pred_rows, pred_err = None, None
        if has_pred and not overflow:
            pred_rows, pred_err = cache.run(ex["db_id"], r["predicted_sql"])

        evaluable = has_pred and not overflow
        match_v2 = (
            evaluable and pred_err is None and gold["error"] is None
            and rows_equal(pred_rows, gold["rows"], gold["order_matters"])
        )
        multiset_v2 = (
            evaluable and pred_err is None and gold["error"] is None
            and rows_equal(pred_rows, gold["rows"], False)
        )
        cat_v2 = classify_v2(r, pred_err, match_v2)

        out.append({
            "index": idx,
            "db_id": ex["db_id"],
            "status": r.get("status"),
            "has_prediction": has_pred,
            "execution_match_v1": bool(r.get("execution_match")),
            "execution_match_v2": bool(match_v2),
            "em_v1": bool(r.get("exact_match")),
            "em_v1_recalc": em_v1(r.get("predicted_sql"), ex["query"]) if evaluable else False,
            "em_v2": em_v2(r.get("predicted_sql"), ex["query"]) if evaluable else False,
            "category_v1": classify_result(r),
            "category_v2": cat_v2,
            "gold_empty": gold["error"] is None and len(gold["rows"]) == 0,
            "gold_error": gold["error"] is not None,
            "gold_error_message": gold["error"],
            "order_matters": gold["order_matters"],
            "multiset_match_v2": bool(multiset_v2),
            "mixed_types": sort_raises(pred_rows) or sort_raises(gold["rows"]),
            "utf8_replaced": has_replacement(pred_rows) or has_replacement(gold["rows"]),
            "pred_error_v1": r.get("execution_error"),
            "pred_error_v2": pred_err,
            "pipeline_error_v1": r.get("error"),
            "n_rows_pred": None if pred_rows is None else len(pred_rows),
            "n_rows_gold": None if gold["rows"] is None else len(gold["rows"]),
        })
    return out


# ---------------------------------------------------------------------------
# Resumos


def summarize(samples):
    """Métricas sobre uma lista de registros por amostra."""

    n = len(samples)
    valid = [s for s in samples if not s["gold_error"]]
    nonempty = [s for s in valid if not s["gold_empty"]]
    tax = Counter(s["category_v2"] for s in samples)
    k_ex = sum(s["execution_match_v2"] for s in valid)
    lo, hi = wilson(k_ex, len(valid))

    def rate(items, key):
        return sum(1 for s in items if s[key]) / len(items) if items else None

    row = {
        "n": n,
        "EX_v1": rate(samples, "execution_match_v1"),
        "EX_v2": k_ex / len(valid) if valid else None,
        "EX_v2_ic95_inf": lo,
        "EX_v2_ic95_sup": hi,
        "EX_v2_sem_gold_vazia": rate(nonempty, "execution_match_v2"),
        "n_sem_gold_vazia": len(nonempty),
        "EM_v1": rate(samples, "em_v1"),
        "EM_v2": rate(samples, "em_v2"),
    }
    if samples and all("em_oficial" in s for s in samples):
        row["EM_oficial"] = rate(samples, "em_oficial")
        row["n_nao_interpretadas"] = sum(1 for s in samples if s.get("interpretada") is False)
    for c in ERROR_CATEGORIES:
        row[c] = tax.get(c, 0)
    row["taxa_overflow"] = tax.get("context_overflow", 0) / n if n else None
    row["n_gold_error"] = n - len(valid)
    return row


def fmt(v):

    if v is None:
        return ""
    if isinstance(v, float):
        if v != 0 and abs(v) < 1e-4:
            return f"{v:.2e}"
        return f"{v:.4f}"
    return v


def write_csv(path, rows, fields):

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: fmt(row.get(k)) for k in fields})


META_FIELDS = ["modelo", "formato", "k", "estrategia"]
STRATEGY_PT = {"none": "nenhuma", "random": "aleatoria", "similarity": "similaridade"}


def meta_row(meta):

    return {
        "modelo": meta["model_short"],
        "formato": meta["format"],
        "k": meta["k"],
        "estrategia": STRATEGY_PT[meta["strategy"]],
    }


def config_label(meta):

    if meta["k"] == 0:
        return f"{meta['format']} k=0"
    return f"{meta['format']} k={meta['k']} {STRATEGY_PT[meta['strategy']]}"


# ---------------------------------------------------------------------------
# Pareamento


def paired(a_samples, b_samples, subset):
    """Comparação pareada sobre as perguntas comuns avaliáveis nas duas."""

    def ok(s):
        return s["status"] != "context_overflow" and s["has_prediction"] and not s["gold_error"]

    a = {s["index"]: s for s in a_samples if s["index"] in subset and ok(s)}
    b = {s["index"]: s for s in b_samples if s["index"] in subset and ok(s)}
    common = sorted(set(a) & set(b))
    n = len(common)
    if n == 0:
        return None
    ra = [a[i]["execution_match_v2"] for i in common]
    rb = [b[i]["execution_match_v2"] for i in common]
    only_a = sum(1 for x, y in zip(ra, rb) if x and not y)
    only_b = sum(1 for x, y in zip(ra, rb) if y and not x)
    return {
        "n_comum": n,
        "EX_A": sum(ra) / n,
        "EX_B": sum(rb) / n,
        "b_so_A": only_a,
        "c_so_B": only_b,
        "p_mcnemar": mcnemar_exact(only_a, only_b),
    }


def pairwise_rows(runs, order):

    first300 = set(order[:300])
    first500 = set(order[:500])
    by_model = defaultdict(dict)
    for meta, samples in runs:
        by_model[meta["model_short"]][(meta["format"], meta["k"], meta["strategy"])] = (meta, samples)

    rows = []

    def add(model, dim, ka, kb, subset):
        cfgs = by_model[model]
        if ka not in cfgs or kb not in cfgs:
            return
        res = paired(cfgs[ka][1], cfgs[kb][1], subset)
        if res is None:
            return
        rows.append({
            "modelo": model, "dimensao": dim,
            "condicao_A": config_label(cfgs[ka][0]), "condicao_B": config_label(cfgs[kb][0]),
            **res,
        })

    for model in sorted(by_model):
        cfgs = by_model[model]
        add(model, "formato", ("legacy", 0, "none"), ("model_specific", 0, "none"), first300)
        ks = sorted({k for (f, k, s) in cfgs if f == "model_specific" and k > 0})
        for k in ks:
            add(model, "estrategia", ("model_specific", k, "random"), ("model_specific", k, "similarity"), first500)
        for strategy in ("random", "similarity"):
            prev = ("model_specific", 0, "none")
            for k in ks:
                cur = ("model_specific", k, strategy)
                if cur not in cfgs:
                    continue
                add(model, "k_vs_k0", ("model_specific", 0, "none"), cur, first500)
                if prev[1] != 0:
                    add(model, "k_vs_anterior", prev, cur, first500)
                prev = cur
    return rows


# ---------------------------------------------------------------------------
# Consistência v1 x v2


def consistency_report(runs, dev, golds):
    """
    Divergências v1 x v2 nas amostras "limpas" e atribuição das mudanças.
    """

    clean_divergences = []
    transitions = Counter()  # (causa, direção)
    detail_by_q = defaultdict(list)

    for meta, samples in runs:
        label = f"{meta['model_short']} | {config_label(meta)}"
        for s in samples:
            v1, v2 = s["execution_match_v1"], s["execution_match_v2"]
            evaluable = s["has_prediction"] and s["status"] != "context_overflow"

            if (evaluable and not s["order_matters"] and not s["mixed_types"]
                    and not s["gold_error"] and not s["utf8_replaced"]
                    and (s["pred_error_v2"] or "") != INTERRUPTED_MSG and v1 != v2):
                clean_divergences.append((label, s["index"], v1, v2))

            if s["index"] in (433, 434, 455, 456):
                detail_by_q[s["index"]].append(
                    (label, s["category_v1"], s["category_v2"], v1, v2)
                )

            if v1 == v2 and s["category_v1"] == s["category_v2"]:
                continue
            if v1 == v2:
                direction = f"EX igual, {s['category_v1']}->{s['category_v2']}"
            else:
                direction = "incorreto->correto" if v2 else "correto->incorreto"
            if s["order_matters"] and s["multiset_match_v2"] and not v2:
                cause = "ordem (ORDER BY externo)"
            elif s["utf8_replaced"] or "decode" in (s["pred_error_v1"] or "").lower():
                cause = "UTF-8"
            elif s["mixed_types"]:
                cause = "tipos mistos"
            elif (s["pred_error_v2"] or "") == INTERRUPTED_MSG:
                cause = "limite de passos"
            else:
                cause = "outra"
            transitions[(cause, direction)] += 1

    empty_correct = Counter()
    for meta, samples in runs:
        for s in samples:
            if s["gold_empty"] and s["execution_match_v2"]:
                empty_correct[meta["model_short"]] += 1

    lines = []
    lines.append("RELATÓRIO DE CONSISTÊNCIA (item 1.6)")
    lines.append("=" * 70)
    lines.append(
        "Amostras sem ORDER BY externo, sem tipos mistos, sem erro de gold, sem UTF-8\n"
        "substituído e sem interrupção por limite de passos: divergências v1 x v2 = "
        f"{len(clean_divergences)}"
    )
    for d in clean_divergences[:30]:
        lines.append(f"  {d}")
    lines.append("")
    lines.append("Mudanças por causa (soma de todos os runs; uma amostra por run):")
    for (cause, direction), n in sorted(transitions.items()):
        lines.append(f"  {cause:<26} {direction:<40} {n}")
    lines.append(
        "  tipos mistos: nenhuma mudança possível -- todas as amostras afetadas no v1 viraram\n"
        "  pipeline_error SEM predicted_sql gravado e continuam pipeline_error no v2."
    )
    lines.append("")
    lines.append("Gold vazia: acertos v2 em perguntas com gold de zero linhas (somados nos runs):")
    for m, n in sorted(empty_correct.items()):
        lines.append(f"  {m:<16} {n}")
    lines.append("")
    for q in (433, 434, 455, 456):
        g = golds[q]
        lines.append(
            f"Pergunta {q} ({dev[q]['db_id']}): gold='{dev[q]['query']}' | "
            f"order_matters={g['order_matters']} | gold_error={g['error']} | "
            f"linhas_gold={None if g['rows'] is None else len(g['rows'])} | "
            f"tipos mistos na gold={sort_raises(g['rows'])} | "
            f"UTF-8 substituído na gold={has_replacement(g['rows'])}"
        )
        cnt = Counter((c1, c2, v1, v2) for _, c1, c2, v1, v2 in detail_by_q[q])
        for (c1, c2, v1, v2), n in sorted(cnt.items(), key=lambda x: -x[1]):
            lines.append(f"    {n:>2} runs: v1={c1}/{v1} -> v2={c2}/{v2}")
    return "\n".join(lines), clean_divergences, transitions


# ---------------------------------------------------------------------------
# Main


SUMMARY_FIELDS = (
    META_FIELDS
    + ["n", "EX_v1", "EX_v2", "EX_v2_ic95_inf", "EX_v2_ic95_sup", "EX_v2_sem_gold_vazia",
       "n_sem_gold_vazia", "EM_v1", "EM_v2", "EM_oficial", "n_nao_interpretadas"]
    + ERROR_CATEGORIES
    + ["taxa_overflow", "n_gold_error"]
)


def sort_key(meta):

    return (meta["model_short"], meta["format"] != "legacy", meta["k"], meta["strategy"])


def attach_official(runs, out_dir=OUT_DIR):
    """Acrescenta em_oficial/interpretada/hardness aos registros, se em_oficial.json existir."""

    path = os.path.join(out_dir, "em_oficial.json")
    if not os.path.exists(path):
        return False
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    hardness = {int(k): v for k, v in data["hardness"].items()}
    for meta, samples in runs:
        official = data["runs"].get(meta["slug"])
        if official is None:
            continue
        for s in samples:
            v = official[str(s["index"])]
            s["em_oficial"] = v["em_oficial"]
            s["interpretada"] = v["interpretada"]
            s["hardness"] = hardness[s["index"]]
    return True


def write_summaries(runs, order, out_dir=OUT_DIR):
    """resumo.csv, resumo_500.csv, resumo_300.csv e pipeline_errors.csv."""

    attach_official(runs, out_dir)
    position = {idx: p for p, idx in enumerate(order)}
    full, r500, r300 = [], [], []
    for meta, samples in runs:
        full.append({**meta_row(meta), **summarize(samples)})
        by_pos = sorted(samples, key=lambda s: position[s["index"]])
        if len(samples) >= 500:
            r500.append({**meta_row(meta), **summarize(by_pos[:500])})
        if len(samples) >= 300:
            r300.append({**meta_row(meta), **summarize(by_pos[:300])})

    write_csv(os.path.join(out_dir, "resumo.csv"), full, SUMMARY_FIELDS)
    write_csv(os.path.join(out_dir, "resumo_500.csv"), r500, SUMMARY_FIELDS)
    write_csv(os.path.join(out_dir, "resumo_300.csv"), r300, SUMMARY_FIELDS)

    pe_rows = []
    for meta, samples in runs:
        rows = [s for s in samples if s["category_v2"] == "pipeline_error"]
        for s in sorted(rows, key=lambda s: s["index"]):
            pe_rows.append({**meta_row(meta), "index": s["index"], "db_id": s["db_id"],
                            "mensagem": s["pipeline_error_v1"], "total_na_configuracao": len(rows)})
    write_csv(os.path.join(out_dir, "pipeline_errors.csv"), pe_rows,
              META_FIELDS + ["index", "db_id", "mensagem", "total_na_configuracao"])
    with open(os.path.join(out_dir, "pipeline_errors.csv"), "a", encoding="utf-8") as f:
        f.write(f"# total geral: {len(pe_rows)} amostras com pipeline_error em "
                f"{len({(r['modelo'], r['formato'], r['k'], r['estrategia']) for r in pe_rows})} configurações; "
                "nenhuma tem predicted_sql gravado (exceção em execution_match/sorted antes de salvar)\n")


def load_reeval_runs(out_dir=OUT_DIR):
    """[(meta, samples)] a partir dos reeval_<slug>.json já gravados."""

    runs = []
    for path in sorted(glob.glob(os.path.join(out_dir, "reeval_*.json"))):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        meta = {k: data[k] for k in ("model", "model_short", "format", "k", "strategy", "slug")}
        runs.append((meta, data["results"]))
    runs.sort(key=lambda x: sort_key(x[0]))
    return runs


def main(runs_root=RUNS_ROOT, out_dir=OUT_DIR, log=print):

    os.makedirs(out_dir, exist_ok=True)
    dev = load_dev()
    order = question_order(len(dev))

    golds, step_limit, max_steps = evaluate_golds(dev, log)
    n_order = sum(g["order_matters"] for g in golds.values())
    n_gold_err = sum(g["error"] is not None for g in golds.values())
    n_gold_empty = sum(g["error"] is None and len(g["rows"]) == 0 for g in golds.values())
    log(f"Golds com ORDER BY externo: {n_order} | com erro: {n_gold_err} | vazias: {n_gold_empty}")

    cache = PredCache(step_limit)
    runs = []
    for path in sorted(glob.glob(os.path.join(runs_root, "*", "run.json"))):
        slug = os.path.basename(os.path.dirname(path))
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        meta = {**run_meta(data["run_config"]), "slug": slug}
        indices = [int(r["index"]) for r in data["results"]]
        if indices != order[: len(indices)]:
            raise RuntimeError(f"{slug}: amostras fora da ordem da permutação (order_seed={ORDER_SEED})")
        samples = reeval_run(data, dev, golds, cache)
        runs.append((meta, samples))
        with open(os.path.join(out_dir, f"reeval_{slug}.json"), "w", encoding="utf-8") as f:
            json.dump({"slug": slug, **meta, "metric_version": METRIC_VERSION,
                       "step_limit": step_limit, "results": samples}, f, ensure_ascii=False, indent=1)
        log(f"  {slug}: {len(samples)} amostras")

    runs.sort(key=lambda x: sort_key(x[0]))
    write_summaries(runs, order, out_dir)

    pw = pairwise_rows(runs, order)
    write_csv(
        os.path.join(out_dir, "pairwise.csv"), pw,
        ["modelo", "dimensao", "condicao_A", "condicao_B", "n_comum", "EX_A", "EX_B",
         "b_so_A", "c_so_B", "p_mcnemar"],
    )

    err_rows = []
    others_total = Counter()
    for meta, samples in runs:
        cnt = Counter()
        for s in samples:
            if s["category_v2"] == "sql_invalid":
                cat = error_category(s["pred_error_v2"])
                cnt[cat] += 1
                if cat == "outros":
                    others_total[normalize_error_message(s["pred_error_v2"])] += 1
        err_rows.append({**meta_row(meta), "n_sql_invalid": sum(cnt.values()),
                         **{c: cnt.get(c, 0) for c in ERROR_CATEGORY_NAMES}})
    write_csv(os.path.join(out_dir, "erros_mensagens.csv"), err_rows,
              META_FIELDS + ["n_sql_invalid"] + ERROR_CATEGORY_NAMES)
    write_csv(os.path.join(out_dir, "erros_outros_top10.csv"),
              [{"mensagem": m, "contagem": n} for m, n in others_total.most_common(10)],
              ["mensagem", "contagem"])

    report, _, _ = consistency_report(runs, dev, golds)
    order_examples = edge_cases_order(dev)
    report += "\n\nORDER BY externo: " + f"{n_order} de {len(dev)} golds\nCasos de borda:\n"
    report += "\n".join(f"  [{i}] order_matters={om} | {q}" for i, om, q in order_examples)
    report += "\n\nTop-10 mensagens 'outros' (todas as configs):\n"
    report += "\n".join(f"  {n:>5}  {m}" for m, n in others_total.most_common(10))
    with open(os.path.join(out_dir, "relatorio_consistencia.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")

    manifest = {
        "metric_version": METRIC_VERSION,
        "git_head": git_head(),
        "data": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "sqlite_version": sqlite3.sqlite_version,
        "step_limit": step_limit,
        "gold_max_steps": max_steps,
        "progress_granularity": PROGRESS_GRANULARITY,
        "order_seed": ORDER_SEED,
        "n_golds": len(dev),
        "n_golds_order_by_externo": n_order,
        "n_golds_erro": n_gold_err,
        "n_golds_vazias": n_gold_empty,
        "n_runs": len(runs),
        "n_previsoes_distintas_executadas": len(cache.cache),
    }
    with open(os.path.join(out_dir, "manifesto.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    log(report)
    log(f"\nSaídas em {out_dir}")
    return runs, golds


def edge_cases_order(dev, n=5):
    """
    Casos de borda do dev: ORDER BY só dentro de subconsulta (False) e ORDER BY
    externo com subconsulta entre parênteses ou literal entre aspas (True).
    Uma pergunta por texto de gold distinto.
    """

    nested, outer_with_paren = [], []
    seen = set()
    for i, ex in enumerate(dev):
        q = ex["query"]
        if q in seen or not re.search(r"\border\s+by\b", q, re.I):
            continue
        seen.add(q)
        om = order_matters(q)
        if not om:
            nested.append((i, om, q))
        elif re.search(r"\(\s*select\b", q, re.I) or re.search(r"['\"]", q):
            outer_with_paren.append((i, om, q))
    picks = nested[:n]
    return picks + outer_with_paren[: n - len(picks)]


if __name__ == "__main__":
    main()
