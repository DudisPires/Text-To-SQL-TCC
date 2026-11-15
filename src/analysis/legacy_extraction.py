"""
Sensibilidade da extração de SQL no formato legacy (item 2.4), sem alterar
sql_utils.py nem os runs.

Extrator robusto: cada ocorrência de SELECT em raw_response é um candidato,
que vai até o próximo ";" (ou fence de markdown ```, ou o fim do texto); o
primeiro candidato que executa sem erro é escolhido. Se nenhum executa, fica a
SQL original extraída por extract_sql.

Aplicado ao legacy e ao model_specific k=0, nas mesmas 300 primeiras
perguntas da permutação, para comparar os formatos com o MESMO extrator. No
model_specific o prefill "SELECT" é recolocado na saída bruta (mesma regra do
extract_sql) antes de buscar candidatos.

Saída: results/reeval/extracao_legacy.csv (EX por modelo e formato com os dois
extratores) e extracao_legacy_mudancas.csv.

Uso (a partir de src/):
    ../venv/bin/python -m analysis.legacy_extraction
"""

import json
import os
import re

from analysis import reeval

SELECT_RE = re.compile(r"\bSELECT\b", re.IGNORECASE)


def candidates(raw):
    """Candidatos em ordem de aparição, com espaços colapsados."""

    out = []
    for m in SELECT_RE.finditer(raw or ""):
        tail = raw[m.start():]
        end = len(tail)
        for stop in (";", "```"):
            pos = tail.find(stop)
            if pos != -1:
                end = min(end, pos)
        sql = " ".join(tail[:end].split())
        if sql:
            out.append(sql)
    return out


def robust_extract(raw, db_id, fallback, step_limit):
    """(sql escolhida, índice do candidato ou None se caiu no fallback)."""

    for i, cand in enumerate(candidates(raw)):
        _, err = reeval.execute(db_id, cand, step_limit=step_limit)
        if err is None:
            return cand, i
    return fallback, None


PREFILL = "SELECT"


def with_prefill(raw, prefill=PREFILL):
    """
    No model_specific o raw_response não inclui o prefill; ele é recolocado com a
    mesma regra de sql_utils.extract_sql (sem duplicar se o modelo o repetiu).
    """

    raw = raw or ""
    if re.match(rf"\s*{re.escape(prefill)}\b", raw, re.IGNORECASE):
        return raw
    return prefill + " " + raw


def norm(sql):

    return " ".join((sql or "").split()).rstrip(";").strip()


def evaluate_run(results, prefill, model, fmt, dev, gold_cache, step_limit, changes):
    """EX com o extrator original (predicted_sql gravado) e com o robusto."""

    n = ex_orig = ex_rob = n_changed = n_valid_orig = n_valid_rob = 0
    robust_by_index = {}
    for r in results:
        idx = int(r["index"])
        ex = dev[idx]
        n += 1
        robust_by_index[idx] = False
        if r.get("status") == "context_overflow" or r.get("raw_response") is None:
            continue  # sem saída bruta (overflow ou pipeline_error): falha nos dois extratores
        if idx not in gold_cache:
            gold_cache[idx] = reeval.execute(ex["db_id"], ex["query"])[0]
        gold = gold_cache[idx]
        om = reeval.order_matters(ex["query"])
        orig = r.get("predicted_sql") or ""
        raw = with_prefill(r["raw_response"]) if prefill else r["raw_response"]
        rob, cand_i = robust_extract(raw, ex["db_id"], orig, step_limit)

        rows_o, err_o = reeval.execute(ex["db_id"], orig, step_limit=step_limit)
        same = norm(orig) == norm(rob)
        rows_r, err_r = (rows_o, err_o) if same else reeval.execute(ex["db_id"], rob, step_limit=step_limit)
        m_o = err_o is None and reeval.rows_equal(rows_o, gold, om)
        m_r = err_r is None and reeval.rows_equal(rows_r, gold, om)
        ex_orig += m_o
        ex_rob += m_r
        robust_by_index[idx] = bool(m_r)
        n_valid_orig += err_o is None
        n_valid_rob += err_r is None
        if not same:
            n_changed += 1
            changes.append({"modelo": model, "formato": fmt, "index": idx, "candidato": cand_i,
                            "acerto_original": m_o, "acerto_robusto": m_r,
                            "sql_original": orig[:300], "sql_robusta": rob[:300]})
    return {"n": n, "EX_original": ex_orig / n, "EX_robusto": ex_rob / n,
            "exec_original": n_valid_orig / n, "exec_robusto": n_valid_rob / n, "n_alterada": n_changed,
            "acertos_robusto": robust_by_index}


def main(log=print):

    with open(os.path.join(reeval.OUT_DIR, "manifesto.json"), encoding="utf-8") as f:
        step_limit = json.load(f)["step_limit"]
    dev = reeval.load_dev()
    first300 = reeval.question_order(len(dev))[:300]
    gold_cache = {}

    by_model = {}
    changes = []
    for slug in sorted(os.listdir(reeval.RUNS_ROOT)):
        is_legacy = "__legacy__k0__" in slug
        is_ms_k0 = "__model_specific__k0__none__" in slug
        if not (is_legacy or is_ms_k0):
            continue
        with open(os.path.join(reeval.RUNS_ROOT, slug, "run.json"), encoding="utf-8") as f:
            data = json.load(f)
        model = reeval.short_model(data["run_config"]["model"])
        results = {int(r["index"]): r for r in data["results"]}
        subset = [results[i] for i in first300]  # mesmas 300 perguntas nos dois formatos
        fmt = "legacy" if is_legacy else "model_specific"
        res = evaluate_run(subset, prefill=not is_legacy, model=model, fmt=fmt, dev=dev,
                           gold_cache=gold_cache, step_limit=step_limit, changes=changes)
        by_model.setdefault(model, {})[fmt] = res
        log(f"{model:<15} {fmt:<15} n={res['n']} EX original={res['EX_original']:.4f} "
            f"robusto={res['EX_robusto']:.4f} | executáveis {res['exec_original']:.3f}->"
            f"{res['exec_robusto']:.3f} | SQL alterada em {res['n_alterada']}")

    rows = []
    for model, d in by_model.items():
        lg, ms = d["legacy"], d["model_specific"]
        common = sorted(set(lg["acertos_robusto"]) & set(ms["acertos_robusto"]))
        b = sum(1 for i in common if lg["acertos_robusto"][i] and not ms["acertos_robusto"][i])
        c = sum(1 for i in common if ms["acertos_robusto"][i] and not lg["acertos_robusto"][i])
        p = reeval.mcnemar_exact(b, c)
        log(f"{model:<15} McNemar (robusto, legacy x model_specific): n={len(common)} b={b} c={c} p={p:.4g}")
        rows.append({
            "modelo": model, "n": lg["n"],
            "EX_extrator_original": lg["EX_original"], "EX_extrator_robusto": lg["EX_robusto"],
            "SQL_executavel_original": lg["exec_original"], "SQL_executavel_robusto": lg["exec_robusto"],
            "n_sql_alterada": lg["n_alterada"],
            "EX_model_specific_extrator_original": ms["EX_original"],
            "EX_model_specific_extrator_robusto": ms["EX_robusto"],
            "n_sql_alterada_model_specific": ms["n_alterada"],
            "n_pareado": len(common),
            "b_so_legacy_robusto": b,
            "c_so_model_specific_robusto": c,
            "p_mcnemar_robusto": p,
        })

    path = os.path.join(reeval.OUT_DIR, "extracao_legacy.csv")
    reeval.write_csv(path, rows,
                     ["modelo", "n", "EX_extrator_original", "EX_extrator_robusto",
                      "SQL_executavel_original", "SQL_executavel_robusto", "n_sql_alterada",
                      "EX_model_specific_extrator_original", "EX_model_specific_extrator_robusto",
                      "n_sql_alterada_model_specific", "n_pareado", "b_so_legacy_robusto",
                      "c_so_model_specific_robusto", "p_mcnemar_robusto"])
    with open(path, "a", encoding="utf-8") as f:
        f.write("# N = 300 primeiras perguntas da permutação (order_seed=42) - as mesmas nos dois formatos\n")
        f.write("# colunas sem sufixo = formato legacy; *_model_specific = model_specific k=0 "
                "(prefill SELECT recolocado antes do extrator robusto)\n")
        f.write("# overflow/pipeline_error sem saída bruta contam como falha nos dois extratores; nada é excluído\n")
        f.write("# McNemar exato bilateral (binomial, math.comb), extrator robusto nos dois formatos, "
                "pareado por pergunta; b = só legacy acerta; c = só model_specific acerta; "
                "sem correção para múltiplas comparações\n")
    reeval.write_csv(os.path.join(reeval.OUT_DIR, "extracao_legacy_mudancas.csv"), changes,
                     ["modelo", "formato", "index", "candidato", "acerto_original", "acerto_robusto",
                      "sql_original", "sql_robusta"])
    return rows


if __name__ == "__main__":
    main()
