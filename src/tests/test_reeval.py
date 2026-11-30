"""
Testes da reavaliação offline (analysis.reeval), sem GPU e sem modelos.

a) tipos mistos (str/int/float/None) não levantam exceção;
b) ORDER BY aninhado (subconsulta) ou dentro de literal não conta;
c) gold com UTF-8 inválido é executável;
d) a ordem das linhas só importa com ORDER BY externo;
e) consulta infinita (produto cartesiano) é interrompida e vira erro;
f) banco aberto somente leitura;
+  EM v2, McNemar exato e Wilson.

Uso (a partir de src/):
    HF_HUB_CACHE=../hf_cache HF_HUB_OFFLINE=1 ../venv/bin/python tests/test_reeval.py
"""

import os
import sqlite3
import sys
import tempfile

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC_DIR)

from analysis import reeval  # noqa: E402


def make_db(tmp, name="db"):
    """Banco temporário em <tmp>/<name>/<name>.sqlite, com espaço no caminho."""

    folder = os.path.join(tmp, name)
    os.makedirs(folder)
    path = os.path.join(folder, f"{name}.sqlite")
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE t (a, b)")
    conn.executemany(
        "INSERT INTO t VALUES (?, ?)",
        [(1, "x"), ("USA", 2), (None, 3.5), (2.0, None)],
    )
    conn.execute("CREATE TABLE p (name TEXT, birth INTEGER)")
    conn.execute("INSERT INTO p VALUES (CAST(X'4AE973' AS TEXT), 1990)")  # bytes inválidos em UTF-8
    conn.execute("INSERT INTO p VALUES ('Ana', 1980)")
    conn.execute("CREATE TABLE big (x INTEGER)")
    conn.executemany("INSERT INTO big VALUES (?)", [(i,) for i in range(200)])
    conn.commit()
    conn.close()
    return folder


def test_mixed_types():
    gold = [(1, "x"), ("USA", 2), (None, 3.5), (2.0, None)]
    pred = list(reversed(gold))
    assert reeval.sort_raises(gold)
    assert reeval.rows_equal(pred, gold, order_matters=False)
    assert not reeval.rows_equal(pred, gold, order_matters=True)
    assert not reeval.rows_equal(pred[:-1], gold)
    assert not reeval.rows_equal(None, gold)
    # 1 e 1.0 são iguais no SQLite e no Python: continuam iguais.
    assert reeval.rows_equal([(1,)], [(1.0,)])
    # multiconjunto: repetições contam
    assert not reeval.rows_equal([(1,), (1,)], [(1,)])


def test_order_matters():
    assert reeval.order_matters("SELECT a FROM t ORDER BY a")
    assert reeval.order_matters("select a from t order  by a desc limit 1")
    assert not reeval.order_matters("SELECT a FROM t")
    assert not reeval.order_matters(
        "SELECT a FROM t WHERE b IN (SELECT b FROM u ORDER BY b LIMIT 3)"
    )
    assert not reeval.order_matters("SELECT a FROM t WHERE c = 'order by x'")
    assert not reeval.order_matters('SELECT a FROM t WHERE c = "x ORDER BY y"')
    assert not reeval.order_matters("SELECT a FROM t WHERE c = 'it''s order by'")
    assert reeval.order_matters(
        "SELECT a FROM t UNION SELECT a FROM u ORDER BY a"
    )
    assert not reeval.order_matters("SELECT border_by FROM t")


def test_execute_utf8_and_readonly(tmp):
    rows, err = reeval.execute("db", "SELECT name FROM p ORDER BY birth", databases_root=tmp)
    assert err is None, err
    assert rows[0] == ("Ana",)
    assert "�" in rows[1][0]
    assert reeval.has_replacement(rows)

    # O executor antigo (text_factory padrão) falharia nessa mesma consulta.
    conn = sqlite3.connect(reeval.db_path("db", tmp))
    try:
        conn.execute("SELECT name FROM p").fetchall()
        raised = False
    except sqlite3.OperationalError:
        raised = True
    conn.close()
    assert raised

    rows, err = reeval.execute("db", "DELETE FROM p", databases_root=tmp)
    assert rows is None and "readonly" in err.lower().replace(" ", ""), err

    rows, err = reeval.execute("db", "SELECT nope FROM p", databases_root=tmp)
    assert rows is None and "no such column" in err

    rows, err = reeval.execute("db", "SELECT 1; SELECT 2", databases_root=tmp)
    assert rows is None and "one statement" in err, err


def test_order_only_with_outer_order_by(tmp):
    gold_sql_ordered = "SELECT x FROM big ORDER BY x DESC"
    gold_sql_plain = "SELECT x FROM big WHERE x IN (SELECT x FROM big ORDER BY x DESC LIMIT 5)"
    pred_sql = "SELECT x FROM big ORDER BY x ASC"

    gold_rows, _ = reeval.execute("db", gold_sql_ordered, databases_root=tmp)
    pred_rows, _ = reeval.execute("db", pred_sql, databases_root=tmp)
    assert not reeval.rows_equal(pred_rows, gold_rows, reeval.order_matters(gold_sql_ordered))

    gold_rows2, _ = reeval.execute("db", gold_sql_plain, databases_root=tmp)
    pred_rows2, _ = reeval.execute(
        "db", "SELECT x FROM big WHERE x >= 195 ORDER BY x", databases_root=tmp
    )
    assert reeval.rows_equal(pred_rows2, gold_rows2, reeval.order_matters(gold_sql_plain))


def test_infinite_query_interrupted(tmp):
    sql = "SELECT count(*) FROM big a, big b, big c, big d, big e"
    rows, err, steps = reeval.execute_counting("db", sql, step_limit=2_000_000, databases_root=tmp)
    assert rows is None
    assert err == reeval.INTERRUPTED_MSG, err
    assert steps >= 2_000_000
    # Determinístico: o mesmo número de passos nas duas execuções.
    _, _, steps2 = reeval.execute_counting("db", sql, step_limit=2_000_000, databases_root=tmp)
    assert steps == steps2

    rows, err = reeval.execute("db", "SELECT count(*) FROM big", step_limit=2_000_000, databases_root=tmp)
    assert err is None and rows == [(200,)]


def test_em_v2():
    gold = "SELECT name ,  age FROM singer WHERE c = \"US\""
    assert reeval.em_v2("select name, age from singer where c = 'US';", gold)
    assert not reeval.em_v1("select name, age from singer where c = 'US';", gold)
    assert reeval.em_v2("SELECT  name , age FROM singer WHERE c = 'us' ; ", gold)
    # Só o espaço ANTES da vírgula é removido; nenhum espaço é inserido depois.
    assert not reeval.em_v2("SELECT name ,age FROM singer WHERE c = 'us'", gold)
    assert not reeval.em_v2("SELECT name FROM singer", gold)
    assert not reeval.em_v2(None, gold)


def test_stats():
    assert reeval.mcnemar_exact(0, 0) == 1.0
    assert abs(reeval.mcnemar_exact(0, 5) - 0.0625) < 1e-12
    assert abs(reeval.mcnemar_exact(3, 3) - 1.0) < 1e-12
    assert abs(reeval.mcnemar_exact(2, 10) - 0.0385742) < 1e-6
    lo, hi = reeval.wilson(50, 100)
    assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3
    assert reeval.wilson(0, 0) == (None, None)


def test_classify_v2():
    assert reeval.classify_v2({"status": "context_overflow"}, None, False) == "context_overflow"
    assert reeval.classify_v2({"status": "pipeline_error", "error": "x"}, None, False) == "pipeline_error"
    assert reeval.classify_v2({"status": "ok", "predicted_sql": "s"}, "no such table: x", False) == "sql_invalid"
    assert reeval.classify_v2({"status": "ok", "predicted_sql": "s"}, None, True) == "correct"
    assert reeval.classify_v2({"status": "ok", "predicted_sql": "s"}, None, False) == "wrong_result"


def main():
    with tempfile.TemporaryDirectory(prefix="reeval com espaço ") as tmp:
        make_db(tmp)
        tests = [
            ("tipos mistos", test_mixed_types, ()),
            ("ORDER BY externo/aninhado", test_order_matters, ()),
            ("UTF-8 inválido e somente leitura", test_execute_utf8_and_readonly, (tmp,)),
            ("ordem só com ORDER BY externo", test_order_only_with_outer_order_by, (tmp,)),
            ("consulta infinita interrompida", test_infinite_query_interrupted, (tmp,)),
            ("EM v2", test_em_v2, ()),
            ("McNemar e Wilson", test_stats, ()),
            ("taxonomia v2", test_classify_v2, ()),
        ]
        failed = 0
        for name, fn, args in tests:
            try:
                fn(*args)
                print(f"OK    {name}")
            except AssertionError as e:
                failed += 1
                print(f"FALHA {name}: {e}")
        print(f"\n{len(tests) - failed}/{len(tests)} testes passaram")
        return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
