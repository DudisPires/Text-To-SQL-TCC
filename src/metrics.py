def exact_match(predicted_sql: str, gold_sql: str) -> bool:
    """
    Comparação textual normalizada (espaços/caixa). É uma aproximação simples,
    útil para checagem rápida -- o avaliador oficial do Spider faz comparação
    estrutural (baseada em AST), que vale adotar depois se precisar de números
    comparáveis aos do paper original.
    """
    def normalize(s):
        return " ".join(s.strip().rstrip(";").lower().split())

    return normalize(predicted_sql) == normalize(gold_sql)


def execution_match(pred_result, gold_result) -> bool:
    """
    Compara dois conjuntos de resultados ignorando a ordem das linhas
    (a accuracy de execução do Spider costuma ser insensível à ordem,
    exceto quando a query tem ORDER BY explícito).
    pred_result e gold_result são listas de tuplas vindas de cursor.fetchall().
    """
    if pred_result is None or gold_result is None:
        return False
    return sorted(pred_result) == sorted(gold_result)


ERROR_CATEGORIES = [
    "correct",
    "wrong_result",
    "sql_invalid",
    "context_overflow",
    "pipeline_error",
]


def classify_result(result) -> str:
    """
    Categoria de uma amostra na taxonomia de erros.
    """
    if result.get("error"):
        return "pipeline_error"
    if result.get("status") == "context_overflow":
        return "context_overflow"
    if result.get("execution_match"):
        return "correct"
    if result.get("execution_error") is not None:
        return "sql_invalid"
    return "wrong_result"


def summarize_results(results) -> dict:
    """
    Métricas de uma rodada:
    - exact_match_accuracy / execution_accuracy: sobre todas as amostras,
      com context_overflow (e pipeline_error) contando como falha;
    - *_fit: só sobre as amostras que couberam no contexto (n_fit);
    - taxa de overflow e contagem por categoria da taxonomia de erros.
    """
    n = len(results)
    fit = [r for r in results if r.get("status") != "context_overflow"]
    n_fit = len(fit)

    def rate(items, key):
        if not items:
            return None
        return sum(1 for r in items if r.get(key)) / len(items)

    taxonomy = {category: 0 for category in ERROR_CATEGORIES}
    for r in results:
        taxonomy[classify_result(r)] += 1

    return {
        "n_samples": n,
        "exact_match_accuracy": rate(results, "exact_match"),
        "execution_accuracy": rate(results, "execution_match"),
        "n_fit": n_fit,
        "exact_match_accuracy_fit": rate(fit, "exact_match"),
        "execution_accuracy_fit": rate(fit, "execution_match"),
        "n_context_overflow": taxonomy["context_overflow"],
        "context_overflow_rate": (
            taxonomy["context_overflow"] / n if n else None
        ),
        "pipeline_errors": taxonomy["pipeline_error"],
        "error_taxonomy": taxonomy,
    }
