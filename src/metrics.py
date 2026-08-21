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
