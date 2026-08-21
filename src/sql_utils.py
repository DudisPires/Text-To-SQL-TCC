import re


def extract_sql(raw_output: str) -> str:
    """
    Extrai uma única instrução SQL limpa a partir da saída bruta do modelo.

    Trata os problemas observados nos testes com Phi-2, TinyLlama e Mistral/Qwen:
    - blocos markdown (```sql ... ```)
    - rótulos como "SQL:", "Query:", "Answer:"
    - explicações em linguagem natural após a query
    - múltiplas instruções separadas por ';' (sqlite3 só executa uma por vez)
    """
    text = raw_output.strip()

    # Remove blocos de markdown, se existirem
    fence_match = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    # Remove rótulos comuns no início
    text = re.sub(r"^(sql|query|answer)\s*:\s*", "", text, flags=re.IGNORECASE)

    # Localiza a primeira palavra-chave SQL para descartar texto solto antes dela
    match = re.search(r"\b(SELECT|WITH|INSERT|UPDATE|DELETE)\b", text, re.IGNORECASE)
    if match:
        text = text[match.start():]

    # Mantém apenas a primeira instrução (sqlite3.execute só aceita uma por chamada)
    if ";" in text:
        text = text.split(";")[0] + ";"

    # Colapsa espaços/quebras de linha extras que alguns modelos inserem
    text = re.sub(r"\s+", " ", text).strip()

    return text
