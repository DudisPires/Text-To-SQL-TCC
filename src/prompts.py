def get_schema_description():
    return """
Tables:

aluno(id, nome, email, data_nascimento, idade)
plano(id, nome, valor_mensal)
treinador(id, nome, especialidade)
matricula(id, aluno_id, plano_id, data_inicio)
treino(id, aluno_id, treinador_id, tipo)
"""


def text_to_sql_prompt(question):
    schema = get_schema_description()

    return f"""
You are an expert in SQL.

Given the following database schema:

{schema}

Translate the question into a SQL query.

Rules:
- Return ONLY SQL
- Do not explain anything
- Use correct JOINs

Question:
{question}

SQL:
"""