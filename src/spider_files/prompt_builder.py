INSTRUCTION = (
    "You are an expert SQL generator.\n\n"
    "Return exactly one executable SQL statement and nothing else. Do not "
    "include explanations, comments, markdown, code fences, labels, or any "
    "additional text before or after the query."
)


class PromptBuilder:

    def build_parts(self, question, schema, examples=None):
        """
        Conteúdo da tarefa para o formato "model_specific", separado em
        instrução e mensagem do usuário. O invólucro (chat template ou
        completion) é aplicado em pipeline.build_model_input.

        Nos exemplos few-shot a SQL termina sempre em ";" -- o mesmo
        terminador usado como stop string na geração.
        """

        blocks = []

        if examples:
            example_blocks = [
                f"Database Schema:\n{ex['schema']}\n\n"
                f"Question:\n{ex['question']}\n\n"
                f"SQL:\n{ex['sql'].strip().rstrip(';').strip()};"
                for ex in examples
            ]
            blocks.append(
                "Examples:\n\n" + "\n\n---\n\n".join(example_blocks)
                + "\n\n---"
            )

        blocks.append(f"Database Schema:\n{schema}")
        blocks.append(f"Question:\n{question}")

        return {
            "instruction": INSTRUCTION,
            "user": "\n\n".join(blocks),
        }

    def build(self, question, schema, examples=None):
        """
        Formato "legacy", mantido como estava para reprodutibilidade.

        examples: lista opcional de dicts {"question", "schema", "sql"},
        usados como demonstrações few-shot antes da pergunta final. Se None
        ou lista vazia, o prompt é idêntico ao zero-shot original.
        """

        examples_text = ""
        if examples:
            blocks = []
            for ex in examples:
                blocks.append(
                    f"Database Schema:\n{ex['schema']}\n\n"
                    f"Question:\n{ex['question']}\n\n"
                    f"SQL:\n{ex['sql']}"
                )
            examples_text = (
                "Examples:\n\n" + "\n\n---\n\n".join(blocks) + "\n\n---\n\n"
            )

        return f"""
You are an expert SQL generator.

{examples_text}

Database Schema:

{schema}

Question:
{question}

Return exactly one executable SQL statement and nothing else. Do not include explanations, comments, markdown, code fences, labels, or any additional text before or after the query.
"""