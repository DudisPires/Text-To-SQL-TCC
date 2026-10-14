class PromptBuilder:

    def build(self, question, schema, examples=None):
        """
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