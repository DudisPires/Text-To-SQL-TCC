class PromptBuilder:

    def build(self, question, schema):

        return f"""
You are an expert SQL generator.

Database Schema:

{schema}

Question:
{question}

Generate only the SQL query.
"""
    