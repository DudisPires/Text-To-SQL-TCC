def get_schema_description():
    return """
    Database schema:

    students(id, name, age)

    courses(id, name)

    enrollments(
        id,
        student_id -> students.id,
        course_id -> courses.id,
        grade
    )
    """

def build_text_to_sql_prompt(question, schema):
    return f"""
You are an expert in SQL.

Given the following database schema:

{schema}

Translate the question into a SQL query.

Rules:
- Return ONLY SQL
- Do not explain anything
- Use correct JOINs
- Use only tables and columns present in the schema

Question:
{question}

SQL:
"""