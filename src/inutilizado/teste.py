from spider_files.schema_extractor import load_tables, get_schema_by_db_id, schema_to_text

import os

# Caminho relativo à raiz do repositório (src/inutilizado/ -> ../../).
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
tables = load_tables(os.path.join(REPO_ROOT, "data", "datasets", "spider", "evaluation_examples", "examples", "tables.json"))

db_schema = get_schema_by_db_id(
    "concert_singer",
    tables
)

print(schema_to_text(db_schema))