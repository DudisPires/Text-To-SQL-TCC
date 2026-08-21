from spider_files.schema_extractor import load_tables, get_schema_by_db_id, schema_to_text

tables = load_tables("/home/eduardo-monteiro/faculdade/IC/Text-to-SQL-Projeto-de-IC-/data/datasets/spider/evaluation_examples/examples/tables.json")

db_schema = get_schema_by_db_id(
    "concert_singer",
    tables
)

print(schema_to_text(db_schema))