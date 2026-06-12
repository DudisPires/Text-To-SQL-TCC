import json


class SpiderDataset:

    def __init__(self, dataset_path, tables_path):

        with open(dataset_path, "r", encoding="utf-8") as f:
            self.dataset = json.load(f)

        with open(tables_path, "r", encoding="utf-8") as f:
            self.tables = json.load(f)

    def get_example(self, index):

        return self.dataset[index]

    def get_schema(self, db_id):

        for db in self.tables:

            if db["db_id"] == db_id:
                return db

        raise ValueError(
            f"Database '{db_id}' não encontrada."
        )

    def schema_to_text(self, db_id):

        schema = self.get_schema(db_id)

        tables = schema["table_names_original"]
        columns = schema["column_names_original"]

        result = []

        for table_index, table_name in enumerate(tables):

            cols = []

            for col_table, col_name in columns:

                if col_table == table_index:
                    cols.append(col_name)

            result.append(
                f"{table_name}({', '.join(cols)})"
            )

        return "\n".join(result)