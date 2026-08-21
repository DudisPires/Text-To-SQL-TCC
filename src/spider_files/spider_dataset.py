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
        """
        Gera uma descrição textual do esquema incluindo tabelas, colunas,
        chaves primárias e chaves estrangeiras -- sem isso o modelo precisa
        "adivinhar" quais colunas usar para os JOINs.
        """

        schema = self.get_schema(db_id)

        tables = schema["table_names_original"]
        columns = schema["column_names_original"]
        primary_keys = set(schema.get("primary_keys", []))
        foreign_keys = schema.get("foreign_keys", [])

        result = []

        for table_index, table_name in enumerate(tables):

            cols = []

            for col_index, (col_table, col_name) in enumerate(columns):

                if col_table == table_index:
                    label = col_name
                    if col_index in primary_keys:
                        label += " [PK]"
                    cols.append(label)

            result.append(
                f"{table_name}({', '.join(cols)})"
            )

        if foreign_keys:
            fk_lines = []
            for src_col_idx, tgt_col_idx in foreign_keys:
                src_table_idx, src_col_name = columns[src_col_idx]
                tgt_table_idx, tgt_col_name = columns[tgt_col_idx]
                src_table = tables[src_table_idx]
                tgt_table = tables[tgt_table_idx]
                fk_lines.append(
                    f"{src_table}.{src_col_name} -> {tgt_table}.{tgt_col_name}"
                )
            result.append("Foreign Keys:")
            result.extend(fk_lines)

        return "\n".join(result)