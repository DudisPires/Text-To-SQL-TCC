from spider_files.spider_dataset import SpiderDataset
from spider_files.prompt_builder import PromptBuilder

from pipeline import generate_sql


class SpiderPipeline:

    def __init__(
        self,
        dataset_path,
        tables_path,
        model_name
    ):

        self.dataset = SpiderDataset(
            dataset_path,
            tables_path
        )

        self.prompt_builder = PromptBuilder()

        self.model_name = model_name

    def evaluate_sample(self, index):

        sample = self.dataset.get_example(index)

        question = sample["question"]
        gold_sql = sample["query"]
        db_id = sample["db_id"]

        schema = self.dataset.schema_to_text(db_id)

        prompt = self.prompt_builder.build(
            question,
            schema
        )

        predicted_sql = generate_sql(
            prompt,
            self.model_name
        )

        return {
            "db_id": db_id,
            "question": question,
            "gold_sql": gold_sql,
            "predicted_sql": predicted_sql
        }