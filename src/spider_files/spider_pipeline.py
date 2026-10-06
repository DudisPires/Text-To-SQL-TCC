from spider_files.spider_dataset import SpiderDataset
from spider_files.prompt_builder import PromptBuilder
from spider_files.few_shot_examples import FewShotExampleBank

from pipeline import generate_sql
from sqlite_executor import SQLiteExecutor
from metrics import exact_match, execution_match


class SpiderPipeline:

    def __init__(
        self,
        dataset_path,
        tables_path,
        databases_root,
        model_name,
        few_shot_source_path=None
    ):

        self.dataset = SpiderDataset(
            dataset_path,
            tables_path
        )

        self.prompt_builder = PromptBuilder()
        self.executor = SQLiteExecutor(databases_root)

        self.model_name = model_name
        self.few_shot_bank = None

        if few_shot_source_path:
            few_shot_dataset = SpiderDataset(
                few_shot_source_path,
                tables_path
            )

            self.few_shot_bank = FewShotExampleBank(
                few_shot_dataset
            )

    def evaluate_sample(
        self,
        index,
        n_shots=0,
        few_shot_strategy="random"
    ):

        sample = self.dataset.get_example(index)

        question = sample["question"]
        gold_sql = sample["query"]
        db_id = sample["db_id"]

        schema = self.dataset.schema_to_text(db_id)

        examples = None

        if n_shots > 0:

            if self.few_shot_bank is None:
                raise ValueError(
                    "n_shots > 0 requer few_shot_source_path "
                    "configurado no pipeline."
                )

            if few_shot_strategy == "random":

                examples = self.few_shot_bank.sample(
                    n_shots
                )

            elif few_shot_strategy == "similarity":

                examples = self.few_shot_bank.sample_similar(
                    question,
                    n_shots
                )

            else:

                raise ValueError(
                    f"Estratégia few-shot desconhecida: "
                    f"{few_shot_strategy}"
                )

        prompt = self.prompt_builder.build(
            question,
            schema,
            examples=examples
        )

        predicted_sql = generate_sql(
            prompt,
            self.model_name
        )

        pred_result, pred_error = self.executor.execute(
            db_id,
            predicted_sql
        )

        gold_result, gold_error = self.executor.execute(
            db_id,
            gold_sql
        )

        return {
            "db_id": db_id,
            "question": question,
            "gold_sql": gold_sql,
            "predicted_sql": predicted_sql,
            "n_shots": n_shots,
            "few_shot_strategy": few_shot_strategy,
            "execution_error": pred_error,
            "exact_match": exact_match(
                predicted_sql,
                gold_sql
            ),
            "execution_match": (
                execution_match(
                    pred_result,
                    gold_result
                )
                if pred_error is None
                else False
            ),
        }