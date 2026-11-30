from spider_files.spider_dataset import SpiderDataset
from spider_files.prompt_builder import PromptBuilder
from spider_files.few_shot_examples import FewShotExampleBank

from pipeline import generate_sql, PROMPT_FORMAT
from sqlite_executor import SQLiteExecutor
from metrics import exact_match, execution_match


class SpiderPipeline:

    def __init__(
        self,
        dataset_path,
        tables_path,
        databases_root,
        model_name,
        few_shot_source_path=None,
        seed=42,
        max_per_db=None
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
                few_shot_dataset,
                seed=seed,
                max_per_db=max_per_db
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
                    n_shots,
                    index,
                    question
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

        if PROMPT_FORMAT == "legacy":
            prompt = self.prompt_builder.build(
                question,
                schema,
                examples=examples
            )
        else:
            prompt = self.prompt_builder.build_parts(
                question,
                schema,
                examples=examples
            )

        generation = generate_sql(
            prompt,
            self.model_name
        )

        predicted_sql = generation["sql"]

        overflow = generation["status"] == "context_overflow"

        # Sem geração não há SQL a executar; a amostra conta como falha.
        if overflow:
            pred_error = None
        else:
            pred_result, pred_error = self.executor.execute(
                db_id,
                predicted_sql
            )

            gold_result, gold_error = self.executor.execute(
                db_id,
                gold_sql
            )

        return {
            "index": index,
            "status": generation["status"],
            "db_id": db_id,
            "question": question,
            "gold_sql": gold_sql,
            "prompt": generation["prompt"],
            "raw_response": generation["raw_response"],
            "predicted_sql": predicted_sql,
            "generation_time_s": generation["generation_time_s"],
            "prompt_tokens": generation["prompt_tokens"],
            "context_limit": generation["context_limit"],
            "effective_max_new_tokens": generation["effective_max_new_tokens"],
            "few_shot_questions": [
                ex["question"] for ex in (examples or [])
            ],
            "n_shots": n_shots,
            "few_shot_strategy": few_shot_strategy,
            "execution_error": pred_error,
            "exact_match": (
                False
                if overflow
                else exact_match(
                    predicted_sql,
                    gold_sql
                )
            ),
            "execution_match": (
                False
                if overflow or pred_error is not None
                else execution_match(
                    pred_result,
                    gold_result
                )
            ),
        }