import random


class FewShotExampleBank:
    """
    Fornece exemplos few-shot (pergunta + schema + SQL) a partir de um split
    diferente do usado para avaliação (ex: train_spider.json, enquanto a
    avaliação roda em dev.json). Como o Spider é cross-domain -- os bancos
    de dados de treino e de dev são disjuntos --, isso evita naturalmente
    qualquer vazamento entre os exemplos de demonstração e as perguntas
    de teste.
    """

    def __init__(self, dataset, seed=42):
        self.dataset = dataset
        self.rng = random.Random(seed)

    def sample(self, n):
        indices = self.rng.sample(range(len(self.dataset.dataset)), n)
        examples = []
        for idx in indices:
            ex = self.dataset.get_example(idx)
            schema = self.dataset.schema_to_text(ex["db_id"])
            examples.append({
                "question": ex["question"],
                "schema": schema,
                "sql": ex["query"]
            })
        return examples
