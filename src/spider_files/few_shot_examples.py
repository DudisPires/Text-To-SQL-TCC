import random
import numpy as np
from sentence_transformers import SentenceTransformer


class FewShotExampleBank:
    """
    Fornece exemplos few-shot (pergunta + schema + SQL) a partir de um split
    diferente do usado para avaliação (ex: train_spider.json, enquanto a
    avaliação roda em dev.json).

    Oferece duas estratégias de seleção:
    - sample(): seleção aleatória;
    - sample_similar(): seleção baseada na similaridade semântica entre
      a pergunta de avaliação e as perguntas do conjunto de treinamento.
    """

    def __init__(
        self,
        dataset,
        seed=42,
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):
        self.dataset = dataset
        self.rng = random.Random(seed)

        print(
            f"Carregando modelo de embeddings: "
            f"{embedding_model_name}"
        )

        # Mantemos o modelo de embeddings na CPU para não disputar
        # memória da GPU com o modelo de geração de SQL.
        self.embedding_model = SentenceTransformer(
            embedding_model_name,
            device="cpu"
        )

        print("Gerando embeddings das perguntas de treinamento...")

        self.questions = [
            self.dataset.get_example(i)["question"]
            for i in range(len(self.dataset.dataset))
        ]

        self.question_embeddings = self.embedding_model.encode(
            self.questions,
            batch_size=64,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        print(
            f"Embeddings gerados para "
            f"{len(self.questions)} perguntas."
        )

    def sample(self, n):
        """
        Seleciona n exemplos aleatoriamente.
        """
        indices = self.rng.sample(
            range(len(self.dataset.dataset)),
            n
        )

        return self._build_examples(indices)

    def sample_similar(self, question, n):
        """
        Seleciona os n exemplos semanticamente mais semelhantes
        à pergunta fornecida.

        A similaridade é calculada utilizando embeddings normalizados
        e produto interno, equivalente à similaridade de cosseno.
        """

        question_embedding = self.embedding_model.encode(
            [question],
            normalize_embeddings=True,
            convert_to_numpy=True
        )[0]

        similarities = self.question_embeddings @ question_embedding

        # Índices ordenados da maior para a menor similaridade.
        top_indices = np.argsort(-similarities)[:n]

        return self._build_examples(top_indices)

    def _build_examples(self, indices):
        """
        Constrói os exemplos completos a partir dos índices selecionados.
        """

        examples = []

        for idx in indices:
            ex = self.dataset.get_example(int(idx))
            schema = self.dataset.schema_to_text(ex["db_id"])

            examples.append({
                "question": ex["question"],
                "schema": schema,
                "sql": ex["query"]
            })

        return examples