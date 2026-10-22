import random
import numpy as np
from sentence_transformers import SentenceTransformer


def parse_max_per_db(value):
    """
    "" ou "none" -> None (restrição desligada); "1", "2", ... -> int >= 1.
    """

    if value is None or value.strip().lower() in ("", "none"):
        return None

    max_per_db = int(value)

    if max_per_db < 1:
        raise ValueError(f"EVAL_MAX_PER_DB deve ser >= 1, recebido {value!r}")

    return max_per_db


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
        max_per_db=None,
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):
        """
        max_per_db: máximo de exemplos vindos do mesmo banco (db_id) entre os
        exemplos de uma pergunta. None desliga a restrição.
        """
        self.dataset = dataset
        self.seed = seed
        self.max_per_db = max_per_db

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

        self.normalized_questions = [
            self._normalize(q) for q in self.questions
        ]

        self.db_ids = [
            self.dataset.get_example(i)["db_id"]
            for i in range(len(self.dataset.dataset))
        ]

    @staticmethod
    def _normalize(question):

        return " ".join(question.lower().split())

    def _excluding(self, question, indices):
        """
        Remove dos índices os exemplos cuja pergunta é idêntica à pergunta
        avaliada (algumas perguntas do dev se repetem no train).
        """

        target = self._normalize(question)

        return [
            int(idx) for idx in indices
            if self.normalized_questions[idx] != target
        ]

    def _select(self, question, ordered, n):
        """
        Percorre a lista já ordenada da pergunta e devolve os n primeiros
        candidatos válidos: sem a própria pergunta avaliada e, se max_per_db
        estiver ligado, sem passar de max_per_db exemplos por banco. Como é
        um único passe sobre a mesma lista, a seleção com k exemplos continua
        sendo prefixo da seleção com mais exemplos.
        """

        candidates = self._excluding(question, ordered)

        if self.max_per_db is None:
            return candidates[:n]

        selected = []
        per_db = {}

        for idx in candidates:

            if len(selected) == n:
                break

            db_id = self.db_ids[idx]

            if per_db.get(db_id, 0) >= self.max_per_db:
                continue

            per_db[db_id] = per_db.get(db_id, 0) + 1
            selected.append(idx)

        return selected

    def sample(self, n, index, question):
        """
        Seleciona n exemplos aleatoriamente.

        Para cada pergunta avaliada (index) é sorteada uma única ordem dos
        exemplos, com gerador semeado por (seed, index), e são usados os n
        primeiros -- assim a seleção com k exemplos é prefixo da seleção com
        mais exemplos, e a quantidade de exemplos fica isolada como variável.
        """
        rng = random.Random(f"{self.seed}:{index}")

        order = list(range(len(self.dataset.dataset)))
        rng.shuffle(order)

        indices = self._select(question, order, n)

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

        # Índices ordenados da maior para a menor similaridade; a ordenação
        # estável fixa a ordem dos empates, então o top-k é prefixo do top-(k+1).
        ranked = np.argsort(-similarities, kind="stable")

        top_indices = self._select(question, ranked, n)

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
                "sql": ex["query"],
                "db_id": ex["db_id"]
            })

        return examples