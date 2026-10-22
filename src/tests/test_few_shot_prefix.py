"""
Verifica que a seleção few-shot com k=3 é prefixo da seleção com k=6, nas
estratégias aleatória e por similaridade, e que a pergunta avaliada nunca
aparece entre os próprios exemplos.

Uso (a partir de src/):
    ../venv/bin/python tests/test_few_shot_prefix.py
"""

import os
import sys

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC_DIR)

from spider_files.spider_dataset import SpiderDataset
from spider_files.few_shot_examples import FewShotExampleBank


SPIDER_DIR = os.path.join(
    SRC_DIR, "..", "data", "datasets", "archive", "spider"
)

TABLES_PATH = os.path.join(SPIDER_DIR, "tables.json")

# Perguntas do dev cujo texto se repete no train_spider, para exercitar a
# exclusão, mais as primeiras do dev até completar 20.
DUPLICATED_IN_TRAIN = [188, 191, 259, 298, 430, 474]
INDICES = DUPLICATED_IN_TRAIN + list(range(20 - len(DUPLICATED_IN_TRAIN)))


def normalize(question):

    return " ".join(question.lower().split())


def main():

    dev = SpiderDataset(os.path.join(SPIDER_DIR, "dev.json"), TABLES_PATH)
    train = SpiderDataset(os.path.join(SPIDER_DIR, "train_spider.json"), TABLES_PATH)

    bank = FewShotExampleBank(train, seed=42)

    assert len(INDICES) == 20

    excluded = 0

    for index in INDICES:

        question = dev.get_example(index)["question"]

        selections = {
            "random": (
                bank.sample(3, index, question),
                bank.sample(6, index, question),
            ),
            "similarity": (
                bank.sample_similar(question, 3),
                bank.sample_similar(question, 6),
            ),
        }

        for strategy, (top3, top6) in selections.items():

            assert len(top3) == 3 and len(top6) == 6, (index, strategy)

            assert top3 == top6[:3], (
                f"index={index} strategy={strategy}: k=3 não é prefixo de k=6"
            )

            assert all(
                normalize(ex["question"]) != normalize(question)
                for ex in top6
            ), f"index={index} strategy={strategy}: pergunta avaliada entre os exemplos"

        if index in DUPLICATED_IN_TRAIN:
            # Garante que a exclusão foi de fato exercitada: a pergunta
            # existe no banco, mas não foi selecionada acima.
            assert normalize(question) in bank.normalized_questions, index
            excluded += 1

    print(
        f"OK: {len(INDICES)} perguntas, k=3 é prefixo de k=6 nas duas "
        f"estratégias; {excluded} perguntas duplicadas no train foram excluídas."
    )


if __name__ == "__main__":
    main()
