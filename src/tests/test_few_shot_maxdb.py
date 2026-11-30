"""
Verifica a restrição de diversidade por banco (max_per_db) na seleção
few-shot, nas estratégias aleatória e por similaridade:

- max_per_db=None: exemplos idênticos aos da referência gerada com o código
  anterior à restrição (tests/fixtures/few_shot_reference.json), para k=1..6;
- max_per_db=1: nenhum db_id se repete entre os exemplos de uma pergunta,
  k=3 é prefixo de k=6 e a pergunta avaliada nunca aparece.

Uso (a partir de src/):
    HF_HUB_CACHE=../hf_cache HF_HUB_OFFLINE=1 ../venv/bin/python tests/test_few_shot_maxdb.py
"""

import json
import os
import sys

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC_DIR)

from spider_files.spider_dataset import SpiderDataset
from spider_files.few_shot_examples import FewShotExampleBank


SPIDER_DIR = os.path.join(SRC_DIR, "..", "data", "datasets", "archive", "spider")
TABLES_PATH = os.path.join(SPIDER_DIR, "tables.json")

REFERENCE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "fixtures", "few_shot_reference.json"
)


def normalize(question):

    return " ".join(question.lower().split())


def key(example):

    return (example["question"], example["sql"], example["db_id"])


def select(bank, strategy, n, index, question):

    if strategy == "random":
        return bank.sample(n, index, question)

    return bank.sample_similar(question, n)


def main():

    reference = json.load(open(REFERENCE_PATH, encoding="utf-8"))

    dev = SpiderDataset(os.path.join(SPIDER_DIR, "dev.json"), TABLES_PATH)
    train = SpiderDataset(os.path.join(SPIDER_DIR, "train_spider.json"), TABLES_PATH)

    bank = FewShotExampleBank(train, seed=reference["seed"])

    indices = reference["indices"]
    assert len(indices) == 20

    for strategy in ("random", "similarity"):

        for index in indices:

            question = dev.get_example(index)["question"]
            expected = [key(ex) for ex in reference[strategy][str(index)]]

            # 1. Restrição desligada: igual à referência, para todo k.
            bank.max_per_db = None
            for k in range(1, 7):
                got = [key(ex) for ex in select(bank, strategy, k, index, question)]
                assert got == expected[:k], (
                    f"{strategy} index={index} k={k}: diferente da referência"
                )

            # 2. max_per_db=1: bancos distintos, prefixo, sem a própria pergunta.
            bank.max_per_db = 1
            top3 = select(bank, strategy, 3, index, question)
            top6 = select(bank, strategy, 6, index, question)

            db_ids = [ex["db_id"] for ex in top6]
            assert len(top6) == 6, (strategy, index)
            assert len(set(db_ids)) == len(db_ids), (
                f"{strategy} index={index}: db_id repetido {db_ids}"
            )
            assert [key(ex) for ex in top3] == [key(ex) for ex in top6[:3]], (
                f"{strategy} index={index}: k=3 não é prefixo de k=6"
            )
            assert all(
                normalize(ex["question"]) != normalize(question) for ex in top6
            ), f"{strategy} index={index}: pergunta avaliada entre os exemplos"

    print(
        f"OK: {len(indices)} perguntas x 2 estratégias; max_per_db=None igual à "
        f"referência (k=1..6); max_per_db=1 sem db_id repetido e com k=3 prefixo de k=6."
    )


if __name__ == "__main__":
    main()
