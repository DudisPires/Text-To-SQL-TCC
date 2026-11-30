"""
Verifica o tratamento de overflow de contexto sem GPU, com um modelo falso
(limite de contexto configurável e generate que registra as chamadas) e o
tokenizer real do Qwen em cache:

- prompt acima do limite: generate não é chamado, status "context_overflow",
  SQL None;
- prompt que cabe: generate recebe max_new_tokens = min(256, orçamento);
- resumo: (a) conta o overflow como falha; (b) o exclui (n_fit);
- compare_conditions usa só as perguntas que couberam nas duas condições.

Uso (a partir de src/):
    HF_HUB_CACHE=../hf_cache HF_HUB_OFFLINE=1 ../venv/bin/python tests/test_context_overflow.py
"""

import json
import os
import sys
import tempfile
from types import SimpleNamespace

os.environ["EVAL_PROMPT_FORMAT"] = "model_specific"
os.environ.pop("EVAL_MIN_GEN_BUDGET", None)

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC_DIR)

import torch
from transformers import AutoTokenizer

import pipeline
from analysis import compare_conditions
from metrics import summarize_results
from spider_files.spider_pipeline import SpiderPipeline


MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

SPIDER_DIR = os.path.join(SRC_DIR, "..", "data", "datasets", "archive", "spider")


class FakeModel:

    device = "cpu"

    def __init__(self, tokenizer, context_limit, completion):
        self.tokenizer = tokenizer
        self.config = SimpleNamespace(max_position_embeddings=context_limit)
        self.completion = completion
        self.calls = []

    def generate(self, input_ids, **kwargs):
        self.calls.append(kwargs)
        new_ids = self.tokenizer(
            self.completion, add_special_tokens=False, return_tensors="pt"
        )["input_ids"]
        return torch.cat([input_ids, new_ids], dim=1)


def evaluate_with_limit(spider, tokenizer, context_limit):

    fake = FakeModel(tokenizer, context_limit, " count(*) FROM singer;")
    pipeline.load_model = lambda model_name: (tokenizer, fake)

    # Pergunta 0 do dev: "How many singers do we have?"
    result = spider.evaluate_sample(0, n_shots=0)

    return result, fake


def main():

    assert pipeline.MIN_GEN_BUDGET == 128

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    spider = SpiderPipeline(
        dataset_path=os.path.join(SPIDER_DIR, "dev.json"),
        tables_path=os.path.join(SPIDER_DIR, "tables.json"),
        databases_root=os.path.join(SPIDER_DIR, "database"),
        model_name=MODEL_NAME,
    )

    # 1. Prompt acima do limite.
    overflow, fake = evaluate_with_limit(spider, tokenizer, context_limit=50)
    prompt_tokens = overflow["prompt_tokens"]

    assert prompt_tokens > 50, prompt_tokens
    assert fake.calls == [], "generate não deveria ter sido chamado"
    assert overflow["status"] == "context_overflow"
    assert overflow["raw_response"] is None
    assert overflow["predicted_sql"] is None
    assert overflow["effective_max_new_tokens"] is None
    assert overflow["exact_match"] is False
    assert overflow["execution_match"] is False

    # 2. Orçamento logo abaixo do mínimo também é overflow.
    below, fake = evaluate_with_limit(spider, tokenizer, prompt_tokens + 127)
    assert fake.calls == [] and below["status"] == "context_overflow"

    # 3. Orçamento entre o mínimo e 256: max_new_tokens = orçamento.
    fitted, fake = evaluate_with_limit(spider, tokenizer, prompt_tokens + 200)
    assert len(fake.calls) == 1
    assert fake.calls[0]["max_new_tokens"] == 200, fake.calls[0]
    assert fitted["status"] == "ok"
    assert fitted["effective_max_new_tokens"] == 200
    assert fitted["predicted_sql"] == "SELECT count(*) FROM singer;"
    assert fitted["execution_match"] is True

    # 4. Orçamento folgado: max_new_tokens limitado a 256, GEN_CONFIG intacto.
    _, fake = evaluate_with_limit(spider, tokenizer, prompt_tokens + 5000)
    assert fake.calls[0]["max_new_tokens"] == 256
    assert pipeline.GEN_CONFIG["max_new_tokens"] == 256

    # 5. Resumo: (a) conta o overflow como falha, (b) o exclui.
    summary = summarize_results([overflow, fitted])
    assert summary["execution_accuracy"] == 0.5
    assert summary["execution_accuracy_fit"] == 1.0
    assert summary["n_fit"] == 1
    assert summary["n_context_overflow"] == 1
    assert summary["context_overflow_rate"] == 0.5
    assert summary["error_taxonomy"]["context_overflow"] == 1
    assert summary["error_taxonomy"]["correct"] == 1

    # 6. compare_conditions: só o índice que coube nas duas condições.
    with tempfile.TemporaryDirectory() as tmp:
        def run(results):
            return {"run_config": {"model": MODEL_NAME}, "summary": {}, "results": results}

        def r(index, status, match):
            return {"index": index, "question": f"q{index}", "status": status,
                    "execution_match": match, "exact_match": match}

        a = run([r(0, "ok", True), r(1, "context_overflow", False), r(2, "ok", False)])
        b = run([r(0, "ok", True), r(1, "ok", True), r(2, "context_overflow", False)])
        path_a, path_b = os.path.join(tmp, "a.json"), os.path.join(tmp, "b.json")
        json.dump(a, open(path_a, "w"))
        json.dump(b, open(path_b, "w"))

        c = compare_conditions.compare(path_a, path_b)
        assert c["n_common"] == 1
        assert c["ex_a"] == 1.0 and c["ex_b"] == 1.0

    print(
        f"OK: overflow sem chamar generate (prompt de {prompt_tokens} tokens), "
        f"max_new_tokens por chamada, resumo (a)/(b) e compare_conditions."
    )


if __name__ == "__main__":
    main()
