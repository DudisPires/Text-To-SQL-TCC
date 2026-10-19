import gc
import os
import time
import torch

from model_loader import load_model
from sql_utils import extract_sql


# Decodificação greedy para avaliação determinística. Os valores são passados
# explicitamente porque o generation_config de alguns modelos (ex: Qwen2.5)
# já vem com do_sample=True, temperature/top_p/top_k e repetition_penalty=1.05,
# e os kwargs de generate() têm prioridade sobre ele.
GEN_CONFIG = {
    "do_sample": False,
    "max_new_tokens": 256,
    "temperature": None,
    "top_p": None,
    "top_k": None,
    "repetition_penalty": 1.0,
}


# "legacy": prompt único em texto, chat template só com mensagem de usuário,
# sem prefill e sem stop -- idêntico às rodadas anteriores.
# "model_specific": instrução no system (modelos de chat) ou prompt de
# completion terminando em "SQL:\n" (modelos base), com prefill e stop em ";".
PROMPT_FORMATS = ("legacy", "model_specific")

PROMPT_FORMAT = os.environ.get("EVAL_PROMPT_FORMAT", "model_specific")

if PROMPT_FORMAT not in PROMPT_FORMATS:
    raise ValueError(
        f"EVAL_PROMPT_FORMAT inválido: {PROMPT_FORMAT!r} "
        f"(use um de {PROMPT_FORMATS})"
    )

PREFILL = "SELECT"

STOP_STRINGS = [";"]


def print_generation_config(model_name):
    """
    Imprime o generation_config padrão do modelo e o efetivo após aplicar
    GEN_CONFIG, para conferir que nada sobrescreve a configuração greedy.
    """

    _, model = load_model(model_name)

    print("model.generation_config (padrão do modelo):")
    print(model.generation_config)

    effective_config, _ = model._prepare_generation_config(None, **GEN_CONFIG)

    print("generation_config efetivo (com GEN_CONFIG):")
    print(effective_config)


def build_model_input(tokenizer, prompt):
    """
    Aplica o invólucro de formato ao conteúdo do prompt.

    prompt: texto único (formato "legacy") ou dict {"instruction", "user"}
    de PromptBuilder.build_parts (formato "model_specific").
    """

    if PROMPT_FORMAT == "legacy":

        # Modelos Instruct/Chat (Qwen2.5-Instruct, TinyLlama-Chat) respondem
        # melhor e com menos texto solto quando o prompt é formatado com o
        # chat template do próprio modelo, em vez de texto puro concatenado.
        if tokenizer.chat_template is not None:
            messages = [{"role": "user", "content": prompt}]
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )

        return prompt

    if tokenizer.chat_template is not None:

        messages = [
            {"role": "system", "content": prompt["instruction"]},
            {"role": "user", "content": prompt["user"]},
        ]
        input_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

    else:

        # Modelo base (Phi-2): prompt no estilo completion.
        input_text = (
            f"{prompt['instruction']}\n\n"
            f"{prompt['user']}\n\n"
            f"SQL:\n"
        )

    return input_text + PREFILL


def generate_sql(prompt, model_name):
    """
    Retorna um dict com:
    - sql: SQL extraída;
    - raw_response: apenas os tokens gerados, sem o prompt (e sem o prefill);
    - prompt: texto final enviado ao modelo, incluindo o prefill;
    - generation_time_s: tempo de geração da amostra.
    """

    tokenizer, model = load_model(model_name)

    input_text = build_model_input(tokenizer, prompt)

    if PROMPT_FORMAT == "model_specific":
        stop_kwargs = {"stop_strings": STOP_STRINGS, "tokenizer": tokenizer}
        prefill = PREFILL
    else:
        stop_kwargs = {}
        prefill = ""

    inputs = None
    outputs = None

    try:
        inputs = tokenizer(
            input_text,
            return_tensors="pt"
        ).to(model.device)

        start = time.perf_counter()

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                **GEN_CONFIG,
                **stop_kwargs,
                pad_token_id=tokenizer.eos_token_id
            )

        generation_time_s = time.perf_counter() - start

        generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

        raw_response = tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        )

        return {
            "sql": extract_sql(raw_response, prefill=prefill),
            "raw_response": raw_response,
            "prompt": input_text,
            "generation_time_s": generation_time_s,
        }

    finally:
        # Libera tensores intermediários e cache CUDA mesmo se a geração falhar
        # no meio -- sem isso, o uso de VRAM cresce gradualmente ao longo de
        # muitas chamadas sucessivas, podendo levar a CUDA out of memory ou
        # deixar o contexto CUDA em estado inconsistente para chamadas futuras.
        if inputs is not None:
            del inputs
        if outputs is not None:
            del outputs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
