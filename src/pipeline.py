import gc
import torch

from model_loader import load_model
from sql_utils import extract_sql


def generate_sql(prompt, model_name):

    tokenizer, model = load_model(model_name)

    # Modelos Instruct/Chat (Qwen2.5-Instruct, TinyLlama-Chat) respondem melhor
    # e com menos texto solto quando o prompt é formatado com o chat template
    # do próprio modelo, em vez de texto puro concatenado.
    if tokenizer.chat_template is not None:
        messages = [{"role": "user", "content": prompt}]
        input_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
    else:
        input_text = prompt

    inputs = None
    outputs = None

    try:
        inputs = tokenizer(
            input_text,
            return_tensors="pt"
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=200,
                do_sample=True,          # necessário para 'temperature' ter efeito
                temperature=0.2,         # com do_sample=False isso era ignorado
                pad_token_id=tokenizer.eos_token_id
            )

        generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

        raw_response = tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        )

        return extract_sql(raw_response)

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