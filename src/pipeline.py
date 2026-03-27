import torch
from model_loader import load_model
from prompts import text_to_sql_prompt

# Carrega modelo uma vez só
tokenizer, model = load_model()


def generate_sql(question):
    prompt = text_to_sql_prompt(question)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        temperature=0.2
    )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Extrai apenas SQL (heurística simples)
    if "SQL:" in response:
        return response.split("SQL:")[-1].strip()

    return response.strip()