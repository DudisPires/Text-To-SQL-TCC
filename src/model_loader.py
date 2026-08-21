from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

_MODEL_CACHE = {}


def load_model(model_name):
    """
    Carrega tokenizer e modelo HuggingFace, reutilizando instâncias já
    carregadas para evitar recarregar o mesmo modelo do disco a cada
    chamada -- essencial ao avaliar dezenas/centenas de exemplos do Spider.
    """

    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    print(f"Carregando modelo: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )

    _MODEL_CACHE[model_name] = (tokenizer, model)
    return tokenizer, model


def unload_model(model_name):
    """
    Remove um modelo do cache e libera VRAM. Útil ao alternar entre
    modelos num loop de avaliação com pouca VRAM disponível (ex: 8GB).
    """
    if model_name in _MODEL_CACHE:
        tokenizer, model = _MODEL_CACHE.pop(model_name)
        del model
        del tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()