from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


def load_model(model_name):
    """
    Carrega tokenizer e modelo HuggingFace.
    """

    print(f"Carregando modelo: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )

    return tokenizer, model