from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from config import MODEL_NAME

def load_model():
    print("Carregando tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Carregando modelo...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )

    return tokenizer, model