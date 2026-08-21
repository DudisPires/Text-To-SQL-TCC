from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

print("Carregando tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)

print("Carregando modelo...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto"
)

print("Modelo carregado com sucesso!")