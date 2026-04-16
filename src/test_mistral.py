from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "mistralai/Mistral-7B-Instruct-v0.2"

print("Carregando tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)

print("Carregando modelo...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    torch_dtype="auto"
)

print("Modelo carregado!")