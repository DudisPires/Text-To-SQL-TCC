from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_name = "microsoft/phi-2"

print("Carregando tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)

print("Caminho do tokenizer:")
print(tokenizer.name_or_path)

model = AutoModelForCausalLM.from_pretrained(model_name)

print("Caminho do modelo:")
print(model.name_or_path)

print("Carregando modelo...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)

prompt = "You are an expert SQL generator.\n\nDatabase schema:\n\nstudents(\n    id INTEGER,\n    name TEXT,\n    age INTEGER\n)\n\ncourses(\n    id INTEGER,\n    name TEXT,\n    credits INTEGER\n)\n\nenrollments(\n    student_id INTEGER,\n    course_id INTEGER,\n    grade REAL\n)\n\nQuestion:\nListe o nome dos alunos que estão matriculados em mais de um curso e cuja média das notas é maior que 8. Mostre também a média das notas desses alunos.\n\nGenerate only a valid SQLite SQL query.\n\nSQL:"

inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

outputs = model.generate(**inputs, max_new_tokens=100)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))