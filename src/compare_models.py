from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from database import run_query


MODELS = {
    "Phi-2": "microsoft/phi-2",
    "TinyLlama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "Mistral": "mistralai/Mistral-7B-Instruct-v0.2"
}


def build_prompt(question):
    return f"""
    You are an expert in SQL.
    
    Return ONLY SQL
    Do not explain anything
    Use correct JOINs

    Tables:
    students(id, name, age)
    courses(id, name)
    enrollments(id, student_id, course_id, grade)


    Question:
    {question}

    Return ONLY the SQL query.
    SQL:
    """


def generate(model_name, prompt):
    print(f"\n🔹 Carregando {model_name}...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    outputs = model.generate(
    **inputs,
    max_new_tokens=200,
    temperature=0.2
    )

    input_length = inputs["input_ids"].shape[1]

    generated_tokens = outputs[0][input_length:]

    response = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    return response

def main():
    question = "Liste os alunos com média de notas maior que 8 em mais de um curso."

    prompt = build_prompt(question)

    print("\n==============================")
    print("PERGUNTA:")
    print(question)
    print("==============================")

    for name, model_path in MODELS.items():
        try:
            output = generate(model_path, prompt)

            print(f"\n================ {name} ================")
            print("Resultado: \n")
            print(output)

            resultado = run_query(output)
            print("Aplicando query no banco de dados \n")
            print(resultado)


        except Exception as e:
            print(f"\n❌ Erro com {name}: {e}")


if __name__ == "__main__":
    main()