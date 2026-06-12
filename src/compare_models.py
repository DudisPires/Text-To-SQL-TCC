from pipeline import generate_sql
from database import run_query

MODELS = {
    "Phi-2": "microsoft/phi-2",
    "TinyLlama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "Mistral": "mistralai/Mistral-7B-Instruct-v0.2"
}


def main():

    question = (
        "Liste os alunos com média de notas maior que 8 em mais de um curso."
    )

    print("\nPergunta:")
    print(question)

    for model_name, model_path in MODELS.items():

        print(f"\n========== {model_name} ==========")

        try:

            sql = generate_sql(
                question,
                model_path
            )

            print("\nSQL Gerada:")
            print(sql)

            result = run_query(sql)

            print("\nResultado:")
            print(result)

        except Exception as e:

            print(f"Erro: {e}")


if __name__ == "__main__":
    main()