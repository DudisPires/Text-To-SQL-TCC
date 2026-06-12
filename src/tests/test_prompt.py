from pipeline import generate_sql
from database import run_query

def main():
    print("\n=== TESTE TEXT-to-SQL ===\n")

    question = input("Pergunta: ")

    sql = generate_sql(question)

    print("\nSQL gerado:")
    print(sql)

    print("\nResultado:")
    result = run_query(sql)
    print(result)


if __name__ == "__main__":
    main()