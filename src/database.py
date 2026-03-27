import sqlite3
from config import DB_PATH

def run_query(query):
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()

        cursor.execute(query)
        result = cursor.fetchall()

        conn.close()
        return result

    except Exception as e:
        return f"Erro ao executar SQL: {e}"