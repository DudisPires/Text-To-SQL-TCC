import sqlite3
import os


class SQLiteExecutor:
    """
    Resolve um db_id do Spider para o arquivo .sqlite correspondente e
    executa SQL com tratamento de erro, garantindo que uma query inválida
    nunca derrube uma avaliação em lote.
    """

    def __init__(self, databases_root: str, timeout_seconds: float = 5.0):
        self.databases_root = databases_root
        self.timeout_seconds = timeout_seconds

    def _db_path(self, db_id: str) -> str:
        path = os.path.join(self.databases_root, db_id, f"{db_id}.sqlite")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Banco não encontrado para db_id='{db_id}': {path}"
            )
        return path

    def execute(self, db_id: str, sql: str):
        """
        Retorna (result, error).
        result: lista de tuplas em caso de sucesso, None em caso de falha.
        error: None em caso de sucesso, mensagem da exceção em caso de falha.
        """
        path = self._db_path(db_id)

        try:
            conn = sqlite3.connect(path, timeout=self.timeout_seconds)
            cursor = conn.cursor()
            cursor.execute(sql)
            result = cursor.fetchall()
            conn.close()
            return result, None

        except sqlite3.Error as e:
            return None, str(e)

        except Exception as e:
            return None, f"Erro inesperado: {str(e)}"
