"""
Caminhos do repositório, resolvidos a partir da raiz do git -- nunca do
diretório atual nem de um número fixo de pastas acima do __file__.
"""

import functools
import os
import subprocess


@functools.lru_cache(maxsize=None)
def repo_root():
    """
    Raiz do repositório: `git rev-parse --show-toplevel` executado na pasta
    deste arquivo; se o git não estiver disponível, sobe a partir do __file__
    até encontrar uma pasta (ou arquivo, em worktrees) ".git".
    """

    here = os.path.dirname(os.path.abspath(__file__))

    try:
        top = subprocess.run(
            ["git", "-C", here, "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, check=True
        ).stdout.strip()
        if top:
            return top
    except (OSError, subprocess.CalledProcessError):
        pass

    current = here
    while True:
        if os.path.exists(os.path.join(current, ".git")):
            return current
        parent = os.path.dirname(current)
        if parent == current:
            raise RuntimeError(
                f"Raiz do repositório não encontrada a partir de {here}"
            )
        current = parent


def results_dir():

    return os.path.join(repo_root(), "results")


def runs_root():
    """
    Uma pasta por configuração fica aqui. EVAL_RUNS_ROOT permite trocar a
    raiz (ex: testes ou rodadas de verificação).
    """

    return os.environ.get("EVAL_RUNS_ROOT") or os.path.join(results_dir(), "runs")


def session_log_path():

    return os.path.join(results_dir(), "session_log.csv")


def queue_manifest_path():

    return os.path.join(repo_root(), "src", "experiments", "queue.json")


def spider_dir():

    return os.path.join(repo_root(), "data", "datasets", "archive", "spider")
