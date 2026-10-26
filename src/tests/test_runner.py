"""
Testes da execução retomável (experiments.runner e experiments.run_queue),
sem GPU: modelo falso e tokenizer real do Qwen em cache, só zero-shot (sem
modelo de embeddings).

a) interromper no meio e retomar produz o mesmo JSON final que rodar direto;
b) estender de N=5 para N=10 mantém as 5 primeiras amostras idênticas;
c) a ordem fixa dá os mesmos primeiros índices em duas execuções;
d) com EVAL_TIME_BUDGET_MIN=0 a fila encerra sem gerar nada;
e) retomada com run_config diferente é recusada sem --force-resume;
f) SIGINT durante uma amostra salva o JSON sem corromper o arquivo;
+  git_dirty só considera arquivos rastreados de src/;
+  a fila resolve os caminhos pela raiz do repositório, de qualquer cwd.

Uso (a partir de src/):
    HF_HUB_CACHE=../hf_cache HF_HUB_OFFLINE=1 ../venv/bin/python tests/test_runner.py
"""

import copy
import csv
import json
import os
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC_DIR)

import torch
from transformers import AutoTokenizer

import pipeline
from experiments import paths, run_queue, runner


MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
SPEC = runner.RunSpec(MODEL_NAME, "model_specific", 0)
GIT = runner.GitState("commit-a", False, ())
TIMING_FIELDS = ("generation_time_s", "sample_time_s")


class FakeModel:

    device = "cpu"

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.config = SimpleNamespace(max_position_embeddings=32768)
        self.calls = 0
        self.on_call = None

    def generate(self, input_ids, **kwargs):
        self.calls += 1
        if self.on_call:
            self.on_call(self.calls)
        # Resposta determinística que depende do prompt.
        n = input_ids.shape[1]
        completion = f" count(*) FROM singer WHERE {n} = {n};"
        new_ids = self.tokenizer(
            completion, add_special_tokens=False, return_tensors="pt"
        )["input_ids"]
        return torch.cat([input_ids, new_ids], dim=1)


def run_config(n, git=GIT, **overrides):
    config = runner.build_run_config(
        SPEC, n, seed=42, order_seed=42, split="dev",
        few_shot_split="train_spider", git=git,
    )
    config.update(overrides)
    return config


def controller():
    return runner.StopController(budget_min=60, elapsed_s=0, log=lambda *a: None)


def run(ctx, path, n, ctrl=None, config=None, force=False):
    return runner.run_configuration(
        ctx.spider, SPEC, n, config or run_config(n), path, ctx.order,
        ctrl or controller(), force_resume=force, log=lambda *a: None,
    )


def strip_timing(data):
    data = copy.deepcopy(data)
    for r in data["results"]:
        for key in TIMING_FIELDS:
            r.pop(key, None)
    return data


def test_a_interrupt_and_resume(ctx, tmp):
    direct = os.path.join(tmp, "a_direct", "run.json")
    resumed = os.path.join(tmp, "a_resumed", "run.json")

    run(ctx, direct, 6)

    ctrl = controller()
    ctx.fake.on_call = lambda calls: setattr(ctrl, "reason", ctrl.INTERRUPTED) if calls == 3 else None
    ctx.fake.calls = 0
    outcome = run(ctx, resumed, 6, ctrl=ctrl)
    ctx.fake.on_call = None
    assert outcome["done_now"] == 3 and not outcome["complete"], outcome
    assert len(runner.load_run(resumed)["results"]) == 3

    outcome = run(ctx, resumed, 6)
    assert outcome["done_before"] == 3 and outcome["done_now"] == 3 and outcome["complete"]

    assert strip_timing(runner.load_run(direct)) == strip_timing(runner.load_run(resumed))
    print("  a) interrompido em 3/6 e retomado == rodada direta")


def test_b_extend(ctx, tmp):
    path = os.path.join(tmp, "b", "run.json")

    run(ctx, path, 5)
    first = runner.load_run(path)["results"]

    ctx.fake.calls = 0
    outcome = run(ctx, path, 10)
    assert ctx.fake.calls == 5 and outcome["done_before"] == 5

    data = runner.load_run(path)
    assert len(data["results"]) == 10
    assert data["results"][:5] == first, "as 5 primeiras amostras mudaram"
    assert [r["index"] for r in data["results"]] == ctx.order[:10]
    assert data["run_config"]["n_samples"] == 10
    assert data["run_config_history"][-1]["changed"] == ["n_samples"]
    print("  b) N=5 -> N=10: 5 primeiras idênticas, só 5 gerações novas")


def test_c_fixed_order(ctx, tmp):
    n_dev = len(ctx.spider.dataset.dataset)
    order = runner.question_order(n_dev, 42)

    assert order == runner.question_order(n_dev, 42)
    assert sorted(order) == list(range(n_dev)) and order != list(range(n_dev))
    assert runner.question_order(n_dev, 7) != order

    for name in ("c1", "c2"):
        run(ctx, os.path.join(tmp, name, "run.json"), 4)
    first = [r["index"] for r in runner.load_run(os.path.join(tmp, "c1", "run.json"))["results"]]
    second = [r["index"] for r in runner.load_run(os.path.join(tmp, "c2", "run.json"))["results"]]
    assert first == second == order[:4], (first, second, order[:4])
    print(f"  c) ordem fixa: primeiros índices {first} nas duas execuções")


def test_d_zero_budget_queue(ctx, tmp):
    manifest = os.path.join(tmp, "d_queue.json")
    log_path = os.path.join(tmp, "d_session_log.csv")
    runs_root = os.path.join(tmp, "d_runs")

    with open(manifest, "w") as f:
        json.dump({"phases": ["A"], "entries": [{
            "phase": "A", "model": MODEL_NAME, "format": "model_specific",
            "k": 0, "strategy": "none", "schema": "simple", "n_target": 3,
        }]}, f)

    calls = []
    original = (runner.load_model, runner.build_spider)
    runner.load_model = lambda *a, **k: calls.append("load_model") or True
    runner.build_spider = lambda *a, **k: calls.append("build_spider")
    os.environ["EVAL_TIME_BUDGET_MIN"] = "0"
    ctx.fake.calls = 0
    try:
        code = run_queue.main([
            "--manifest", manifest, "--runs-root", runs_root, "--session-log", log_path,
        ])
    finally:
        runner.load_model, runner.build_spider = original
        os.environ.pop("EVAL_TIME_BUDGET_MIN")

    assert code == 0
    assert calls == [] and ctx.fake.calls == 0, calls
    assert not os.path.exists(runs_root)
    with open(log_path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and rows[0]["stop_reason"] == "limite_de_tempo", rows
    assert json.loads(rows[0]["samples_by_config"]) == {}
    print("  d) EVAL_TIME_BUDGET_MIN=0: nada carregado nem gerado; sessão registrada")


def test_e_config_mismatch(ctx, tmp):
    path = os.path.join(tmp, "e", "run.json")
    run(ctx, path, 2)
    before = runner.load_run(path)

    other_commit = run_config(3, git=runner.GitState("commit-b", False, ()))
    try:
        run(ctx, path, 3, config=other_commit)
    except runner.ResumeRefused as e:
        assert "git_commit" in str(e) and "--force-resume" in str(e)
    else:
        raise AssertionError("retomada com git_commit diferente deveria ser recusada")
    assert runner.load_run(path) == before, "arquivo alterado por uma retomada recusada"

    outcome = run(ctx, path, 3, config=other_commit, force=True)
    data = runner.load_run(path)
    assert outcome["done_now"] == 1 and len(data["results"]) == 3
    assert data["run_config"]["git_commit"] == "commit-b"
    assert data["run_config_history"][-1]["forced"] == ["git_commit"]

    for essential in ({"seed": 7}, {"order_seed": 1}, {"min_gen_budget": 64}):
        try:
            run(ctx, path, 4, config=run_config(4, git=runner.GitState("commit-b", False, ()), **essential), force=True)
        except runner.ResumeRefused as e:
            assert "essenciais" in str(e)
        else:
            raise AssertionError(f"campo essencial {essential} deveria impedir a retomada")
    print("  e) git_commit diferente: recusado sem --force-resume; campos essenciais: sempre recusado")


def test_f_sigint(ctx, tmp):
    path = os.path.join(tmp, "f", "run.json")
    ctrl = controller()
    ctrl.install_signals()

    ctx.fake.calls = 0
    ctx.fake.on_call = lambda calls: os.kill(os.getpid(), signal.SIGINT) if calls == 2 else None
    try:
        outcome = run(ctx, path, 5, ctrl=ctrl)
    finally:
        ctx.fake.on_call = None
        ctrl.restore_signals()

    assert ctrl.reason == ctrl.INTERRUPTED
    assert outcome["done_now"] == 2, outcome
    with open(path) as f:
        data = json.load(f)  # JSON íntegro
    assert len(data["results"]) == 2
    assert not os.path.exists(path + ".tmp")
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    print("  f) SIGINT na 2ª amostra: amostra terminada, JSON íntegro com 2 resultados")


def test_git_dirty(tmp):
    repo = os.path.join(tmp, "git_repo")
    os.makedirs(os.path.join(repo, "src"))

    def git(*args):
        subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "test")
    for name in ("src/a.py", "README.md"):
        with open(os.path.join(repo, name), "w") as f:
            f.write("x = 1\n")
    git("add", ".")
    git("commit", "-q", "-m", "init")

    state = runner.git_state(repo)
    assert state.dirty is False and state.untracked_src == ()

    os.makedirs(os.path.join(repo, "results"))
    with open(os.path.join(repo, "results", "novo.json"), "w") as f:
        f.write("{}")
    assert runner.git_state(repo).dirty is False, "arquivo novo em results/ não suja"

    with open(os.path.join(repo, "src", "novo.py"), "w") as f:
        f.write("")
    state = runner.git_state(repo)
    assert state.dirty is False and state.untracked_src == ("src/novo.py",)

    with open(os.path.join(repo, "README.md"), "a") as f:
        f.write("y = 2\n")
    assert runner.git_state(repo).dirty is False, "só src/ entra no git_dirty"

    with open(os.path.join(repo, "src", "a.py"), "a") as f:
        f.write("y = 2\n")
    assert runner.git_state(repo).dirty is True, "editar arquivo rastreado de src/ suja"
    print("  git_dirty: limpo/novo em results/ -> False; novo em src/ -> aviso; edição em src/ -> True")


def test_paths_from_other_cwd(tmp):
    top = subprocess.run(
        ["git", "-C", SRC_DIR, "rev-parse", "--show-toplevel"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()

    env = dict(os.environ, PYTHONPATH=SRC_DIR, EVAL_TIME_BUDGET_MIN="0")
    env.pop("EVAL_RUNS_ROOT", None)
    log_path = os.path.join(tmp, "cwd_session_log.csv")
    proc = subprocess.run(
        [sys.executable, "-m", "experiments.run_queue", "--session-log", log_path],
        cwd=tempfile.gettempdir(), env=env, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert f"Manifesto:   {os.path.join(top, 'src', 'experiments', 'queue.json')}" in proc.stdout
    assert f"Resultados:  {os.path.join(top, 'results', 'runs')}" in proc.stdout
    assert paths.repo_root() == top
    print(f"  cwd={tempfile.gettempdir()}: manifesto e resultados resolvidos em {top}")


def main():

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    fake = FakeModel(tokenizer)
    pipeline.load_model = lambda model_name: (tokenizer, fake)

    spider = runner.build_spider(with_few_shot=False, seed=42)
    spider.model_name = MODEL_NAME
    ctx = SimpleNamespace(
        spider=spider,
        fake=fake,
        order=runner.question_order(len(spider.dataset.dataset), 42),
    )

    with tempfile.TemporaryDirectory() as tmp:
        test_a_interrupt_and_resume(ctx, tmp)
        test_b_extend(ctx, tmp)
        test_c_fixed_order(ctx, tmp)
        test_d_zero_budget_queue(ctx, tmp)
        test_e_config_mismatch(ctx, tmp)
        test_f_sigint(ctx, tmp)
        test_git_dirty(tmp)
        test_paths_from_other_cwd(tmp)

    print("OK: todos os testes do runner passaram.")


if __name__ == "__main__":
    main()
