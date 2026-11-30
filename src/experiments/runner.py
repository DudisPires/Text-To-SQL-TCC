"""
Núcleo de execução retomável da avaliação, usado por evaluate.py e por
experiments.run_queue.

- Ordem fixa: as perguntas do dev são processadas numa permutação com
  order_seed; N significa "os N primeiros da permutação". O "index" salvo é
  sempre o índice original do dev.json (as seeds do few-shot dependem dele).
- Uma pasta por configuração (modelo, formato, k, estratégia, schema,
  max_per_db), sem o N no caminho: estender o N reaproveita o mesmo arquivo.
- Retomada: os índices já concluídos são pulados, desde que o run_config
  existente seja compatível (ver check_resume).
- Parada limpa: SIGINT/SIGTERM e o orçamento de tempo terminam a amostra
  atual, salvam o JSON (escrita atômica) e encerram.

Geração, prompts, regra de overflow e métricas não são alterados aqui.
"""

import gc
import json
import os
import random
import signal
import subprocess
import time
import traceback
from dataclasses import dataclass

import transformers

import pipeline
from metrics import summarize_results
from model_loader import unload_model
from spider_files import spider_pipeline

from experiments import paths


SCHEMAS = ("simple",)

# Campos que precisam ser iguais para retomar; diferença aqui nunca é aceita.
ESSENTIAL_FIELDS = (
    "model",
    "prompt_format",
    "n_shots",
    "few_shot_strategy",
    "max_per_db",
    "seed",
    "gen_config",
    "order_seed",
    "split",
    "min_gen_budget",
)

# Pode diferir livremente (estender o N é o caso normal).
FREE_FIELDS = ("n_samples",)

# Tempo mínimo restante para começar a carregar um novo modelo.
MIN_SECONDS_TO_LOAD_MODEL = 5 * 60


class ResumeRefused(Exception):
    """O run_config existente não permite retomar a configuração."""


# ---------------------------------------------------------------------------
# Configuração e caminhos


@dataclass(frozen=True)
class RunSpec:

    model: str
    prompt_format: str
    n_shots: int
    strategy: str = "none"
    schema: str = "simple"
    max_per_db: int = None

    def __post_init__(self):
        if self.prompt_format not in pipeline.PROMPT_FORMATS:
            raise ValueError(f"Formato desconhecido: {self.prompt_format!r}")
        if self.schema not in SCHEMAS:
            raise ValueError(f"Schema desconhecido: {self.schema!r} (use {SCHEMAS})")
        if self.n_shots == 0 and self.strategy != "none":
            raise ValueError("k=0 não tem estratégia: use strategy='none'")
        if self.n_shots > 0 and self.strategy not in ("random", "similarity"):
            raise ValueError(f"Estratégia desconhecida: {self.strategy!r}")

    @property
    def model_slug(self):
        return self.model.replace("/", "_")

    @property
    def slug(self):
        maxdb = "none" if self.max_per_db is None else str(self.max_per_db)
        return (
            f"{self.model_slug}__{self.prompt_format}__k{self.n_shots}"
            f"__{self.strategy}__schema-{self.schema}__maxdb-{maxdb}"
        )

    @property
    def pipeline_strategy(self):
        # Zero-shot não usa estratégia; repassa o padrão de evaluate_sample ("random").
        return "random" if self.strategy == "none" else self.strategy


def config_path(spec, runs_root=None, results_dir=None):
    """
    Padrão: <runs_root>/<slug>/run.json (uma pasta por configuração).
    Compatibilidade (EVAL_RESULTS_DIR explícito): <results_dir>/<modelo>_<k>shot_<estratégia>.json.
    """

    if results_dir:
        return os.path.join(
            results_dir, f"{spec.model_slug}_{spec.n_shots}shot_{spec.strategy}.json"
        )

    return os.path.join(runs_root or paths.runs_root(), spec.slug, "run.json")


def question_order(n_questions, order_seed):
    """Permutação fixa dos índices do dev."""

    order = list(range(n_questions))
    random.Random(order_seed).shuffle(order)
    return order


def split_name(path):

    return os.path.splitext(os.path.basename(path))[0]


def build_run_config(spec, n_target, *, seed, order_seed, split, few_shot_split, git):

    return {
        "seed": seed,
        "gen_config": pipeline.GEN_CONFIG,
        "prompt_format": spec.prompt_format,
        "min_gen_budget": pipeline.MIN_GEN_BUDGET,
        "max_per_db": spec.max_per_db,
        "model": spec.model,
        "n_shots": spec.n_shots,
        "few_shot_strategy": spec.strategy,
        "schema": spec.schema,
        "split": split,
        "few_shot_split": few_shot_split,
        "order_seed": order_seed,
        "n_samples": n_target,
        "transformers_version": transformers.__version__,
        "git_commit": git.commit,
        "git_dirty": git.dirty,
    }


# ---------------------------------------------------------------------------
# Git


@dataclass(frozen=True)
class GitState:

    commit: str
    dirty: bool
    untracked_src: tuple


def git_state(repo_dir=None):
    """
    git_dirty considera só arquivos rastreados dentro de src/
    (git status --porcelain --untracked-files=no -- src). Arquivos novos não
    rastreados em src/ não sujam a rodada, mas são listados para aviso.
    """

    repo_dir = repo_dir or paths.repo_root()

    def git(*args):
        return subprocess.run(
            ["git", "-C", repo_dir, *args],
            capture_output=True, text=True, check=True
        ).stdout

    try:
        commit = git("rev-parse", "HEAD").strip()
        dirty = bool(git("status", "--porcelain", "--untracked-files=no", "--", "src").strip())
        untracked = tuple(
            line for line in git(
                "ls-files", "--others", "--exclude-standard", "--", "src"
            ).splitlines() if line
        )
    except (OSError, subprocess.CalledProcessError):
        return GitState(None, None, ())

    return GitState(commit, dirty, untracked)


def report_git_state(git, log=print):

    if git.dirty:
        log("!" * 78)
        log("!! AVISO: git_dirty=True -- há alterações não commitadas em arquivos")
        log(f"!! rastreados de src/. O commit {git.commit} NÃO representa o código")
        log("!! desta rodada.")
        log("!" * 78)

    if git.untracked_src:
        log(
            f"Aviso: {len(git.untracked_src)} arquivo(s) novo(s) não rastreado(s) em src/ "
            f"(não marcam a rodada como suja): {', '.join(git.untracked_src)}"
        )


# ---------------------------------------------------------------------------
# Parada: sinais e orçamento de tempo


def process_elapsed_s():
    """Segundos desde o início do processo (Linux: /proc), ou 0."""

    try:
        with open("/proc/self/stat") as f:
            start_ticks = int(f.read().rsplit(")", 1)[1].split()[19])
        with open("/proc/uptime") as f:
            uptime = float(f.read().split()[0])
        return max(0.0, uptime - start_ticks / os.sysconf("SC_CLK_TCK"))
    except (OSError, ValueError, IndexError):
        return 0.0


class StopController:
    """
    Decide quando parar: sinal recebido (SIGINT/SIGTERM) ou orçamento de
    tempo esgotado. O orçamento conta desde o início do processo.
    """

    INTERRUPTED = "interrompida"
    TIME_LIMIT = "limite_de_tempo"

    def __init__(self, budget_min, clock=time.monotonic, elapsed_s=None, log=print):
        self.clock = clock
        self.log = log
        elapsed = process_elapsed_s() if elapsed_s is None else elapsed_s
        self.deadline = clock() - elapsed + budget_min * 60
        self.reason = None
        self._previous_handlers = {}

    def install_signals(self):
        for signum in (signal.SIGINT, signal.SIGTERM):
            self._previous_handlers[signum] = signal.signal(signum, self._handle)

    def restore_signals(self):
        for signum, handler in self._previous_handlers.items():
            signal.signal(signum, handler)
        self._previous_handlers = {}

    def _handle(self, signum, frame):
        if self.reason == self.INTERRUPTED:
            # Segundo sinal: aborta na hora (o último JSON salvo continua íntegro).
            raise KeyboardInterrupt
        self.reason = self.INTERRUPTED
        self.log(
            f"\nSinal {signal.Signals(signum).name} recebido: terminando a amostra "
            f"atual e salvando. (Repita para abortar imediatamente.)"
        )

    def remaining_s(self):
        return self.deadline - self.clock()

    def should_stop(self):
        if self.reason is None and self.remaining_s() <= 0:
            self.reason = self.TIME_LIMIT
            self.log("\nOrçamento de tempo esgotado: encerrando.")
        return self.reason is not None

    def can_load_model(self):
        if self.should_stop():
            return False
        if self.remaining_s() < MIN_SECONDS_TO_LOAD_MODEL:
            self.reason = self.TIME_LIMIT
            self.log(
                f"\nRestam {self.remaining_s() / 60:.1f} min (< "
                f"{MIN_SECONDS_TO_LOAD_MODEL // 60} min): não carrego outro modelo."
            )
            return False
        return True


# ---------------------------------------------------------------------------
# Modelo e formato


def set_prompt_format(prompt_format):
    """
    O formato é lido de EVAL_PROMPT_FORMAT na importação de pipeline.py, e
    spider_pipeline guarda uma cópia do nome. Para rodar formatos diferentes
    no mesmo processo, os dois módulos são atualizados antes de cada
    configuração; o código de prompt em si não muda.
    """

    if prompt_format not in pipeline.PROMPT_FORMATS:
        raise ValueError(f"Formato desconhecido: {prompt_format!r}")

    pipeline.PROMPT_FORMAT = prompt_format
    spider_pipeline.PROMPT_FORMAT = prompt_format


def load_model(model_name, controller):
    """Carrega o modelo (e imprime o generation_config), se houver tempo."""

    if not controller.can_load_model():
        return False

    pipeline.print_generation_config(model_name)
    return True


def free_gpu_memory(model_name):

    try:
        unload_model(model_name)
    except Exception:
        print(f"Aviso: falha ao descarregar {model_name}.")
        print(traceback.format_exc())

    gc.collect()

    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def spider_paths():

    spider = paths.spider_dir()

    return {
        "dataset_path": os.path.join(spider, "dev.json"),
        "tables_path": os.path.join(spider, "tables.json"),
        "databases_root": os.path.join(spider, "database"),
        "few_shot_source_path": os.path.join(spider, "train_spider.json"),
    }


def build_spider(with_few_shot, seed):
    """
    SpiderPipeline do dev. O banco de exemplos (e os embeddings) só é
    montado se alguma configuração tiver k > 0. O model_name é trocado por
    configuração; o construtor não carrega modelo de geração.
    """

    p = spider_paths()

    return spider_pipeline.SpiderPipeline(
        dataset_path=p["dataset_path"],
        tables_path=p["tables_path"],
        databases_root=p["databases_root"],
        model_name=None,
        few_shot_source_path=p["few_shot_source_path"] if with_few_shot else None,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Resultados: leitura, retomada e escrita


def save_json(path, data):
    """Grava em arquivo temporário e só então renomeia (escrita atômica)."""

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = path + ".tmp"

    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    os.replace(tmp_path, path)


def load_run(path):

    if not os.path.exists(path):
        return None

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def config_diff(old, new, fields):

    return {
        key: (old.get(key, "<ausente>"), new.get(key, "<ausente>"))
        for key in fields
        if old.get(key, "<ausente>") != new.get(key, "<ausente>")
    }


def check_resume(old_config, new_config, force_resume=False, log=print):
    """
    Campos essenciais diferentes: nunca retoma. Outros campos diferentes
    (ex: git_commit): só com force_resume. n_samples pode diferir.
    Retorna as diferenças aceitas (para o histórico).
    """

    essential = config_diff(old_config, new_config, ESSENTIAL_FIELDS)
    if essential:
        raise ResumeRefused(
            "run_config incompatível nos campos essenciais; não é possível retomar:\n"
            + "\n".join(f"  {k}: existente={a!r} novo={b!r}" for k, (a, b) in essential.items())
        )

    others = sorted(
        (set(old_config) | set(new_config)) - set(ESSENTIAL_FIELDS) - set(FREE_FIELDS)
    )
    different = config_diff(old_config, new_config, others)

    if different and not force_resume:
        raise ResumeRefused(
            "run_config diferente da rodada existente; use --force-resume para retomar mesmo assim:\n"
            + "\n".join(f"  {k}: existente={a!r} novo={b!r}" for k, (a, b) in different.items())
        )

    if different:
        log("AVISO: retomando com --force-resume apesar de: " + ", ".join(different))

    if old_config.get("git_dirty"):
        log("AVISO: a rodada existente foi gerada com git_dirty=True.")

    return different


def done_indices(results):
    """Índices concluídos (pipeline_error não conta: é repetido na retomada)."""

    return {r["index"] for r in results if not r.get("error")}


def count_done(data, order, n_target):
    """Quantos dos N primeiros da permutação já estão concluídos no JSON."""

    if not data:
        return 0

    done = done_indices(data["results"])
    return sum(1 for index in order[:n_target] if index in done)


def run_configuration(
    spider,
    spec,
    n_target,
    run_config,
    path,
    order,
    controller,
    force_resume=False,
    log=print,
):
    """
    Avalia os N primeiros índices de `order` para `spec`, pulando os já
    concluídos e salvando o JSON a cada amostra. Para quando o controller
    mandar (sinal ou tempo), sempre depois de terminar a amostra atual.

    Retorna {"done_before", "done_now", "done_total", "complete"}.
    """

    existing = load_run(path)
    history = []
    by_index = {}

    if existing is not None:
        accepted = check_resume(existing["run_config"], run_config, force_resume, log)
        history = existing.get("run_config_history", [])
        changed = config_diff(
            existing["run_config"], run_config, sorted(set(existing["run_config"]) | set(run_config))
        )
        if changed:
            history = history + [{
                "previous": existing["run_config"],
                "changed": sorted(changed),
                "forced": sorted(accepted),
            }]
        by_index = {r["index"]: r for r in existing["results"]}

    position = {index: p for p, index in enumerate(order)}
    targets = order[:n_target]
    done = done_indices(by_index.values())
    pending = [index for index in targets if index not in done]
    done_before = len(targets) - len(pending)

    log(
        f"\n--- {spec.slug} | alvo N={n_target} | feitas={done_before} "
        f"| pendentes={len(pending)} ---"
    )

    set_prompt_format(spec.prompt_format)
    if spider.few_shot_bank is not None:
        spider.few_shot_bank.max_per_db = spec.max_per_db
    elif spec.n_shots > 0:
        raise ValueError("k > 0 requer o banco de exemplos few-shot no SpiderPipeline.")

    def save():
        results = sorted(by_index.values(), key=lambda r: position.get(r["index"], len(order)))
        data = {
            "run_config": run_config,
            "summary": {
                "model": spec.model,
                "n_shots": spec.n_shots,
                "few_shot_strategy": spec.strategy,
                "n_samples_planned": n_target,
                **summarize_results(results),
            },
            "results": results,
        }
        if history:
            data["run_config_history"] = history
        save_json(path, data)

    done_now = 0

    for index in pending:

        if controller.should_stop():
            break

        start = time.perf_counter()

        try:
            result = spider.evaluate_sample(
                index,
                n_shots=spec.n_shots,
                few_shot_strategy=spec.pipeline_strategy,
            )
        except Exception as e:
            result = {
                "index": index,
                "status": "pipeline_error",
                "error": str(e),
                "error_type": type(e).__name__,
                "traceback": traceback.format_exc(),
            }
            label = f"ERRO ({type(e).__name__}): {str(e)[:120]}"
        else:
            if result["status"] == "context_overflow":
                label = f"OVERFLOW ({result['prompt_tokens']}/{result['context_limit']} tokens)"
            elif result.get("execution_match"):
                label = "OK"
            else:
                label = "FAIL"

        result["sample_time_s"] = time.perf_counter() - start
        by_index[index] = result
        done_now += 1

        save()

        log(
            f"[{done_before + done_now}/{n_target}] idx={index} {label} - "
            f"{result.get('question', '')[:60]}"
        )

    done_total = done_before + sum(
        1 for index in pending if index in by_index and not by_index[index].get("error")
    )

    return {
        "done_before": done_before,
        "done_now": done_now,
        "done_total": done_total,
        "complete": done_total >= len(targets),
    }
