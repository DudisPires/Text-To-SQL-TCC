# Fila de experimentos em sessões curtas

A fila roda os experimentos do manifesto [`queue.json`](queue.json) em sessões de
~2 h por dia. Cada sessão pode ser interrompida e retomada no dia seguinte sem
refazer amostras prontas.

Todos os comandos rodam **a partir de `src/`**, como módulos (`python -m ...`).
Os caminhos (`results/runs/`, `queue.json`, `results/session_log.csv`) vêm da
raiz do repositório git, então não dependem do diretório atual. De outra pasta,
basta apontar o `PYTHONPATH` para `src/`.

## Variáveis de ambiente

| Variável | Padrão | Para quê |
|---|---|---|
| `HF_HUB_CACHE` | — | cache dos modelos (`../hf_cache`) |
| `HF_HUB_OFFLINE` | — | `1` para não acessar a rede |
| `EVAL_TIME_BUDGET_MIN` | `110` | orçamento da sessão em minutos, contado do início do processo, incluindo o carregamento dos modelos |
| `EVAL_ORDER_SEED` | `42` | seed da permutação fixa das perguntas do dev |
| `EVAL_RUNS_ROOT` | `results/runs` | raiz das pastas de resultados (útil para testes) |

## Rodar uma sessão

```bash
cd src
HF_HUB_CACHE=../hf_cache HF_HUB_OFFLINE=1 EVAL_TIME_BUDGET_MIN=110 \
  nohup ../venv/bin/python -m experiments.run_queue > ../results/queue_$(date +%Y%m%d_%H%M).log 2>&1 &
echo $! > ../results/queue.pid
```

Para acompanhar o progresso:

```bash
tail -f ../results/queue_*.log
```

A sessão:

- segue as fases na ordem do manifesto (A, B, C1, D1, C2, D2);
- dentro de cada fase, carrega cada modelo uma vez só;
- pula as configurações que já atingiram o N alvo;
- para quando o orçamento acaba, terminando a amostra atual;
- não começa a carregar outro modelo se restarem menos de 5 minutos.

## Parar

```bash
kill -INT $(cat ../results/queue.pid)
```

A sessão termina a amostra atual, salva o JSON e encerra, registrando
`interrompida` no `session_log.csv`. `kill -TERM` faz o mesmo. Um segundo sinal
aborta na hora, e o último JSON salvo continua íntegro, porque a escrita é
atômica (arquivo temporário seguido de renomeação).

## Ver o status (sem GPU)

```bash
../venv/bin/python -m experiments.queue_status
```

O status mostra:

- por configuração: fase, feitas/alvo, % concluído e horas acumuladas;
- os totais por fase;
- as últimas sessões do `results/session_log.csv` (início, fim, duração, motivo da parada e amostras por configuração).

## Retomar no dia seguinte

Rode **o mesmo comando** de "Rodar uma sessão". A fila lê os JSONs existentes e
continua de onde parou.

A retomada só acontece se o `run_config` salvo combinar com o atual:

- **Campos essenciais:** modelo, formato, k, estratégia, `max_per_db`, `seed`, `gen_config`, `order_seed`, `split` e `min_gen_budget`. Se algum difere, a retomada é sempre recusada.
- **Demais campos:** por exemplo `git_commit`, depois de um commit novo. Se algum difere, a retomada é recusada e a diferença é mostrada. Para retomar mesmo assim, use `--force-resume`; a mudança fica registrada em `run_config_history` no JSON:

  ```bash
  HF_HUB_CACHE=../hf_cache HF_HUB_OFFLINE=1 \
    nohup ../venv/bin/python -m experiments.run_queue --force-resume > ../results/queue_$(date +%Y%m%d_%H%M).log 2>&1 &
  ```

- **`n_samples`:** pode diferir. As fases C2 e D2 estendem os mesmos arquivos de C1 e D1, de N=300 para N=500.

Amostras com `pipeline_error` não contam como concluídas e são repetidas na
retomada.

### git_dirty

`git_dirty` é `true` quando há alterações não commitadas em arquivos
**rastreados** dentro de `src/`. Nesse caso a sessão mostra um aviso destacado:
o `git_commit` gravado não representa o código que rodou.

Arquivos novos não rastreados em `src/` só geram um aviso e não sujam a rodada.
Commite-os antes de rodar, para que o commit gravado contenha todo o código.

## Onde ficam os resultados

Cada configuração tem sua pasta, sem o N no nome:

```
results/runs/<modelo>__<formato>__k<k>__<estratégia>__schema-simple__maxdb-none/run.json
```

As perguntas são processadas numa permutação fixa do dev (`EVAL_ORDER_SEED`).
Com N alvo, a fila processa os N primeiros da permutação. O campo `index` de
cada amostra é o índice original do `dev.json`.

## Outros comandos

```bash
# Varredura avulsa (mesma retomada e orçamento de tempo)
HF_HUB_CACHE=../hf_cache HF_HUB_OFFLINE=1 EVAL_MODELS=Qwen/Qwen2.5-3B-Instruct \
  EVAL_SHOT_SETTINGS=0 EVAL_N_SAMPLES=50 ../venv/bin/python evaluate.py

# Comparar duas condições nas perguntas que couberam nas duas
../venv/bin/python -m analysis.compare_conditions DIR_OU_JSON_A DIR_OU_JSON_B

# Orçamento de contexto (sem GPU)
HF_HUB_CACHE=../hf_cache HF_HUB_OFFLINE=1 ../venv/bin/python -m analysis.context_budget_report

# Testes (sem GPU)
HF_HUB_CACHE=../hf_cache HF_HUB_OFFLINE=1 ../venv/bin/python tests/test_runner.py
```

O `evaluate.py` aceita `EVAL_RESULTS_DIR` como modo de compatibilidade (layout
plano antigo, com `summary_all_runs.json` e gráficos).
