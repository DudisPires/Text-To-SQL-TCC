# Text-to-SQL — Projeto de IC

Avaliação de **LLMs pequenos e abertos** (Qwen2.5-3B-Instruct, Phi-2 e TinyLlama-1.1B-Chat) na tarefa
de **Text-to-SQL** no benchmark **Spider** (split `dev`, 1034 perguntas). O estudo mede o efeito de:

- **formato do prompt**: `legacy` (texto único) x `model_specific` (instrução no *system* ou prompt de
  *completion*, com *prefill* `SELECT` e parada em `;`);
- **few-shot**: *k* exemplos do `train`, escolhidos de forma **aleatória** ou por **similaridade**
  (embeddings `all-MiniLM-L6-v2`);
- **estouro de contexto**: amostras cujo prompt não deixa orçamento de geração não são truncadas,
  recebem `context_overflow` e contam como falha.

Métricas: acurácia de execução (EX, multiconjunto de linhas; a ordem só importa com `ORDER BY` externo
na referência), Exact Match textual (v1 e v2) e o **Exact Set Match oficial do Spider**, além de uma
taxonomia de erros (`correct`, `wrong_result`, `sql_invalid`, `context_overflow`, `pipeline_error`).
Os números finais vêm sempre da **reavaliação offline** (`analysis.reeval`), não dos valores gravados
durante a geração.

## Estrutura

```
src/
  experiments/      fila de experimentos retomável (runner, run_queue, queue_status, queue.json)
  analysis/         reavaliação, EM oficial, extração, figuras, amostras de erros e relatórios
  tests/            testes sem GPU (scripts simples; rode tests/run_all.sh)
  spider_files/     leitura do Spider, montagem do prompt e banco de exemplos few-shot
  pipeline.py       formatos de prompt, geração e regra de overflow
  metrics.py, sqlite_executor.py, sql_utils.py, model_loader.py, evaluate.py
  inutilizado/      código de versões anteriores (não usado)
data/               Spider e bancos próprios (não versionado)
results/
  runs/<slug>/run.json   uma pasta por configuração (não versionado)
  reeval/                reavaliação offline: resumos, comparações pareadas, EM oficial
  figures/               F1..F4 (PNG 300 dpi, PDF e CSV com os valores plotados)
  INVENTARIO.md          configurações, commit e arquivos versionados
```

O `<slug>` é `<modelo>__<formato>__k<k>__<estratégia>__schema-simple__maxdb-none`, por exemplo
`Qwen_Qwen2.5-3B-Instruct__model_specific__k6__similarity__schema-simple__maxdb-none`. Cada `run.json`
traz o `run_config`, um resumo e um registro por amostra (`index` original do dev, SQL prevista, saída
bruta, status). As amostras seguem uma permutação fixa do dev (`order_seed=42`): "N amostras" são as N
primeiras dessa permutação.

## Instalação

```bash
python -m venv venv && venv/bin/pip install -r requirements.txt
```

Passo único para o avaliador oficial (recurso de tokenização do nltk):

```bash
venv/bin/python -c "import nltk; nltk.download('punkt_tab')"
```

## Gerar os runs (GPU)

A geração roda em sessões curtas e retomáveis pela fila `src/experiments/queue.json`. Instruções
completas (rodar, parar, retomar, status): [src/experiments/README_queue.md](src/experiments/README_queue.md).

## Reproduzir as análises (sem GPU)

Com os `run.json` em `results/runs/` e o nltk configurado, a partir de `src/`:

```bash
cd src && bash analysis/reproduzir.sh
```

O script executa, nesta ordem (com `HF_HUB_CACHE=../hf_cache HF_HUB_OFFLINE=1` e sem GPU):

1. `python -m analysis.reeval`: reexecuta previsão e referência de cada amostra e gera
   `results/reeval/` (resumos, `pairwise.csv`, erros, relatório de consistência, manifesto);
2. `python -m analysis.official_em`: EM oficial (com sanidade gold x gold = 100%) e EX/EM por nível de
   dificuldade; reescreve os resumos com `EM_oficial`;
3. `python -m analysis.legacy_extraction`: sensibilidade do extrator de SQL (legacy x model_specific);
4. `python -m analysis.figures`: figuras F1–F4 e seus CSVs em `results/figures/`.

Amostras de uma configuração e categoria, de forma determinística:

```bash
cd src && ../venv/bin/python -m analysis.sample_errors --model qwen --format model_specific \
    --k 0 --strategy none --category wrong_result --n 8 --seed 1 --md ../amostras.md
```

Testes (sem GPU): `cd src && bash tests/run_all.sh`.

## Avaliador oficial do Spider

`analysis.official_em` importa `evaluation.py` e `process_sql.py` do clone do repositório oficial em
`data/datasets/spider/` (<https://github.com/taoyds/spider>, commit `b7b5b8c`, licença Apache-2.0),
sem modificações. Previsões que o analisador oficial não interpreta (ex.: alias de coluna com `AS`)
contam como "não casou", como no `evaluate()` oficial, e são contadas em `n_nao_interpretadas`.

## O que é versionado em `results/`

- `results/reeval/*.csv`, `results/reeval/manifesto.json`, `results/reeval/relatorio_consistencia.txt`;
- `results/figures/*.png`, `*.pdf` e `*.csv`;
- `results/context_*.csv` (orçamento de contexto) e `results/INVENTARIO.md`.

Não são versionados: `results/runs/` (os `run.json`), `results/reeval/reeval_*.json` e os demais JSON,
logs e arquivos de sessão.
