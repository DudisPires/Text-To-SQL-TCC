# Inventário dos resultados

- Código de análise e resultados: commit `05f1786` (branch `reeval-final`); os `run.json` foram gerados até o commit `db179f3` (ver a coluna "commit da última sessão").
- Gerado em: 2026-11-13
- Número de `run.json` em `results/runs/`: **30**
- Ordem das perguntas: permutação fixa do dev (`order_seed=42`); N = as N primeiras da permutação.
- Métricas finais: reavaliação offline (`results/reeval/`, versão `reeval-v2.0`).
- Tag: **`resultados-v1`**, no commit que atualiza este inventário (logo após `05f1786`).

## Configurações

"Commit da última sessão" vem do `run_config` (sessões anteriores ficam em `run_config_history`). "Feitas" = amostras concluídas (sem `pipeline_error`); `pipeline_error` são as amostras sem SQL gravada (ver `results/reeval/pipeline_errors.csv`).

| # | modelo | formato | k | estratégia | N | amostras no run | feitas | overflow | pipeline_error | commit da última sessão | git_dirty |
|---:|---|---|---:|---|---:|---:|---:|---:|---:|---|---|
| 1 | Phi-2 | legacy | 0 | nenhuma | 300 | 300 | 300 | 0 | 0 | `db179f3` | False |
| 2 | Phi-2 | model_specific | 0 | nenhuma | 1034 | 1034 | 1032 | 0 | 2 | `db179f3` | False |
| 3 | Phi-2 | model_specific | 1 | aleatoria | 500 | 500 | 499 | 1 | 1 | `db179f3` | False |
| 4 | Phi-2 | model_specific | 1 | similaridade | 500 | 500 | 499 | 0 | 1 | `db179f3` | False |
| 5 | Phi-2 | model_specific | 2 | aleatoria | 500 | 500 | 499 | 13 | 1 | `db179f3` | False |
| 6 | Phi-2 | model_specific | 2 | similaridade | 500 | 500 | 500 | 13 | 0 | `db179f3` | False |
| 7 | Phi-2 | model_specific | 3 | aleatoria | 500 | 500 | 499 | 37 | 1 | `db179f3` | False |
| 8 | Phi-2 | model_specific | 3 | similaridade | 500 | 500 | 499 | 73 | 1 | `db179f3` | False |
| 9 | Qwen2.5-3B | legacy | 0 | nenhuma | 300 | 300 | 300 | 0 | 0 | `db179f3` | False |
| 10 | Qwen2.5-3B | model_specific | 0 | nenhuma | 1034 | 1034 | 1032 | 0 | 2 | `db179f3` | False |
| 11 | Qwen2.5-3B | model_specific | 1 | aleatoria | 500 | 500 | 498 | 0 | 2 | `db179f3` | False |
| 12 | Qwen2.5-3B | model_specific | 1 | similaridade | 500 | 500 | 499 | 0 | 1 | `db179f3` | False |
| 13 | Qwen2.5-3B | model_specific | 3 | aleatoria | 500 | 500 | 499 | 0 | 1 | `db179f3` | False |
| 14 | Qwen2.5-3B | model_specific | 3 | similaridade | 500 | 500 | 498 | 0 | 2 | `db179f3` | False |
| 15 | Qwen2.5-3B | model_specific | 4 | aleatoria | 500 | 500 | 499 | 0 | 1 | `db179f3` | False |
| 16 | Qwen2.5-3B | model_specific | 4 | similaridade | 500 | 500 | 499 | 0 | 1 | `db179f3` | False |
| 17 | Qwen2.5-3B | model_specific | 6 | aleatoria | 500 | 500 | 499 | 0 | 1 | `db179f3` | False |
| 18 | Qwen2.5-3B | model_specific | 6 | similaridade | 500 | 500 | 499 | 0 | 1 | `db179f3` | False |
| 19 | Qwen2.5-3B | model_specific | 8 | aleatoria | 500 | 500 | 499 | 0 | 1 | `db179f3` | False |
| 20 | Qwen2.5-3B | model_specific | 8 | similaridade | 500 | 500 | 499 | 0 | 1 | `db179f3` | False |
| 21 | Qwen2.5-3B | model_specific | 10 | aleatoria | 500 | 500 | 499 | 0 | 1 | `db179f3` | False |
| 22 | Qwen2.5-3B | model_specific | 10 | similaridade | 500 | 500 | 499 | 0 | 1 | `db179f3` | False |
| 23 | TinyLlama-1.1B | legacy | 0 | nenhuma | 300 | 300 | 300 | 0 | 0 | `db179f3` | False |
| 24 | TinyLlama-1.1B | model_specific | 0 | nenhuma | 1034 | 1034 | 1033 | 0 | 1 | `db179f3` | False |
| 25 | TinyLlama-1.1B | model_specific | 1 | aleatoria | 500 | 500 | 500 | 2 | 0 | `db179f3` | False |
| 26 | TinyLlama-1.1B | model_specific | 1 | similaridade | 500 | 500 | 500 | 1 | 0 | `db179f3` | False |
| 27 | TinyLlama-1.1B | model_specific | 2 | aleatoria | 500 | 500 | 499 | 14 | 1 | `db179f3` | False |
| 28 | TinyLlama-1.1B | model_specific | 2 | similaridade | 500 | 500 | 500 | 36 | 0 | `db179f3` | False |
| 29 | TinyLlama-1.1B | model_specific | 3 | aleatoria | 500 | 500 | 499 | 47 | 1 | `db179f3` | False |
| 30 | TinyLlama-1.1B | model_specific | 3 | similaridade | 500 | 500 | 500 | 84 | 0 | `db179f3` | False |

Total: 16002 amostras, 15976 feitas, 321 com overflow, 26 com pipeline_error.

## Arquivos versionados em `results/`

Pelas regras do `.gitignore` (tudo em `results/` é ignorado, exceto estes):

- `results/INVENTARIO.md`
- `results/context_budget.csv`
- `results/context_budget_by_db.csv`
- `results/context_budget_maxdb.csv`
- `results/context_overflow_breakdown.csv`
- `results/figures/F1_ex_por_k.csv`
- `results/figures/F1_ex_por_k.pdf`
- `results/figures/F1_ex_por_k.png`
- `results/figures/F2_overflow_por_k.csv`
- `results/figures/F2_overflow_por_k.pdf`
- `results/figures/F2_overflow_por_k.png`
- `results/figures/F3_taxonomia.csv`
- `results/figures/F3_taxonomia.pdf`
- `results/figures/F3_taxonomia.png`
- `results/figures/F4_qwen_ex_em.csv`
- `results/figures/F4_qwen_ex_em.pdf`
- `results/figures/F4_qwen_ex_em.png`
- `results/reeval/em_oficial_por_nivel.csv`
- `results/reeval/erros_mensagens.csv`
- `results/reeval/erros_outros_top10.csv`
- `results/reeval/extracao_legacy.csv`
- `results/reeval/extracao_legacy_mudancas.csv`
- `results/reeval/manifesto.json`
- `results/reeval/pairwise.csv`
- `results/reeval/pipeline_errors.csv`
- `results/reeval/relatorio_consistencia.txt`
- `results/reeval/resumo.csv`
- `results/reeval/resumo_300.csv`
- `results/reeval/resumo_500.csv`

Não versionados: `results/runs/` (os `run.json`), `results/reeval/reeval_*.json`, `em_oficial*.json`, `em_oficial_exemplos_qwen.md`, logs e arquivos de sessão.
