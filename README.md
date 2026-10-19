# Text-to-SQL — Projeto de IC

Projeto de Iniciação Científica que avalia **LLMs pequenos e abertos** (até ~3B parâmetros) na tarefa de **Text-to-SQL**: converter perguntas em linguagem natural em consultas SQL executáveis. O foco é medir como estratégias de *prompting* com exemplos (few-shot) afetam a qualidade das consultas geradas.

## Como funciona

1. Uma pergunta do benchmark **Spider** (split `dev`) é combinada com o schema do banco correspondente em um prompt.
2. Opcionalmente, o prompt recebe *k* exemplos (pergunta → SQL) retirados do split `train`, escolhidos por uma de duas estratégias:
   - **random**: seleção aleatória;
   - **similarity**: os exemplos mais parecidos com a pergunta, por similaridade de cosseno entre embeddings (`all-MiniLM-L6-v2`).
3. O modelo gera o SQL, que é executado no banco SQLite e comparado ao SQL de referência.

**Métricas:**
- **Exact Match**: comparação textual normalizada.
- **Execution Accuracy**: compara os resultados da execução, sem considerar a ordem das linhas.

## Estrutura

```
src/
  evaluate.py          # varredura de modelos × nº de shots × estratégia
  spider_files/        # leitura do Spider, montagem do prompt, banco de exemplos few-shot e pipeline
  model_loader.py      # carregamento/descarregamento dos modelos (Hugging Face)
  sqlite_executor.py   # execução das consultas
  metrics.py           # Exact Match e Execution Accuracy
  plot_results.py      # consolida os resultados em CSV e gera gráficos
  inutilizado/         # código de versões anteriores do pipeline
data/
  custom/academia/     # banco SQLite próprio, pequeno, para testes controlados
  datasets/            # Spider e WikiSQL (não versionados)
results/               # resultados de cada varredura (JSON, CSV e gráficos)
```

## Como rodar

```bash
pip install -r requirements.txt
```

```bash
python src/evaluate.py
```

Os parâmetros da varredura (`MODELS`, `SHOT_SETTINGS`, `FEW_SHOT_STRATEGIES`, `N_SAMPLES`) e os caminhos do Spider ficam no início de `src/evaluate.py`. Os resultados são salvos em `results/fewshot_sweep_<N>samples/`.

## Progresso

- [x] Banco de testes próprio (academia) e primeiros testes com vários modelos
- [x] Pipeline integrado ao Spider, com execução e avaliação automáticas
- [x] Testes iniciais com Phi-2, TinyLlama-1.1B e Qwen2.5-3B: o Qwen se destacou e virou o modelo principal
- [x] Few-shot aleatório e por similaridade semântica
- [x] Varredura de 0, 1, 3, 4 e 6 shots e geração automática de gráficos
- [ ] Avaliar o conjunto `dev` completo (hoje: 100 amostras)
- [ ] Adotar o avaliador oficial do Spider (Exact Match estrutural)
- [ ] Análise de erros e novas estratégias de prompt e de modelos

### Resultados parciais — Qwen2.5-3B-Instruct, 100 amostras do Spider dev

| Shots | Estratégia | Exact Match | Execution Acc. |
|------:|------------|------------:|---------------:|
| 0 | — | 0.07 | 0.58 |
| 1 | random | 0.04 | **0.60** |
| 1 | similarity | 0.08 | 0.51 |
| 3 | random | 0.10 | 0.52 |
| 3 | similarity | 0.12 | 0.53 |
| 4 | random | 0.09 | 0.54 |
| 4 | similarity | 0.15 | 0.44 |
| 6 | random | 0.12 | 0.55 |
| 6 | similarity | **0.17** | 0.51 |

**Observação até aqui:** mais exemplos, sobretudo os escolhidos por similaridade, aproximam o *formato* do SQL gerado da referência (Exact Match sobe de 0.07 para 0.17). Isso, porém, não melhorou a Execution Accuracy, que fica entre 0.44 e 0.60. Com 100 amostras, essas diferenças ainda estão dentro da variação esperada.
