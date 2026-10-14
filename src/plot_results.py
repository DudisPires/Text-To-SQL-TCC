
import json
import os

import matplotlib.pyplot as plt
import pandas as pd


def generate_plots(results_dir):
    # Os JSONs são salvos diretamente em results_dir.
    raw_dir = results_dir

    plots_dir = os.path.join(results_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    all_results = []

    for filename in os.listdir(raw_dir):
        # Ignora arquivos que não sejam resultados individuais.
        if (
            not filename.endswith(".json")
            or filename == "summary_all_runs.json"
        ):
            continue

        filepath = os.path.join(raw_dir, filename)

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        summary = data.get("summary", {})

        if not summary:
            continue

        all_results.append(summary)

    if not all_results:
        print("Nenhum resultado individual encontrado.")
        return

    df = pd.DataFrame(all_results)

    # Salva a tabela consolidada.
    csv_path = os.path.join(
        results_dir,
        "summary_all_runs.csv"
    )

    df.to_csv(csv_path, index=False, encoding="utf-8")

    metrics = [
        ("exact_match_accuracy", "Exact Match"),
        ("execution_accuracy", "Execution Accuracy"),
    ]

    for model in df["model"].unique():
        model_df = df[df["model"] == model]

        model_slug = model.replace("/", "_")

        for metric, label in metrics:
            plt.figure(figsize=(9, 5))

            for strategy in ["random", "similarity"]:
                strategy_df = model_df[
                    model_df["few_shot_strategy"] == strategy
                ].sort_values("n_shots")

                # Inclui apenas os resultados da estratégia atual.
                if not strategy_df.empty:
                    plt.plot(
                        strategy_df["n_shots"],
                        strategy_df[metric] * 100,
                        marker="o",
                        label=strategy
                    )

            # Usa o zero-shot como referência comum às estratégias.
            zero_shot = model_df[model_df["n_shots"] == 0]

            if not zero_shot.empty:
                baseline = zero_shot.iloc[0]

                plt.scatter(
                    [0],
                    [baseline[metric] * 100],
                    marker="*",
                    s=180,
                    label="zero-shot",
                    zorder=5
                )

            plt.title(f"{label} - {model}")
            plt.xlabel("Número de exemplos (*shots*)")
            plt.ylabel(f"{label} (%)")
            plt.xticks(sorted(model_df["n_shots"].unique()))
            plt.ylim(0, 100)
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()

            plot_path = os.path.join(
                plots_dir,
                f"{model_slug}_{metric}.png"
            )

            plt.savefig(plot_path, dpi=150)
            plt.close()

            print(f"Gráfico salvo: {plot_path}")

    print(f"\nCSV consolidado salvo: {csv_path}")
    print(f"Gráficos salvos em: {plots_dir}")
