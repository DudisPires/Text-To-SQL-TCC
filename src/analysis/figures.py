"""
Figuras do capítulo de resultados, a partir de results/reeval/ (nunca dos
valores gravados durante a geração).

Gera em results/figures/: F1..F4 em PNG (300 dpi) e PDF (vetorial), cada uma
com um CSV dos valores plotados e um rodapé (linhas "#") com N, o conjunto de
perguntas e as amostras excluídas.

Uso (a partir de src/):
    ../venv/bin/python -m analysis.figures
"""

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from analysis import reeval  # noqa: E402

FIG_DIR = os.path.join(reeval.REPO_ROOT, "results", "figures")
FIGSIZE = (6.3, 3.6)  # 16 cm de largura

# Cores fixas por estratégia, métrica e categoria, iguais em todas as figuras.
STRATEGY_STYLE = {
    "aleatoria": {"color": "#2a78d6", "marker": "o", "label": "Aleatória", "ls": "-"},
    "similaridade": {"color": "#eb6834", "marker": "s", "label": "Similaridade", "ls": "-"},
}
METRIC_STYLE = {
    "EX_v2": {"color": "#1baf7a", "marker": "o", "label": "EX", "ls": "-"},
    "EM_v1": {"color": "#eda100", "marker": "v", "label": "EM v1 (textual)", "ls": ":"},
    "EM_v2": {"color": "#e87ba4", "marker": "^", "label": "EM v2 (textual tolerante)", "ls": "--"},
    "EM_oficial": {"color": "#6250d6", "marker": "D", "label": "EM oficial (Spider)", "ls": "-."},
}
CATEGORY_STYLE = {
    "correct": {"color": "#2a78d6", "hatch": "", "label": "Correta"},
    "wrong_result": {"color": "#eb6834", "hatch": "//", "label": "Resultado errado"},
    "sql_invalid": {"color": "#1baf7a", "hatch": "..", "label": "SQL inválida"},
    "context_overflow": {"color": "#eda100", "hatch": "xx", "label": "Estouro de contexto"},
    "pipeline_error": {"color": "#e87ba4", "hatch": "\\\\", "label": "Erro de pipeline"},
}
MODELS = ("Qwen2.5-3B", "Phi-2", "TinyLlama-1.1B")
INK = "#2b2b2b"
MUTED = "#6b6b6b"
GRID = "#e4e4e0"

plt.rcParams.update({
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "lines.linewidth": 1.6,
    "lines.markersize": 5,
    "pdf.fonttype": 42,
    "figure.dpi": 100,
})


# ---------------------------------------------------------------------------
# Dados


def read_csv(name):

    with open(os.path.join(reeval.OUT_DIR, name), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(line for line in f if not line.startswith("#"))]
    for r in rows:
        r["k"] = int(r["k"])
        r["n"] = int(r["n"])
    return rows


def num(v):

    return float(v) if v not in ("", None) else None


def pick(rows, model, fmt="model_specific", k=None, strategy=None):

    out = [r for r in rows if r["modelo"] == model and r["formato"] == fmt]
    if k is not None:
        out = [r for r in out if r["k"] == k]
    if strategy is not None:
        out = [r for r in out if r["estrategia"] == strategy]
    return sorted(out, key=lambda r: r["k"])


def write_table(name, rows, fields, footer):

    path = os.path.join(FIG_DIR, f"{name}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: reeval.fmt(r.get(k)) for k in fields})
        for line in footer:
            f.write(f"# {line}\n")


def save(fig, name):

    fig.savefig(os.path.join(FIG_DIR, f"{name}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, f"{name}.pdf"), bbox_inches="tight")
    plt.close(fig)


def pct_axis(ax):

    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


def excluded_footer(rows, conjunto):

    ns = sorted({r["n"] for r in rows})
    gold_err = sum(int(r.get("n_gold_error") or 0) for r in rows)
    over = sum(int(r.get("context_overflow") or 0) for r in rows)
    pe = sum(int(r.get("pipeline_error") or 0) for r in rows)
    return [
        f"N por configuração = {', '.join(map(str, ns))}; conjunto de perguntas = {conjunto}",
        f"excluídas do denominador (gold com erro) = {gold_err} no total",
        f"não excluídas, contadas como falha: context_overflow = {over}, "
        f"pipeline_error sem SQL gravada = {pe} (soma das configurações plotadas)",
        "fonte: results/reeval/ (reavaliação offline, métrica " + reeval.METRIC_VERSION + ")",
    ]


# ---------------------------------------------------------------------------
# F1: EX por k, aleatória x similaridade


def figure_f1(r500):

    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE, sharey=False)
    table = []
    for ax, model in zip(axes, MODELS):
        base = pick(r500, model, k=0)[0]
        ex0 = num(base["EX_v2"])
        ax.axhline(ex0, color=MUTED, ls="--", lw=1.0, zorder=1)
        table.append({"modelo": model, "estrategia": "nenhuma", "k": 0, "n": base["n"],
                      "EX_v2": ex0, "ic95_inf": num(base["EX_v2_ic95_inf"]),
                      "ic95_sup": num(base["EX_v2_ic95_sup"]), "n_gold_error": base["n_gold_error"]})
        offset = {"aleatoria": -0.12, "similaridade": 0.12}
        for strategy, st in STRATEGY_STYLE.items():
            rows = [r for r in pick(r500, model, strategy=strategy) if r["k"] > 0]
            ks = [r["k"] + offset[strategy] for r in rows]
            ex = [num(r["EX_v2"]) for r in rows]
            lo = [e - num(r["EX_v2_ic95_inf"]) for e, r in zip(ex, rows)]
            hi = [num(r["EX_v2_ic95_sup"]) - e for e, r in zip(ex, rows)]
            ax.errorbar(ks, ex, yerr=[lo, hi], color=st["color"], marker=st["marker"],
                        ls=st["ls"], capsize=2, elinewidth=0.8, zorder=3,
                        markeredgecolor="white", markeredgewidth=0.6)
            for r in rows:
                table.append({"modelo": model, "estrategia": strategy, "k": r["k"], "n": r["n"],
                              "EX_v2": num(r["EX_v2"]), "ic95_inf": num(r["EX_v2_ic95_inf"]),
                              "ic95_sup": num(r["EX_v2_ic95_sup"]), "n_gold_error": r["n_gold_error"]})
        kmax = max(r["k"] for r in pick(r500, model))
        ax.set_xticks(sorted({r["k"] for r in pick(r500, model) if r["k"] > 0}))
        ax.set_xlim(0.4, kmax + 0.6)
        ax.set_title(model)
        ax.set_xlabel("k (exemplos)")
        pct_axis(ax)
    axes[0].set_ylabel("Acurácia de execução (EX)")
    handles = [Line2D([], [], color=s["color"], marker=s["marker"], ls=s["ls"], label=s["label"])
               for s in STRATEGY_STYLE.values()]
    handles.append(Line2D([], [], color=MUTED, ls="--", lw=1.0, label="Zero-shot (k=0)"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "F1_ex_por_k")
    write_table("F1_ex_por_k", table,
                ["modelo", "estrategia", "k", "n", "EX_v2", "ic95_inf", "ic95_sup", "n_gold_error"],
                excluded_footer([r for r in r500 if r["formato"] == "model_specific"],
                                "500 primeiras perguntas da permutação (order_seed=42)")
                + ["barras de erro: intervalo de Wilson de 95%; deslocamento horizontal de ±0,12 só para legibilidade"])


# ---------------------------------------------------------------------------
# F2: overflow por k


def figure_f2(r500):

    models = ("Phi-2", "TinyLlama-1.1B")
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, sharey=True)
    table = []
    for ax, model in zip(axes, models):
        k0 = pick(r500, model, k=0)[0]
        for strategy, st in STRATEGY_STYLE.items():
            rows = [k0] + [r for r in pick(r500, model, strategy=strategy) if r["k"] > 0]
            ks = [r["k"] for r in rows]
            ov = [num(r["taxa_overflow"]) for r in rows]
            ax.plot(ks, ov, color=st["color"], marker=st["marker"], ls=st["ls"],
                    markeredgecolor="white", markeredgewidth=0.6, label=st["label"])
            ax.annotate(f"{ov[-1]:.1%}".replace(".", ","), (ks[-1], ov[-1]), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=7.5, color=INK)
            for r in rows:
                table.append({"modelo": model, "estrategia": strategy if r["k"] else "nenhuma",
                              "k": r["k"], "n": r["n"], "n_overflow": r["context_overflow"],
                              "taxa_overflow": num(r["taxa_overflow"])})
        ax.set_xticks(sorted({r["k"] for r in pick(r500, model)}))
        ax.set_title(model)
        ax.set_xlabel("k (exemplos)")
        pct_axis(ax)
    axes[0].set_ylabel("Amostras com estouro de contexto")
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "F2_overflow_por_k")
    write_table("F2_overflow_por_k", table,
                ["modelo", "estrategia", "k", "n", "n_overflow", "taxa_overflow"],
                excluded_footer([r for r in r500 if r["modelo"] in models and r["formato"] == "model_specific"],
                                "500 primeiras perguntas da permutação (order_seed=42)")
                + ["k=0 (sem estratégia) repetido nas duas curvas como ponto de partida"])


# ---------------------------------------------------------------------------
# F3: taxonomia empilhada


def figure_f3(full, r300):

    bars = []
    for model in MODELS:
        z = pick(full, model, k=0)[0]
        bars.append((model, "Todas\n(1034)", z, "1034 (todas)"))
        bars.append((model, "Original\n(300)", pick(r300, model, fmt="legacy", k=0)[0], "300 primeiras"))
        bars.append((model, "Específico\n(300)", pick(r300, model, k=0)[0], "300 primeiras"))

    fig, ax = plt.subplots(figsize=FIGSIZE)
    xs, labels, table = [], [], []
    x = 0.0
    for i, (model, label, row, conj) in enumerate(bars):
        if i and i % 3 == 0:
            x += 0.6
        xs.append(x)
        labels.append(label)
        bottom = 0.0
        for cat, st in CATEGORY_STYLE.items():
            frac = int(row[cat]) / row["n"]
            ax.bar(x, frac, bottom=bottom, width=0.78, color=st["color"], hatch=st["hatch"],
                   edgecolor="white", linewidth=1.0, zorder=3)
            if frac >= 0.06:
                ax.text(x, bottom + frac / 2, f"{frac:.0%}", ha="center", va="center",
                        fontsize=6.5, color="white" if cat in ("correct",) else INK, zorder=4)
            bottom += frac
        table.append({"modelo": model, "configuracao": label.replace("\n", " "), "conjunto": conj,
                      "n": row["n"], **{c: int(row[c]) for c in CATEGORY_STYLE},
                      **{f"pct_{c}": int(row[c]) / row["n"] for c in CATEGORY_STYLE}})
        x += 1.0
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=6.5)
    for j, model in enumerate(MODELS):
        ax.text(sum(xs[3 * j:3 * j + 3]) / 3, -0.2, model, ha="center", va="top",
                transform=ax.get_xaxis_transform(), fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 1)
    pct_axis(ax)
    ax.set_ylabel("Amostras (k=0)")
    ax.grid(False)
    handles = [Patch(facecolor=s["color"], hatch=s["hatch"], edgecolor="white", label=s["label"])
               for s in CATEGORY_STYLE.values()]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=6.8,
               handlelength=1.6, columnspacing=1.0, bbox_to_anchor=(0.5, -0.01))
    fig.text(0.5, 0.075, "Todas (1034) = formato específico nas 1034 perguntas; "
             "Original e Específico = formatos nas 300 primeiras perguntas",
             ha="center", va="bottom", fontsize=6.8, color=MUTED)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    save(fig, "F3_taxonomia")
    write_table("F3_taxonomia", table,
                ["modelo", "configuracao", "conjunto", "n", *CATEGORY_STYLE,
                 *[f"pct_{c}" for c in CATEGORY_STYLE]],
                [
                    "rótulos: Todas = model_specific nas 1034 perguntas; Original = formato legacy; "
                    "Específico = formato model_specific (ambos nas 300 primeiras)",
                    "N = 1034 (zero-shot model_specific, todas as perguntas) e 300 "
                    "(legacy x model_specific, 300 primeiras perguntas da permutação, order_seed=42)",
                    "excluídas: nenhuma (0 golds com erro); pipeline_error = amostras sem SQL gravada, "
                    "mantidas como categoria própria",
                    "fonte: results/reeval/resumo.csv e resumo_300.csv",
                ])


# ---------------------------------------------------------------------------
# F4: Qwen, EX x EM


def figure_f4(r500):

    model = "Qwen2.5-3B"
    metrics = [m for m in METRIC_STYLE if r500 and r500[0].get(m) not in ("", None)]
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, sharey=True)
    table = []
    k0 = pick(r500, model, k=0)[0]
    for ax, (strategy, st_s) in zip(axes, STRATEGY_STYLE.items()):
        rows = [k0] + [r for r in pick(r500, model, strategy=strategy) if r["k"] > 0]
        ks = [r["k"] for r in rows]
        for m in metrics:
            st = METRIC_STYLE[m]
            ax.plot(ks, [num(r[m]) for r in rows], color=st["color"], marker=st["marker"], ls=st["ls"],
                    markeredgecolor="white", markeredgewidth=0.6, label=st["label"])
        for r in rows:
            table.append({"modelo": model, "estrategia": strategy if r["k"] else "nenhuma", "k": r["k"],
                          "n": r["n"], **{m: num(r[m]) for m in metrics},
                          "n_nao_interpretadas": r.get("n_nao_interpretadas")})
        ax.set_xticks(ks)
        ax.set_title(f"Qwen2.5-3B, {st_s['label'].lower()}")
        ax.set_xlabel("k (exemplos)")
        ax.set_ylim(0, 0.7)
        pct_axis(ax)
    axes[0].set_ylabel("Acurácia")
    handles = [Line2D([], [], color=METRIC_STYLE[m]["color"], marker=METRIC_STYLE[m]["marker"],
                      ls=METRIC_STYLE[m]["ls"], label=METRIC_STYLE[m]["label"]) for m in metrics]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "F4_qwen_ex_em")
    write_table("F4_qwen_ex_em", table,
                ["modelo", "estrategia", "k", "n", *metrics, "n_nao_interpretadas"],
                excluded_footer([r for r in r500 if r["modelo"] == model and r["formato"] == "model_specific"],
                                "500 primeiras perguntas da permutação (order_seed=42)")
                + ["EM oficial: previsões não interpretadas pelo analisador oficial contam como não casou "
                   "(não são excluídas); k=0 repetido nos dois painéis"])


def main():

    os.makedirs(FIG_DIR, exist_ok=True)
    full = read_csv("resumo.csv")
    r500 = read_csv("resumo_500.csv")
    r300 = read_csv("resumo_300.csv")
    figure_f1(r500)
    figure_f2(r500)
    figure_f3(full, r300)
    figure_f4(r500)
    for name in sorted(os.listdir(FIG_DIR)):
        print(os.path.join(FIG_DIR, name))


if __name__ == "__main__":
    main()
