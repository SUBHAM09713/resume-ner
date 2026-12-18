import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def f1_chart(res, path):
    path.parent.mkdir(exist_ok=True)
    types = [t for t in res["gold_spans_by_type"]]
    types.sort(key=lambda t: res["roberta"]["strict"][t]["f1"])
    y = range(len(types))
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=120)
    ax.barh([i + 0.2 for i in y], [res["roberta"]["strict"][t]["f1"] for t in types], 0.4,
            label="fine-tuned RoBERTa", color="#2a6fb0")
    ax.barh([i - 0.2 for i in y], [res["baseline"]["strict"][t]["f1"] for t in types], 0.4,
            label="rules + dictionary", color="#bbbbbb")
    ax.set_yticks(list(y))
    ax.set_yticklabels([f"{t} (n={res['gold_spans_by_type'][t]})" for t in types], fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("entity F1, exact span match (5-fold CV, 200 resumes)")
    ax.grid(axis="x", alpha=.3)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
