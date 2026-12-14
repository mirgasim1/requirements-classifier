"""Build comparison tables and figures from saved experiment results."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE = Path(__file__).resolve().parent
EVIDENCE = BASE.parent

BLUE = "#2D5A76"
ORANGE = "#AB571F"

MODELS = {
    "baseline_svm": "Baseline SVM",
    "tuned_word_fr_nfr_training": "Tuned SVM",
    "semantic_fr_nfr_training": "Frozen + SVM",
    "word_augmented_training": "Tuned SVM + data",
    "semantic_augmented_training": "Frozen + SVM + data",
    "fr_nfr_only": "Fine-tuned",
    "augmented": "Fine-tuned + data",
}

GROUPS = {
    "fr_nfr_test": "FR_NFR test",
    "secreq": "SecReq",
    "promise_plus_heldout_projects": "PROMISE+ reserved projects",
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(rows[0]),
            lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def percent(value):
    return f"{100 * float(value):.2f}"


def pp(value):
    return f"{100 * float(value):+.2f}"


def save_figure(fig, destination):
    fig.savefig(
        destination.with_suffix(".png"),
        dpi=300,
        bbox_inches="tight"
    )
    fig.savefig(destination.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def draw_seed_scores(scores, seeds, destination):
    by_key = {
        (int(row["seed"]), row["model"]): row
        for row in scores
    }

    fig, axes = plt.subplots(
        1, 2,
        figsize=(8.8, 3.7),
        layout="constrained"
    )

    for ax, metric, ylabel in zip(
        axes,
        ("macro_f1", "nfr_recall"),
        ("Macro F1 (%)", "NFR recall (%)")
    ):
        for name, label, colour, marker in [
            ("baseline_svm", "Baseline SVM", BLUE, "o"),
            ("tuned_svm", "Tuned SVM", ORANGE, "s")
        ]:
            values = [
                100 * float(by_key[seed, name][metric])
                for seed in seeds
            ]

            ax.plot(
                range(len(seeds)),
                values,
                label=label,
                color=colour,
                marker=marker
            )

        ax.set_xticks(range(len(seeds)), seeds)
        ax.set(xlabel="Fold seed", ylabel=ylabel)
        ax.grid(axis="y", alpha=0.25)

    axes[0].legend(loc="best", frameon=False)
    save_figure(fig, destination)


def draw_training_curves(histories, selected, destination):
    fig, axes = plt.subplots(
        1, 2,
        figsize=(8.8, 3.7),
        layout="constrained"
    )

    for case, label, colour, marker in [
        ("fr_nfr_only", "FR_NFR-only", BLUE, "o"),
        ("augmented", "With PROMISE+ data", ORANGE, "s")
    ]:
        history = histories[case]

        epochs = [row["epoch"] for row in history]

        losses = [
            row["mean_batch_weighted_loss"]
            for row in history
        ]

        values = [
            row["validation"]["macro_f1"] * 100
            for row in history
        ]

        axes[0].plot(
            epochs, losses,
            color=colour,
            marker=marker,
            label=label
        )

        axes[1].plot(
            epochs, values,
            color=colour,
            marker=marker,
            label=label
        )

        epoch = selected[case]["selected_epochs"]

        axes[1].scatter(
            epoch,
            values[epochs.index(epoch)],
            s=145,
            facecolors="none",
            edgecolors=colour,
            linewidths=1.5,
            zorder=4
        )

    for ax, label in zip(
        axes,
        ("Mean weighted fitting loss", "Validation macro F1 (%)")
    ):
        ax.set_xticks(epochs)
        ax.set(xlabel="Epoch", ylabel=label)
        ax.grid(axis="y", alpha=0.25)

    axes[0].legend(loc="best", frameon=False)
    save_figure(fig, destination)


def review_promises(predictions, review_notes):
    subset = [
        row for row in predictions
        if row["dataset"] == "promise_plus_heldout_projects"
        and row["model"] == "baseline_svm"
    ]

    source = {
        row["source_line"]: row
        for row in read_csv(
            EVIDENCE / "experiment_04/prepared/Promise_plus_partition.csv"
        )
        if row["subset"] == "external_test"
    }

    if (
        {r["source_line"] for r in subset} != set(source)
        or len(subset) != len(source)
    ):
        raise ValueError(
            "Saved baseline predictions do not match "
            "the fixed PROMISE+ test partition."
        )

    for row in subset:
        raw = source[row["source_line"]]

        for field in ("requirement_text", "project_id", "source_label"):
            if row[field] != raw[field]:
                raise ValueError(
                    f"Mismatch in PROMISE+ source field {field}."
                )

        if row["reference_label"] != raw["label"]:
            raise ValueError("A PROMISE+ reference label changed.")

    errors = [
        row for row in subset
        if row["reference_label"] != row["predicted_label"]
    ]

    categories = Counter(row["source_label"] for row in errors)

    chosen = sorted(
        categories,
        key=lambda cat: (-categories[cat], cat)
    )[:4]

    samples = []

    for category in chosen:
        for direction in ("FR", "NFR"):
            cases = [
                row for row in errors
                if row["source_label"] == category
                and row["reference_label"] == direction
            ]

            if not cases:
                continue

            row = min(
                cases,
                key=lambda r: (
                    sha256(
                        r["source_line"].encode("ascii")
                    ).hexdigest(),
                    int(r["source_line"])
                )
            )

            samples.append({
                key: row[key]
                for key in [
                    "source_line",
                    "project_id",
                    "source_label",
                    "reference_label",
                    "predicted_label",
                    "requirement_text"
                ]
            })

    if {row["source_line"] for row in samples} != set(review_notes):
        raise ValueError(
            "The case notes must match the deterministic sample exactly."
        )

    return subset, errors, categories, [
        {
            **row,
            "review_observation": review_notes[row["source_line"]]
        }
        for row in samples
    ]


def table(title, columns, rows):
    print("\n" + title)
    print(*columns, sep="\t")

    for row in rows:
        print(*row, sep="\t")


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--results", default="results")
    parser.add_argument("--output", default="results_repeat_figures")

    args = parser.parse_args()

    results = (BASE / args.results).resolve()
    dest = (BASE / args.output).resolve()

    for path in (results, dest):
        if not path.is_relative_to(BASE) or path == BASE:
            raise ValueError("Use folders inside experiment_06.")

    if dest.exists():
        raise ValueError("Choose a new output folder.")

    # Load repeated validation results.
    summary = read_json(results / "run_summary.json")
    seeds = summary["fold_seeds"]

    scores = read_csv(results / "seed_scores.csv")

    overview = {
        (r["model"], r["metric"]): r
        for r in read_csv(results / "comparison_summary.csv")
    }

    differences = read_csv(
        results / "paired_seed_differences.csv"
    )

    pair = read_json(
        results / "paired_fr_nfr_test.json"
    )

    prep = read_json(
        EVIDENCE / "prepared/preparation_summary.json"
    )

    # Load fine-tuning histories.
    archive5 = EVIDENCE / "experiment_05/results"

    selected = read_json(
        archive5 / "epoch_selection.json"
    )

    histories = {
        name: read_json(
            archive5 / f"{name}_selection_history.json"
        )
        for name in selected
    }

    # Combine the saved evaluation results.
    saved_results = (
        read_csv(
            EVIDENCE / "experiment_04/results/model_comparison.csv"
        )
        + read_csv(
            archive5 / "model_comparison.csv"
        )
    )

    matrix = {
        (r["model"], r["dataset"]): r
        for r in saved_results
    }

    expected = {
        (model, dataset)
        for model in MODELS
        for dataset in GROUPS
    }

    if set(matrix) != expected or len(matrix) != len(saved_results):
        raise ValueError(
            "The comparison matrix is incomplete "
            "or contains duplicate model/group pairs."
        )

    strongest = {
        (dataset, metric): max(
            MODELS,
            key=lambda model: float(
                matrix[model, dataset][metric]
            )
        )
        for dataset in GROUPS
        for metric in ("macro_f1", "NFR_recall")
    }

    # Select and verify PROMISE+ review cases.
    sample, errors, category_counts, cases = review_promises(
        read_csv(
            EVIDENCE / "experiment_04/results/predictions.csv"
        ),
        read_json(BASE / "promise_review_notes.json")
    )

    majority = next(
        r for r in read_csv(
            EVIDENCE /
            "experiment_02/results/constant_label_baselines.csv"
        )
        if r["dataset"] == "secreq_combined"
        and r["constant_prediction"] == "NFR"
    )

    dest.mkdir()

    # Generate figures.
    with plt.rc_context({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False
    }):
        draw_seed_scores(
            scores,
            seeds,
            dest / "seed_comparison"
        )

        draw_training_curves(
            histories,
            selected,
            dest / "fine_tuning_curves"
        )

    # Save the three evidence tables.
    write_csv(
        dest / "cross_source_comparison.csv",
        saved_results
    )

    write_csv(
        dest / "promise_review.csv",
        cases
    )

    write_csv(
        dest / "training_curves_data.csv",
        [
            {
                "condition": name,
                "epoch": r["epoch"],
                "fitting_loss": r["mean_batch_weighted_loss"],
                "validation_macro_f1": r["validation"]["macro_f1"],
                "selected_for_final_refit":
                    r["epoch"] == selected[name]["selected_epochs"]
            }
            for name, records in histories.items()
            for r in records
        ]
    )

    # Dataset preparation counts.
    excluded = prep["excluded_counts"]

    table("A. FR_NFR preparation", ["Stage", "Records"], [
        ["Source", prep["source_records"]],
        [
            "Same-label duplicates",
            excluded["duplicate_same_label"]
        ],
        [
            "Conflicting labels",
            excluded["conflicting_labels_for_same_normalized_text"]
        ],
        ["Invalid labels", excluded["invalid_label"]],
        [
            "Total excluded",
            prep["source_records"] - prep["prepared_records"]
        ],
        ["Prepared", prep["prepared_records"]],
        ["Training", summary["training_records"]],
        ["Test", summary["held_out_fr_nfr_records"]],
    ])

    # Repeated validation comparison.
    by_seed = {
        (int(r["seed"]), r["model"]): r
        for r in scores
    }

    changes = {
        int(r["seed"]): r
        for r in differences
    }

    rows = []

    for metric in ("macro_f1", "nfr_recall", "fr_recall"):
        gains = [
            float(changes[s][metric])
            for s in seeds
        ]

        for seed, gain in zip(seeds, gains):
            base = by_seed[seed, "baseline_svm"][metric]
            tuned = by_seed[seed, "tuned_svm"][metric]

            rows.append([
                metric,
                seed,
                percent(base),
                percent(tuned),
                pp(gain)
            ])

        base = overview["baseline_svm", metric]
        tuned = overview["tuned_svm", metric]

        rows.append([
            metric,
            "Mean",
            percent(base["mean"]),
            percent(tuned["mean"]),
            pp(mean(gains))
        ])

        rows.append([
            metric,
            "SD",
            percent(base["std_between_seeds"]),
            percent(tuned["std_between_seeds"]),
            "-"
        ])

        print(
            metric,
            "positive changes:",
            sum(g > 0 for g in gains),
            "/",
            len(seeds)
        )

    table(
        "B. Repeated validation",
        [
            "Metric",
            "Seed",
            "Baseline (%)",
            "Tuned (%)",
            "Change (pp)"
        ],
        rows
    )

    # Confusion matrices and paired accuracy comparison.
    rows = []

    for model in ("baseline_svm", "tuned_svm"):
        cm = pair["metrics"][model]["confusion_matrix"]
        rows.append([model, *cm[0], *cm[1]])

    table(
        "C. FR_NFR test",
        ["Model", "FR-FR", "FR-NFR", "NFR-FR", "NFR-NFR"],
        rows
    )

    gain = pair["only_tuned_correct"]
    loss = pair["only_baseline_correct"]

    print(
        "Tuned only:", gain,
        "Baseline only:", loss,
        "Net:", gain - loss
    )

    for label, counts in pair["class_change_counts"].items():
        change = (
            counts["tuned_correct"]
            - counts["baseline_correct"]
        )

        print(label, "net correct:", change)

    print(
        "Accuracy change (pp):",
        pp(pair["accuracy_difference"])
    )

    print(
        "Exact two-sided McNemar p:",
        pair["exact_two_sided_mcnemar_p"]
    )

    # Cross-source model comparison.
    for dataset, label in GROUPS.items():
        rows = []

        for model, name in MODELS.items():
            r = matrix[model, dataset]

            rows.append([
                name,
                percent(r["accuracy"]),
                percent(r["macro_f1"]),
                percent(r["NFR_recall"])
            ])

        n = matrix["baseline_svm", dataset]["records"]

        table(
            f"D. {label} (n={n})",
            [
                "Model",
                "Accuracy (%)",
                "Macro F1 (%)",
                "NFR recall (%)"
            ],
            rows
        )

        for metric in ("macro_f1", "NFR_recall"):
            print(
                "Highest",
                metric,
                MODELS[strongest[dataset, metric]]
            )

    print(
        "SecReq constant NFR accuracy (%):",
        percent(majority["accuracy"])
    )

    # Fine-tuning epoch selection.
    for name, history in histories.items():
        print(
            name,
            "selected epoch:",
            selected[name]["selected_epochs"],
            "selected F1 (%):",
            percent(selected[name]["validation_macro_f1"]),
            "last F1 (%):",
            percent(history[-1]["validation"]["macro_f1"])
        )

    # PROMISE+ disagreements.
    table(
        "E. PROMISE+ cases",
        [
            "Line",
            "Project",
            "Category",
            "Reference",
            "Prediction",
            "Observation"
        ],
        [
            [
                r["source_line"],
                r["project_id"],
                r["source_label"],
                r["reference_label"],
                r["predicted_label"],
                r["review_observation"]
            ]
            for r in cases
        ]
    )

    print(
        "Disagreements:",
        len(errors),
        "/",
        len(sample)
    )

    print(
        "By direction:",
        dict(Counter(
            (r["reference_label"], r["predicted_label"])
            for r in errors
        ))
    )

    print(
        "By category:",
        dict(category_counts.most_common())
    )

    print("Saved CSV files and figures in", dest)


if __name__ == "__main__":
    main()
