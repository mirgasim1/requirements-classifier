"""Repeat the fixed SVM comparison on FR_NFR training folds."""

import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import re
from statistics import mean, stdev
import sys

import numpy as np
from scipy import __version__ as scipy_version
from scipy.stats import binomtest
import sklearn
from sklearn.model_selection import StratifiedKFold


BASE = Path(__file__).resolve().parent
PROJECT = BASE.parents[1]
sys.path.insert(0, str(BASE.parent / "experiment_03"))
from run_tuning import check_files, digest, metrics, pipeline, read_csv, write_csv, write_json

SCORE_FIELDS = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "fr_recall", "nfr_recall"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def text_key(text):
    return re.sub(r"\s+", " ", text).strip().casefold()


def prepared_partitions(paths):
    rows = read_csv(paths["prepared"])
    membership = read_csv(paths["membership"])
    by_id = {row["source_row"]: row for row in rows}
    member_ids = {row["source_row"] for row in membership}
    if len(by_id) != len(rows) or len(member_ids) != len(membership) or member_ids != set(by_id):
        raise ValueError("The saved split does not match the prepared set.")
    grouped = {"train": [], "test": []}
    for entry in membership:
        row = by_id[entry["source_row"]]
        if entry["label"] != row["label"] or row["label"] not in ("FR", "NFR"):
            raise ValueError("Invalid or changed label in the saved split.")
        grouped[entry["subset"]].append(row)
    keys = [text_key(row["requirement_text"]) for row in rows]
    if "" in keys or len(keys) != len(set(keys)):
        raise ValueError("A blank or normalized duplicate remains in the prepared file.")
    return grouped["train"], grouped["test"]


def paired_test(path, test, tuned_name):
    truth = {row["source_row"]: row["label"] for row in test}
    texts = {row["source_row"]: row["requirement_text"] for row in test}
    names = {"baseline_svm": "baseline_svm", tuned_name: "tuned_svm"}
    by_model = {name: {} for name in names.values()}
    for row in read_csv(path):
        if row["dataset"] != "fr_nfr_test" or row["model"] not in names:
            continue
        model, key = names[row["model"]], row["source_row"]
        if (row["reference_label"] != truth.get(key)
                or row["requirement_text"] != texts.get(key) or key in by_model[model]):
            raise ValueError("Unaligned saved test prediction.")
        prediction = row["predicted_label"]
        if prediction not in ("FR", "NFR"):
            raise ValueError("Unsupported prediction label.")
        by_model[model][key] = prediction
    if any(by_id.keys() != truth.keys() for by_id in by_model.values()):
        raise ValueError("Missing saved test predictions.")
    paired_correct = Counter(
        (by_model["baseline_svm"][key] == label, by_model["tuned_svm"][key] == label)
        for key, label in truth.items()
    )
    gain = paired_correct[False, True]
    loss = paired_correct[True, False]
    return {
        "dataset": "fr_nfr_test",
        "records": len(truth),
        "both_correct": paired_correct[True, True],
        "only_baseline_correct": loss,
        "only_tuned_correct": gain,
        "both_incorrect": paired_correct[False, False],
        "accuracy_difference": (gain - loss) / len(truth),
        "exact_two_sided_mcnemar_p": binomtest(gain, gain + loss, 0.5).pvalue if gain + loss else 1.0,
        "class_change_counts": {
            label: {
                "baseline_correct": sum(by_model["baseline_svm"][key] == label for key, true in truth.items() if true == label),
                "tuned_correct": sum(by_model["tuned_svm"][key] == label for key, true in truth.items() if true == label),
                "reference_count": sum(true == label for true in truth.values()),
            }
            for label in ("FR", "NFR")
        },
        "metrics": {name: metrics(list(truth.values()), [preds[key] for key in truth]) for name, preds in by_model.items()},
    }


def summaries(fold_scores, seeds, models):
    seed_scores = []
    for seed in seeds:
        for name in models:
            group = [row for row in fold_scores if row["seed"] == seed and row["model"] == name]
            seed_scores.append({"seed": seed, "model": name, **{key: mean(row[key] for row in group) for key in SCORE_FIELDS}})
    summary = []
    for name in models:
        group = [row for row in seed_scores if row["model"] == name]
        summary.extend(
            {"model": name, "metric": key, "mean": mean(values), "std_between_seeds": stdev(values),
             "min": min(values), "max": max(values)}
            for key in SCORE_FIELDS
            for values in [[row[key] for row in group]]
        )
    pairs = []
    for seed in seeds:
        baseline, tuned = [row for row in seed_scores if row["seed"] == seed]
        pairs.append({"seed": seed, **{key: tuned[key] - baseline[key] for key in SCORE_FIELDS}})
    return seed_scores, summary, pairs


def main(planned=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results")
    parser.add_argument("--check-only", action="store_true", help="Validate the procedure and inputs without fitting or writing.")
    args = parser.parse_args()
    plan = read_json(BASE / "protocol.json") if planned is None else planned
    mandatory = ("baseline_svm", "tuned_svm")
    seeds = plan["fold_seeds"]
    if tuple(plan["configs"]) != mandatory or len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Use the recorded order of both models and distinct fold seeds.")
    paths = {key: PROJECT / name for key, name in plan["source_paths"].items()}
    integrity_count = check_files()
    configs = {row["name"]: row for row in read_json(paths["previous_protocol"])["candidates"]}
    selected = read_json(paths["previous_selection"])["selected_candidate"]
    if plan["configs"]["tuned_svm"] != selected:
        raise ValueError("The tuned configuration must match the archived selection.")
    train, test = prepared_partitions(paths)
    if args.check_only:
        print(json.dumps({"seeds": seeds, "folds_per_seed": plan["folds"], "train_records": len(train),
                          "preserved_test_records": len(test), "recorded_files_checked": integrity_count,
                          "models": {name: configs[cfg] for name, cfg in plan["configs"].items()}}, indent=2))
        return

    output = (BASE / args.output).resolve()
    if not output.is_relative_to(BASE) or output == BASE or output.exists():
        raise ValueError("Choose a new results folder inside experiment_06.")

    hashes = {key: digest(path) for key, path in paths.items()}
    keys = np.asarray([r["source_row"] for r in train])
    texts = np.asarray([r["requirement_text"] for r in train], dtype=object)
    labels = np.asarray([r["label"] for r in train])
    archived_folds = {r["source_row"]: int(r["validation_fold"]) for r in read_csv(paths["original_folds"])}
    archived_predictions = {
        (r["candidate"], int(r["fold"]), r["source_row"]): (r["reference_label"], r["predicted_label"])
        for r in read_csv(paths["original_cv_predictions"])
        if r["candidate"] in plan["configs"].values()
    }
    fold_rows, prediction_rows, fold_scores = [], [], []
    replay_count = 0

    for seed in seeds:
        splitter = StratifiedKFold(n_splits=plan["folds"], shuffle=True, random_state=seed)
        seen = set()
        for number, (fitting, validation) in enumerate(splitter.split(texts, labels), 1):
            fold_ids = keys[validation].tolist()
            if seen.intersection(fold_ids):
                raise ValueError("A requirement appeared in more than one validation fold.")
            seen.update(fold_ids)
            for i in validation:
                if seed == plan["archived_fold_seed"] and archived_folds[keys[i]] != number:
                    raise ValueError("Archived seed-42 fold did not reproduce.")
                fold_rows.append({"seed": seed, "fold": number, "source_row": str(keys[i]), "label": str(labels[i])})
            for name, config in plan["configs"].items():
                estimator = pipeline(configs[config])
                estimator.fit(texts[fitting], labels[fitting])
                predicted = estimator.predict(texts[validation])
                scores = metrics(labels[validation], predicted)
                fold_scores.append({
                    "seed": seed, "fold": number, "model": name,
                    "fit_records": len(fitting), "validation_records": len(validation),
                    "validation_nfrs": int(sum(labels[validation] == "NFR")),
                    **{key: scores[key] for key in SCORE_FIELDS[:-2]},
                    "fr_recall": scores["FR"]["recall"], "nfr_recall": scores["NFR"]["recall"],
                })
                for i, pred in zip(validation, predicted):
                    row_id, truth = str(keys[i]), str(labels[i])
                    if seed == plan["archived_fold_seed"]:
                        if archived_predictions[config, number, row_id] != (truth, pred):
                            raise ValueError("Archived seed-42 prediction did not reproduce.")
                        replay_count += 1
                    prediction_rows.append({"seed": seed, "fold": number, "model": name, "source_row": row_id,
                                            "reference_label": truth, "predicted_label": str(pred)})
        if seen != set(keys):
            raise ValueError("Validation folds did not cover the full training split.")
        print(f"Finished seed {seed}: {plan['folds']} shared folds per model", flush=True)

    if plan["archived_fold_seed"] in seeds and replay_count != len(archived_predictions):
        raise ValueError("Archived prediction verification did not cover both models.")
    seed_scores, summary, deltas = summaries(fold_scores, seeds, mandatory)
    paired = paired_test(paths["paired_test_predictions"], test, selected)
    check_files()
    output.mkdir()
    tables = {
        "fold_membership.csv": fold_rows,
        "validation_predictions.csv": prediction_rows,
        "fold_scores.csv": fold_scores,
        "seed_scores.csv": seed_scores,
        "comparison_summary.csv": summary,
        "paired_seed_differences.csv": deltas,
    }
    for name, records in tables.items():
        write_csv(output / name, list(records[0]), records)
    write_json(output / "paired_fr_nfr_test.json", paired)
    write_json(output / "run_summary.json", {
        "fold_seeds": seeds, "folds_per_seed": plan["folds"], "fits": len(fold_scores),
        "training_records": len(train), "held_out_fr_nfr_records": len(test),
        "train_label_counts": dict(Counter(row["label"] for row in train)),
        "prediction_rows": len(prediction_rows), "seed_42_archived_predictions_verified": replay_count,
        "input_sha256": hashes, "protocol_sha256": digest(BASE / "protocol.json"),
        "versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__, "numpy": np.__version__, "scipy": scipy_version},
        "recorded_files_checked": integrity_count,
    })
    for row in summary:
        if row["metric"] in plan["primary_metrics"]:
            print(f"{row['model']} {row['metric']}: {100 * row['mean']:.2f}% (SD {100 * row['std_between_seeds']:.2f} pp)")
    print(f"Saved {len(prediction_rows)} predictions, {len(fold_scores)} fold scores and the paired held-out test.")


if __name__ == "__main__":
    main()
