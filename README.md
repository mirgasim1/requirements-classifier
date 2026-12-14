# Software requirements classifier

The application predicts Functional or Non-functional for one English software requirement at a time. It runs locally using the Tuned SVM selected in Experiment 3. The model uses TF-IDF word unigrams and bigrams and a linear SVM with balanced class weights.

## Run on Windows

1. Download and extract the complete repository.
2. Install Python 3.12 with the Python launcher if needed: [Python downloads for Windows](https://www.python.org/downloads/windows/).
3. Double-click `RUN.cmd`. The first run needs internet access to install packages.
4. Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) if the browser does not open automatically.
5. Keep the command window open. Press Ctrl+C in it to stop the application.

The application is intended to assist with reviewing requirements. Predictions may be incorrect and should be reviewed.

## Files and experiments

| Location | Contents |
| --- | --- |
| `app.py`, `index.html` | Server and interface |
| `classifier.joblib` | Baseline SVM used in the experiments |
| `evidence/experiment_03/results/models/selected_candidate.joblib` | Tuned SVM used by the application |
| `evidence/fr_nfr/`, `evidence/prepared/` | Raw FR_NFR dataset, prepared data and exclusions |
| `evidence/experiment_01/` | FR_NFR split, predictions and baseline results |
| `evidence/experiment_02/` | Three-classifier comparison, SecReq preparation, case review and application checks |
| `evidence/experiment_03/` | TF-IDF and SVM tuning |
| `evidence/experiment_04/` | Frozen encoder, PROMISE+ preparation and broader training |
| `evidence/experiment_05/` | Fine-tuning, validation records, candidate models and launcher |
| `evidence/experiment_06/` | Five-seed comparison and paired accuracy check |
| `evidence/application_verification_tuned_svm.json` | Verification of the final Tuned SVM application |

The experiments share the prepared FR_NFR records, train/test split and validation folds. The protocols record model settings and file hashes. `evidence/check_files.py` maps earlier file paths to their current locations.

## Check saved results

Run these commands from the project folder after starting `RUN.cmd` once to install the application packages:

```text
.venv\Scripts\python.exe evidence\check_files.py
.venv\Scripts\python.exe verify_app.py
.venv\Scripts\python.exe evidence\experiment_02\verify_application.py
.venv\Scripts\python.exe evidence\experiment_02\verify_experiment.py
.venv\Scripts\python.exe evidence\experiment_03\verify_tuning.py
.venv\Scripts\python.exe -B evidence\experiment_06\run_seed_check.py --check-only
```

The Experiment 6 check validates the training split, seeds and model settings without training or writing results. The saved reports record the dates and file counts from their own runs.

For experiments 4 and 5, install the additional packages in a separate environment:

```text
py -3.12 -m venv .experiment_env
.experiment_env\Scripts\python.exe -m pip install -r evidence\requirements_advanced.txt
.experiment_env\Scripts\python.exe evidence\experiment_04\download_model.py
.experiment_env\Scripts\python.exe evidence\experiment_05\download_model.py
.experiment_env\Scripts\python.exe evidence\experiment_04\verify_comparison.py
.experiment_env\Scripts\python.exe evidence\experiment_05\verify_finetuning.py --model-dir evidence\experiment_05\model_assets
.experiment_env\Scripts\python.exe evidence\experiment_05\verify_candidate_app.py --model-dir evidence\experiment_05\model_assets
```

The download scripts obtain the specified public base-model versions and check their hashes. The trained candidate weights are already stored in `evidence/experiment_05/results/models/`.

The application check in `evidence/experiment_02/verify_application.py` tests all eight requirements against the model loaded by the current app. It prints the results. Pass `--output` followed by a new JSON path to save a report. The [final app verification](evidence/application_verification_tuned_svm.json) records the Tuned SVM checks. The earlier checks document the Baseline SVM prototype.

## Repeat training

The training commands below write to new `results_repeat` folders within their experiment directories and refuse to overwrite them. Choose another output name for later runs. The default application model stays unchanged.

The `prepare_external.py` command checks that the PROMISE+ preparation reproduces the saved partition and exclusions. Without an `--output` argument, it does not create a new output folder.

```text
.venv\Scripts\python.exe evidence\train_classifier.py
.venv\Scripts\python.exe evidence\experiment_02\run_experiment.py --output results_repeat
.venv\Scripts\python.exe evidence\experiment_03\run_tuning.py --output results_repeat
.experiment_env\Scripts\python.exe evidence\experiment_04\prepare_external.py
.experiment_env\Scripts\python.exe evidence\experiment_04\run_comparison.py --output results_repeat
.experiment_env\Scripts\python.exe evidence\experiment_05\run_finetuning.py --model-dir evidence\experiment_05\model_assets --output results_repeat
```

The first command saves the repeated baseline experiment in `evidence/experiment_01/results_repeat/`.

To verify a repeat run of experiments 2–5, add `--results results_repeat` to the corresponding experiment verification command. If another output name was used, use that name instead.

To demonstrate a saved fine-tuned candidate using the existing interface:

```text
.experiment_env\Scripts\python.exe evidence\experiment_05\run_candidate_app.py --condition fr_nfr_only
```

Use `--condition augmented` for the broader-training candidate. Both candidates use port 8001 by default and do not change `RUN.cmd` or the root model.

## Repeat the SecReq case review

Run the following command to review the saved Experiment 2 predictions without changing the archived review.

```text
.venv\Scripts\python.exe evidence\experiment_02\analyse_external_cases.py
```

The output goes to `review_repeat` inside Experiment 2. For another run, choose a new folder with `--output review_repeat_2`. New experiment and review reports use the current UTC date. The original selection identifier stays fixed so the same 40 requirements are selected.

## Experiment 6 tables and figures

Run these commands from the project folder after setting up the application environment. Matplotlib is only needed to generate the figures.

```text
.venv\Scripts\python.exe -m pip install -r evidence\experiment_06\requirements_figures.txt
.venv\Scripts\python.exe -B evidence\experiment_06\make_thesis_evidence.py --output results_repeat_figures
```

The script reads saved results, prints the tables and saves three CSV files and two figures in PNG and SVG formats under `evidence/experiment_06/results_repeat_figures/`. Use a new output folder for each run.

To repeat the five-seed validation, run the following command. To plot the new scores, add `--results results_repeat` and choose a different `--output` folder when running the figure script.

```text
.venv\Scripts\python.exe -B evidence\experiment_06\run_seed_check.py --output results_repeat
```

## Data and sources

- [FR_NFR_dataset](https://doi.org/10.17632/4ysx9fyzv4.1), Sonali and Thamada (2024).
- [Curated workbook supplying the SecReq CPN/ePurse requirements](https://doi.org/10.5281/zenodo.15082900), Xanthopoulou et al. (2025).
- [PROMISE+](https://doi.org/10.5281/zenodo.12805484), Carvalho da Silva et al. (2024).
- [Arctic-Embed technical report](https://doi.org/10.48550/arXiv.2405.05374), Merrick et al. (2024).
- [Base model and model card](https://huggingface.co/Snowflake/snowflake-arctic-embed-xs).

The datasets are provided under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Requirement texts and retained labels were preserved. Exclusions and the PROMISE+ binary label mapping are recorded with the data.

The base model uses the Apache 2.0 licence. Its licence and derivation notice are retained in experiment 5. Further source details and model revisions are recorded in the experiments’ source and protocol JSON files.

## Evaluation notes

Scores measure agreement with the supplied labels. The SecReq sample focuses on security, and the case review leaves the labels unchanged. Earlier test results were known, so later comparisons are exploratory.

PROMISE+ preparation uses the recorded near-match pairs to reproduce the same exclusions. The initial top-ten shortlist had no tie-breaking rule. Overlap screening cannot guarantee that all sources contain independent projects. The broader models trained on separate PROMISE+ projects.

Application checks cover local behaviour. Usability, concurrent use and time savings were outside their scope.
