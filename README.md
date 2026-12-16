# Software requirements classifier

This repository supports the bachelor’s thesis *Development and Verification of a Web-Based Classifier for Functional and Non-Functional Software Requirements*.

The local web application classifies one English software requirement at a time as **Functional (FR)** or **Non-functional (NFR)**. It uses the Tuned SVM selected in Experiment 3, with TF-IDF word unigrams and bigrams and balanced class weights. The root `classifier.joblib` is the Baseline SVM used for experimental comparison. Review the suggested category before using it.

## Run on Windows

1. Clone the repository or download and extract its ZIP file.
2. Install [Python 3.12 for Windows](https://www.python.org/downloads/windows/) with the Python launcher.
3. Double-click `RUN.cmd`. The first run needs internet access to install the dependencies.
4. Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/). Press **Ctrl+C** in the command window to stop the server.

## Verify the application and saved results

After running `RUN.cmd` once, open Command Prompt in the repository folder and run:

```cmd
.venv\Scripts\python.exe evidence\check_files.py
.venv\Scripts\python.exe evidence\experiment_02\verify_application.py
.venv\Scripts\python.exe evidence\experiment_02\verify_experiment.py
.venv\Scripts\python.exe evidence\experiment_03\verify_tuning.py
.venv\Scripts\python.exe evidence\experiment_06\run_seed_check.py --check-only
```

The [final application verification report](evidence/application_verification_tuned_svm.json) records the eight checks in Table 3.1 of the thesis. The Experiment 6 `--check-only` command validates the inputs and settings without training or writing results.

For Experiments 4 and 5, set up a separate environment and download the required base-model files:

```cmd
py -3.12 -m venv .experiment_env
.experiment_env\Scripts\python.exe -m pip install -r evidence\requirements_advanced.txt
.experiment_env\Scripts\python.exe evidence\experiment_04\download_model.py
.experiment_env\Scripts\python.exe evidence\experiment_05\download_model.py
.experiment_env\Scripts\python.exe evidence\experiment_04\verify_comparison.py
.experiment_env\Scripts\python.exe evidence\experiment_05\verify_finetuning.py --model-dir evidence\experiment_05\model_assets
```

## Repeat the experiments

The commands below run the six experiments in order. Repeat runs save to new `results_repeat` folders. If a folder already exists, use a different name with `--output`.

```cmd
.venv\Scripts\python.exe evidence\train_classifier.py
.venv\Scripts\python.exe evidence\experiment_02\run_experiment.py --output results_repeat
.venv\Scripts\python.exe evidence\experiment_03\run_tuning.py --output results_repeat
.experiment_env\Scripts\python.exe evidence\experiment_04\prepare_external.py
.experiment_env\Scripts\python.exe evidence\experiment_04\run_comparison.py --output results_repeat
.experiment_env\Scripts\python.exe evidence\experiment_05\run_finetuning.py --model-dir evidence\experiment_05\model_assets --output results_repeat
.venv\Scripts\python.exe evidence\experiment_06\run_seed_check.py --output results_repeat
```

To repeat the SecReq case review and regenerate the thesis tables and figures from the saved evidence, run:

```cmd
.venv\Scripts\python.exe evidence\experiment_02\analyse_external_cases.py
.venv\Scripts\python.exe -m pip install -r evidence\experiment_06\requirements_figures.txt
.venv\Scripts\python.exe evidence\experiment_06\make_thesis_evidence.py --output results_repeat_figures
```

Appendix 3 of the thesis maps the result tables and figures to their supporting files under `evidence/`.

## Data and model sources

- [FR_NFR dataset](https://doi.org/10.17632/4ysx9fyzv4.1) — Sonali and Thamada (2024). Used for training, validation and held-out testing.
- [SecReq source workbook](https://doi.org/10.5281/zenodo.15082900) — Xanthopoulou et al. (2025). The CPN and ePurse sections were used for additional testing.
- [PROMISE+](https://doi.org/10.5281/zenodo.12805484) — Carvalho da Silva et al. (2024). Used for additional training and evaluation on separate reserved projects.
- [Snowflake Arctic-Embed XS](https://huggingface.co/Snowflake/snowflake-arctic-embed-xs) — the base model for Experiments 4 and 5. The [licence](evidence/experiment_05/BASE_MODEL_LICENSE.txt) and [derivation notice](evidence/experiment_05/MODEL_DERIVATION_NOTICE.txt) are included.
