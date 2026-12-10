# Trained models will be saved here after running:
#   python -m src.train --tune --with-shap           (deployed IBM model)
#   python -m src.compare_datasets --dataset all --tune   (per-dataset runs, tuned parameters)
#
# Files:
#   rf_best.joblib     - Deployed model: tuned Random Forest pipeline + Platt calibration
#                        (one forest; not in git, regenerate with the commands above)
#   policy.json        - Contact policy applied by the API (D4, docs/de-xuat-d3-d4.md): top-k,
#                        budget k = 20%, three risk levels: Cao if p >= high_cutoff ("Nên liên hệ",
#                        the only contacted level), Trung bình if p >= medium_cutoff ("Theo dõi"),
#                        Thấp otherwise ("Không cần liên hệ"). The cutoffs are the 1-k and 1-2k
#                        quantiles of rf_best.joblib's churn probabilities on the validation split.
#                        Copy of results/policy/api_policy.json (python -m src.policy_analysis) of
#                        the v1.0-results run plus name, source and tier labels (tracked in git).
#                        Refresh it whenever rf_best.joblib is retrained; tests/test_api.py checks
#                        the cutoffs against the model when the model and the IBM CSV are present.
#   config.json        - Cost-optimal threshold of src.train (placeholder costs FP $50 / FN $500).
#                        The API reads it only as a fallback when policy.json is missing (one
#                        threshold, no Trung bình level; /health then shows policy.fallback = true)
#   metadata.json      - Feature columns, calibration settings, data SHA-256, versions
#   tuned_params.json  - Best hyper-parameters of the official tuned run, per dataset run
#                        and model; every analysis script reads them (tracked in git)
#   dataset_runs/      - Calibrated RF of each dataset run (not in git)
