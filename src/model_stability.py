"""Repeated-split stability of every benchmark model + tests against RF.

Usage:
    python -m src.model_stability                  # all datasets, 10 seeds
    python -m src.model_stability --dataset ibm
    python -m src.model_stability --quick          # 3 seeds (smoke run)

For each dataset and seed the data is split 70/15/15 with that seed
(group-aware for Iranian). Every model in BENCHMARK_MODELS except Dummy is
fitted on the training split with the hyper-parameters tuned in the main
benchmark (models/tuned_params.json; the defaults of src.config, with a
warning, when the benchmark was never tuned) and scored on the test split at
threshold 0.5.
The models are those of BENCHMARK_MODELS (LogReg, DecisionTree, RandomForest,
KNN, SVM_Linear, SVM_RBF); a model added there later is picked up
automatically.

Statistical tests compare RandomForest with EVERY other model (column
`strongest` marks the one with the highest mean average precision):
    - corrected resampled t-test (Nadeau & Bengio, 2003) on the paired
      per-seed scores. The 10 training sets overlap, so the per-seed
      differences are not independent; the variance is inflated by
      (1/k + n_test/n_train) instead of 1/k. This is the test the report uses;
    - Wilcoxon signed-rank test on the same pairs (no correction for the
      overlap, so it is optimistic; with 10 pairs its smallest p is 0.002);
    - McNemar exact test on the test predictions of the main seed (42).
All are two-sided. Within one dataset and one test, the p-values of the
different rivals are Holm-adjusted (`p_holm`); comparisons across datasets and
metrics are not adjusted.

What the tests compare (column `scope` of stat_tests.csv):
    - AP and ROC-AUC do not depend on a threshold: they compare how well the
      two models RANK customers. These are the model-quality comparisons.
    - F1 and the McNemar accuracy test use threshold 0.5. The RF here is the
      class-weighted forest without calibration while LogReg/SVM are Platt
      calibrated, so 0.5 is a different operating point for each model; these
      rows compare operating points, not model quality (thresholds are chosen
      by cost on validation in the real policy).

Limitation: hyper-parameters were tuned once, on the seed-42 training split,
and are reused for every seed. Other seeds' test rows may have been part of
that training split, which favours tuned models a little (all models alike).

Outputs (results/model_stability/):
    stability_runs.csv     one row per dataset/model/seed
    stability_summary.csv  mean, std, min, max per dataset/model/metric
    stat_tests.csv         RF vs every other model per dataset (p_value, p_holm)
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import binomtest, t as student_t, wilcoxon

from src.compare_datasets import (
    BENCHMARK_MODELS,
    _split_data,
    build_benchmark_model,
    load_dataset,
)
from src.config import RANDOM_STATE, RESULTS_DIR
from src.evaluate import compute_metrics

STABILITY_DIR = RESULTS_DIR / 'model_stability'
SEEDS = [13, 42, 73, 101, 2025, 303, 404, 505, 606, 707]  # same as src.iranian_audit
QUICK_SEEDS = [13, 42, 73]
DATASETS = ['ibm', 'orange', 'iranian']
METRICS = [
    'accuracy', 'precision_churn', 'recall_churn', 'f1_churn',
    'roc_auc', 'average_precision',
]
TEST_METRICS = ['average_precision', 'roc_auc', 'f1_churn']
THRESHOLD_FREE = {'average_precision', 'roc_auc'}


def _scope(metric):
    return 'ranking (threshold-free)' if metric in THRESHOLD_FREE else 'operating point @0.5'


def run_stability(dataset_name, seeds, models):
    """Fit every model on every seed; return metric rows and main-seed predictions."""
    X, y, _, _ = load_dataset(dataset_name)
    rows = []
    main_predictions = {}
    for seed in seeds:
        X_train, _, X_test, y_train, _, y_test = _split_data(
            X, y, dataset_name=dataset_name, seed=seed,
        )
        for model_name in models:
            pipeline = build_benchmark_model(model_name, X, dataset_name)
            pipeline.fit(X_train, y_train)
            proba = pipeline.predict_proba(X_test)[:, 1]
            prediction = (proba >= 0.5).astype(int)
            metrics = compute_metrics(y_test, prediction, proba)
            row = {
                'dataset': dataset_name, 'model': model_name, 'seed': seed,
                'n_train': int(len(X_train)), 'n_test': int(len(X_test)),
            }
            row.update({key: metrics[key] for key in METRICS})
            rows.append(row)
            if seed == RANDOM_STATE:
                main_predictions[model_name] = (np.asarray(y_test), prediction)
        print(f'[stability] {dataset_name}: seed {seed} done')
    return rows, main_predictions


def summarise(runs):
    """Mean, std, min, max over seeds for every dataset/model/metric."""
    long = runs.melt(
        id_vars=['dataset', 'model', 'seed'], value_vars=METRICS, var_name='metric',
    )
    summary = (
        long.groupby(['dataset', 'model', 'metric'], sort=False)['value']
        .agg(['mean', 'std', 'min', 'max', 'count'])
        .reset_index()
    )
    summary['std'] = summary['std'].fillna(0.0)
    return summary.round(4)


def mcnemar_exact(y_true, pred_a, pred_b):
    """Exact McNemar test on paired predictions; returns (b, c, p_value).

    b = A correct & B wrong, c = A wrong & B correct.
    """
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    p_value = 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue)
    return b, c, p_value


def corrected_resampled_ttest(scores_a, scores_b, test_train_ratio):
    """Nadeau & Bengio corrected resampled t-test; returns (t, p_value).

    For k paired scores from k random train/test splits of one dataset:
        t = mean(d) / sqrt((1/k + n_test/n_train) * var(d)),  df = k - 1.
    The extra n_test/n_train term accounts for the overlap between the
    training sets of different splits. p = 1.0 when all differences are equal
    to zero; with zero variance but a non-zero mean the result is p = 0.
    """
    differences = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    k = differences.size
    if k < 2:
        return None, 1.0
    mean = float(differences.mean())
    variance = float(differences.var(ddof=1))
    if variance == 0.0:
        return (None, 1.0) if mean == 0.0 else (float(np.sign(mean) * np.inf), 0.0)
    statistic = mean / np.sqrt((1.0 / k + test_train_ratio) * variance)
    p_value = 2.0 * float(student_t.sf(abs(statistic), df=k - 1))
    return float(statistic), p_value


def paired_wilcoxon(scores_a, scores_b):
    """Two-sided Wilcoxon signed-rank p-value; 1.0 when all pairs are equal."""
    differences = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    if np.allclose(differences, 0.0):
        return None, 1.0
    result = wilcoxon(scores_a, scores_b, zero_method='wilcox', alternative='two-sided')
    return float(result.statistic), float(result.pvalue)


def holm_adjust(p_values):
    """Holm–Bonferroni adjusted p-values (same order as the input)."""
    p_values = np.asarray(p_values, dtype=float)
    m = p_values.size
    adjusted = np.empty(m)
    running = 0.0
    for rank, index in enumerate(np.argsort(p_values, kind='stable')):
        running = max(running, min(1.0, (m - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def _tests_vs(rival, rf, other, main_predictions, dataset_name):
    """Every test of RandomForest against one other model."""
    rows = []
    base = {'dataset': dataset_name, 'rival': rival, 'n_pairs': int(len(rf))}
    if {'n_train', 'n_test'} <= set(rf.columns):
        ratio = float((rf['n_test'] / rf['n_train']).mean())
        for metric in TEST_METRICS:
            statistic, p_value = corrected_resampled_ttest(
                rf[metric].values, other[metric].values, ratio,
            )
            rows.append({
                **base,
                'test': f'corrected_t_{metric}',
                'scope': _scope(metric),
                'rf_mean': round(float(rf[metric].mean()), 4),
                'rival_mean': round(float(other[metric].mean()), 4),
                'statistic': None if statistic is None else round(statistic, 4),
                'p_value': p_value,
            })
    for metric in TEST_METRICS:
        statistic, p_value = paired_wilcoxon(rf[metric].values, other[metric].values)
        rows.append({
            **base,
            'test': f'wilcoxon_{metric}',
            'scope': _scope(metric),
            'rf_mean': round(float(rf[metric].mean()), 4),
            'rival_mean': round(float(other[metric].mean()), 4),
            'statistic': None if statistic is None else round(statistic, 4),
            'p_value': p_value,
        })
    if 'RandomForest' in main_predictions and rival in main_predictions:
        y_true, rf_pred = main_predictions['RandomForest']
        _, rival_pred = main_predictions[rival]
        b, c, p_value = mcnemar_exact(y_true, rf_pred, rival_pred)
        rows.append({
            **base,
            'test': f'mcnemar_accuracy_seed{RANDOM_STATE}',
            'scope': _scope('accuracy'),
            'rf_mean': round(float(np.mean(rf_pred == y_true)), 4),
            'rival_mean': round(float(np.mean(rival_pred == y_true)), 4),
            'statistic': f'b={b}, c={c}',
            'p_value': p_value,
            'n_pairs': int(len(y_true)),
        })
    return rows


def rf_vs_others(runs, main_predictions, dataset_name):
    """Test RandomForest against every other model of one dataset.

    Rivals are listed by mean AP (strongest first; column `strongest` marks the
    first one). For each test (e.g. corrected_t_average_precision) the p-values
    of the different rivals form one family, adjusted with Holm (`p_holm`), so
    a conclusion like "RF beats each of DT, KNN, SVM" controls the
    family-wise error at 5%. Comparisons across datasets and metrics are not
    adjusted.
    """
    data = runs[runs['dataset'] == dataset_name]
    others = data[data['model'] != 'RandomForest']
    if others.empty or 'RandomForest' not in set(data['model']):
        return []
    order = others.groupby('model')['average_precision'].mean().sort_values(ascending=False)
    rf = data[data['model'] == 'RandomForest'].sort_values('seed')
    rows = []
    for rank, rival in enumerate(order.index):
        other = data[data['model'] == rival].sort_values('seed')
        for row in _tests_vs(rival, rf, other, main_predictions, dataset_name):
            row['strongest'] = rank == 0
            rows.append(row)
    # Holm on the unrounded p-values; both columns are rounded afterwards.
    for test in {row['test'] for row in rows}:
        family = [row for row in rows if row['test'] == test]
        for row, adjusted in zip(family, holm_adjust([row['p_value'] for row in family])):
            row['p_holm'] = _sig(adjusted)
    for row in rows:
        row['p_value'] = _sig(row['p_value'])
    return rows


def rf_vs_strongest(runs, main_predictions, dataset_name):
    """Tests of RandomForest against the strongest other model only (by mean AP)."""
    return [row for row in rf_vs_others(runs, main_predictions, dataset_name) if row['strongest']]


def _sig(value):
    """Keep three significant digits so tiny p-values do not round to 0."""
    return float(f'{value:.3g}')


def main():
    parser = argparse.ArgumentParser(description='Repeated-split stability + tests vs RF.')
    parser.add_argument('--dataset', choices=DATASETS + ['all'], default='all')
    parser.add_argument('--quick', action='store_true', help='Use 3 seeds.')
    args = parser.parse_args()

    datasets = DATASETS if args.dataset == 'all' else [args.dataset]
    seeds = QUICK_SEEDS if args.quick else SEEDS
    models = [name for name in BENCHMARK_MODELS if name != 'Dummy']

    all_rows, test_rows = [], []
    for dataset_name in datasets:
        rows, main_predictions = run_stability(dataset_name, seeds, models)
        all_rows.extend(rows)
        test_rows.extend(
            rf_vs_others(pd.DataFrame(rows), main_predictions, dataset_name)
        )

    STABILITY_DIR.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(all_rows)
    runs.to_csv(STABILITY_DIR / 'stability_runs.csv', index=False)
    summary = summarise(runs)
    summary.to_csv(STABILITY_DIR / 'stability_summary.csv', index=False)
    tests = pd.DataFrame(test_rows)
    tests.to_csv(STABILITY_DIR / 'stat_tests.csv', index=False)

    print('\n=== STABILITY (mean ± std over seeds, test set, threshold 0.5) ===')
    view = summary[summary['metric'].isin(['f1_churn', 'roc_auc', 'average_precision'])]
    print(view.to_string(index=False))
    print('\n=== RF vs every other model (threshold-free tests) ===')
    threshold_free = tests[tests['test'].str.startswith('corrected_t_')
                           & (tests['scope'] == 'ranking (threshold-free)')]
    print(threshold_free.to_string(index=False))
    print(f'\nSaved {STABILITY_DIR}')


if __name__ == '__main__':
    main()
