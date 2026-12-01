"""Cost and top-k contact policies for the deployed Random Forest (IBM).

Usage:
    python -m src.policy_analysis            # 10 seeds
    python -m src.policy_analysis --quick    # 3 seeds (smoke run)

Turns the calibrated churn probabilities into contact decisions. Terms follow
GLOSSARY.md; the cost model is docs/adr/0001-chi-phi-hanh-dong-gop-ti-le-giu-chan.md
and the scenarios are the D3 proposal in docs/de-xuat-d3-d4.md. Thresholds,
cutoffs and the budget k are chosen on the validation split; every reported
number is on the test split. Savings are measured against contacting nobody.
Tables are for seed 42 except seed_sensitivity.csv, which repeats the split.

Outputs:
    results/policy/cost_sensitivity.csv   cost-optimal threshold per scenario and miss/offer ratio
    results/policy/topk.csv               top-k policy per budget k and D3 scenario
    results/policy/a4_threshold.csv       deployed RF at 0.5 vs at the cost-optimal threshold (A4)
    results/policy/seed_sensitivity.csv   mean and std over seeds of threshold, best k and savings
    results/policy/fairness.csv           chosen top-k policy by SeniorCitizen and gender
    results/policy/api_policy.json        chosen top-k policy for the API (D4 handoff)
    results/policy/snapshot.md            section 10 of the results snapshot
    figures/policy/cost_by_threshold_ibm.png
"""

import argparse
import json
import subprocess
import sys

import matplotlib
if 'ipykernel' not in sys.modules:  # scripts: no display; notebooks keep inline plots
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.compare_datasets import fit_deployed_rf
from src.config import FIGURES_DIR, RANDOM_STATE, RESULTS_DIR
from src.export_results import _md_table
from src.model_stability import QUICK_SEEDS, SEEDS
from src.optimize_threshold import find_cost_optimal_threshold

POLICY_DIR = RESULTS_DIR / 'policy'
POLICY_FIGURES_DIR = FIGURES_DIR / 'policy'
# shortcut: IBM only, because the scenarios need MonthlyCharges; add Iranian if D1 picks it.
DATASET = 'ibm'

# D3 proposal: offer cost, retention rate and remaining months are assumptions, not market data.
D3_SCENARIOS = [
    {'scenario': 'conservative', 'offer_cost': 50, 'retention_rate': 0.2, 'months': 12},
    {'scenario': 'moderate', 'offer_cost': 30, 'retention_rate': 0.3, 'months': 12},
    {'scenario': 'optimistic', 'offer_cost': 20, 'retention_rate': 0.5, 'months': 24},
]
DEFAULT_SCENARIO = 'moderate'
COST_RATIOS = [2, 3, 5, 10, 20]
BUDGETS = [0.05, 0.10, 0.20, 0.30]
FAIRNESS_ATTRIBUTES = ['SeniorCitizen', 'gender']
MIN_CHURNERS = 50  # below this a group's precision and recall are too noisy to compare


def miss_cost(monthly_charges, y, retention_rate, months):
    '''Retention rate x remaining customer value of an average churner.'''
    churners = np.asarray(monthly_charges, dtype=float)[np.asarray(y).astype(bool)]
    return float(retention_rate * churners.mean() * months)


def policy_cost(y, contact, offer_cost, miss_cost):
    y, contact = np.asarray(y).astype(bool), np.asarray(contact).astype(bool)
    return float(contact.sum() * offer_cost + (y & ~contact).sum() * miss_cost)


def evaluate_policy(y, contact, offer_cost, miss_cost):
    y, contact = np.asarray(y).astype(bool), np.asarray(contact).astype(bool)
    true_contacts = (y & contact).sum()
    precision = true_contacts / contact.sum() if contact.any() else 0.0
    cost = policy_cost(y, contact, offer_cost, miss_cost)
    return {
        'contact_rate': float(contact.mean()),
        'precision': float(precision),
        'recall': float(true_contacts / y.sum()) if y.any() else 0.0,
        'lift': float(precision / y.mean()) if y.any() else 0.0,
        'policy_cost': cost,
        'savings': float(y.sum() * miss_cost - cost),
    }


def topk_cutoffs(p_val, k):
    '''Probability cutoffs of the High and Medium risk levels for budget k.'''
    p_val = np.asarray(p_val, dtype=float)
    return float(np.quantile(p_val, 1 - k)), float(np.quantile(p_val, max(0.0, 1 - 2 * k)))


def resolve_scenarios(monthly_charges, y_train):
    '''D3 scenarios with their miss cost, plus the miss/offer ratio sweep at the default offer.'''
    d3 = [
        {**s, 'miss_cost': miss_cost(monthly_charges, y_train, s['retention_rate'], s['months'])}
        for s in D3_SCENARIOS
    ]
    offer = next(s['offer_cost'] for s in d3 if s['scenario'] == DEFAULT_SCENARIO)
    ratios = [
        {'scenario': f'ratio {r}', 'offer_cost': offer, 'miss_cost': float(r * offer)}
        for r in COST_RATIOS
    ]
    return d3, ratios


def cost_table(y_val, p_val, y_test, p_test, scenarios):
    rows = []
    for s in scenarios:
        threshold = find_cost_optimal_threshold(
            y_val, p_val, cost_fn=s['miss_cost'], cost_mode='action',
            cost_action=s['offer_cost'], verbose=False,
        )['best_threshold']
        rows.append({
            'scenario': s['scenario'],
            'offer_cost': s['offer_cost'],
            'miss_cost': round(s['miss_cost'], 2),
            'miss_offer_ratio': round(s['miss_cost'] / s['offer_cost'], 2),
            'threshold': threshold,
            **evaluate_policy(y_test, np.asarray(p_test) >= threshold, s['offer_cost'], s['miss_cost']),
        })
    return pd.DataFrame(rows)


def topk_table(y_val, p_val, y_test, p_test, scenarios):
    rows = []
    for s in scenarios:
        for k in BUDGETS:
            cutoff, _ = topk_cutoffs(p_val, k)
            rows.append({
                'scenario': s['scenario'],
                'k': k,
                'cutoff': cutoff,
                'val_policy_cost': policy_cost(
                    y_val, np.asarray(p_val) >= cutoff, s['offer_cost'], s['miss_cost'],
                ),
                **evaluate_policy(y_test, np.asarray(p_test) >= cutoff, s['offer_cost'], s['miss_cost']),
            })
    return pd.DataFrame(rows)


def a4_table(y_test, p_test, threshold, scenario):
    rows = []
    for name, t in [('RF_Calibrated@0.5', 0.5), (f'RF_Calibrated@{threshold:.4f}', threshold)]:
        contact = np.asarray(p_test) >= t
        rows.append({
            'policy': name,
            'f1': float(f1_score(y_test, contact, zero_division=0)),
            **evaluate_policy(y_test, contact, scenario['offer_cost'], scenario['miss_cost']),
        })
    return pd.DataFrame(rows)


def choose_k(topk, scenario):
    '''Budget with the lowest validation policy cost in the scenario.'''
    rows = topk[topk['scenario'] == scenario]
    return float(rows.loc[rows['val_policy_cost'].idxmin(), 'k'])


def api_policy(p_val, k, scenario):
    high_cutoff, medium_cutoff = topk_cutoffs(p_val, k)
    return {
        'k': k,
        'high_cutoff': high_cutoff,
        'medium_cutoff': medium_cutoff,
        'scenario': scenario['scenario'],
        'offer_cost': scenario['offer_cost'],
        'miss_cost': round(scenario['miss_cost'], 2),
    }


def fairness_table(groups, y_test, contact):
    '''Chosen policy per customer group; report only, no mitigation.'''
    y_test, contact = np.asarray(y_test).astype(bool), np.asarray(contact).astype(bool)
    rows = []
    for attribute in FAIRNESS_ATTRIBUTES:
        values = np.asarray(groups[attribute])
        for value in pd.unique(values):
            mask = values == value
            y, c = y_test[mask], contact[mask]
            metrics = evaluate_policy(y, c, 0, 0)
            rows.append({
                'attribute': attribute,
                'group': value,
                'n': int(mask.sum()),
                'churn_rate': float(y.mean()),
                'contact_rate': metrics['contact_rate'],
                'precision': metrics['precision'],
                'recall': metrics['recall'],
                'few_churners': bool(y.sum() < MIN_CHURNERS),
            })
    return pd.DataFrame(rows)


def seed_rows(seed, cost, topk):
    '''Per D3 scenario: cost-optimal threshold, best k on validation and their test savings.'''
    rows = []
    for scenario in [s['scenario'] for s in D3_SCENARIOS]:
        threshold_row = cost[cost['scenario'] == scenario].iloc[0]
        k = choose_k(topk, scenario)
        topk_row = topk[(topk['scenario'] == scenario) & (topk['k'] == k)].iloc[0]
        rows.append({
            'seed': seed,
            'scenario': scenario,
            'threshold': threshold_row['threshold'],
            'threshold_savings': threshold_row['savings'],
            'best_k': k,
            'topk_savings': topk_row['savings'],
        })
    return rows


def seed_summary(rows):
    summary = pd.DataFrame(rows).drop(columns='seed').groupby('scenario', sort=False).agg(['mean', 'std'])
    summary.columns = [f'{column}_{stat}' for column, stat in summary.columns]
    return summary.reset_index()


def plot_cost_by_threshold(y_val, p_val, scenarios, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    n = len(y_val)
    for s in scenarios:
        result = find_cost_optimal_threshold(
            y_val, p_val, cost_fn=s['miss_cost'], cost_mode='action',
            cost_action=s['offer_cost'], verbose=False,
        )
        line, = ax.plot(result['thresholds'], result['costs'] / n, label=s['scenario'])
        ax.scatter([result['best_threshold']], [result['best_cost'] / n], color=line.get_color(), zorder=3)
    ax.set_xlabel('Threshold (probability of churn)')
    ax.set_ylabel('Policy cost per customer, validation (USD)')
    ax.set_title('Policy cost by threshold (IBM, dots = cost-optimal)')
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def snapshot_fragment(cost, topk, a4, seeds, fairness, policy, n_seeds):
    return '\n\n'.join([
        f'### Cost and top-k contact policy ({DATASET.upper()}, seed {RANDOM_STATE})',
        'Deployed calibrated RF. Thresholds and cutoffs are chosen on validation; every number '
        'below is on test. `savings` = cost of contacting nobody minus the policy cost. Scenario '
        'costs are assumptions (docs/de-xuat-d3-d4.md).',
        '#### Cost-optimal threshold (`action` cost)',
        _md_table(cost),
        '#### Top-k budget policy',
        _md_table(topk),
        f'#### A4: threshold 0.5 vs cost-optimal ({DEFAULT_SCENARIO} scenario)',
        _md_table(a4),
        f'#### Seed sensitivity ({n_seeds} seeds, mean and std)',
        _md_table(seeds),
        f'#### Fairness of the chosen policy (top {policy["k"]:.0%}, {policy["scenario"]} scenario)',
        f'Report only. `few_churners` marks groups with fewer than {MIN_CHURNERS} churners.',
        _md_table(fairness.assign(few_churners=fairness['few_churners'].map({True: 'yes', False: 'no'}))),
    ]) + '\n'


def git_commit():
    '''Commit of the code that wrote the policy; a "-dirty" suffix marks uncommitted changes.'''
    try:
        result = subprocess.run(['git', 'describe', '--always', '--dirty'], capture_output=True, text=True)
    except OSError:
        return 'unknown'
    return result.stdout.strip() or 'unknown'


def analyse_seed(seed):
    run = fit_deployed_rf(DATASET, seed=seed)
    p_val = run['model'].predict_proba(run['X_val'])[:, 1]
    p_test = run['model'].predict_proba(run['X_test'])[:, 1]
    y_val, y_test = np.asarray(run['y_val']), np.asarray(run['y_test'])
    d3, ratios = resolve_scenarios(run['X_train']['MonthlyCharges'], run['y_train'])
    return {
        'X_test': run['X_test'], 'y_val': y_val, 'y_test': y_test, 'p_val': p_val, 'p_test': p_test,
        'd3': d3,
        'cost': cost_table(y_val, p_val, y_test, p_test, d3 + ratios),
        'topk': topk_table(y_val, p_val, y_test, p_test, d3),
    }


def main():
    parser = argparse.ArgumentParser(description='Cost and top-k contact policy (IBM).')
    parser.add_argument('--quick', action='store_true', help='Use 3 seeds.')
    seeds = QUICK_SEEDS if parser.parse_args().quick else SEEDS

    rows, main_run = [], None
    for seed in seeds:
        run = analyse_seed(seed)
        rows.extend(seed_rows(seed, run['cost'], run['topk']))
        if seed == RANDOM_STATE:
            main_run = run
    seed_table = seed_summary(rows)

    cost, topk, d3 = main_run['cost'], main_run['topk'], main_run['d3']
    y_test, p_test, p_val = main_run['y_test'], main_run['p_test'], main_run['p_val']
    default = next(s for s in d3 if s['scenario'] == DEFAULT_SCENARIO)
    threshold = cost.loc[cost['scenario'] == DEFAULT_SCENARIO, 'threshold'].iloc[0]
    a4 = a4_table(y_test, p_test, threshold, default)
    policy = {**api_policy(p_val, choose_k(topk, DEFAULT_SCENARIO), default), 'commit': git_commit()}
    fairness = fairness_table(main_run['X_test'], y_test, p_test >= policy['high_cutoff'])

    POLICY_DIR.mkdir(parents=True, exist_ok=True)
    cost.to_csv(POLICY_DIR / 'cost_sensitivity.csv', index=False)
    topk.to_csv(POLICY_DIR / 'topk.csv', index=False)
    a4.to_csv(POLICY_DIR / 'a4_threshold.csv', index=False)
    seed_table.to_csv(POLICY_DIR / 'seed_sensitivity.csv', index=False)
    fairness.to_csv(POLICY_DIR / 'fairness.csv', index=False)
    (POLICY_DIR / 'api_policy.json').write_text(json.dumps(policy, indent=2), encoding='utf-8')
    plot_cost_by_threshold(main_run['y_val'], p_val, d3, POLICY_FIGURES_DIR / f'cost_by_threshold_{DATASET}.png')
    (POLICY_DIR / 'snapshot.md').write_text(
        snapshot_fragment(cost, topk, a4, seed_table, fairness, policy, len(seeds)), encoding='utf-8',
    )

    for title, table in [('COST-OPTIMAL THRESHOLD', cost), ('TOP-K', topk), ('A4', a4),
                         ('SEED SENSITIVITY', seed_table), ('FAIRNESS', fairness)]:
        print(f'\n=== {title} (test set) ===')
        print(table.to_string(index=False))
    print(f'\nAPI policy: {policy}')
    print(f'Saved {POLICY_DIR}')


if __name__ == '__main__':
    main()
