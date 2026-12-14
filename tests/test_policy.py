import numpy as np
import pytest

from src.policy_analysis import (
    COST_RATIOS,
    D3_SCENARIOS,
    DEFAULT_BUDGET,
    MIN_CHURNERS,
    a4_table,
    api_policy,
    cost_table,
    evaluate_policy,
    fairness_table,
    miss_cost,
    policy_cost,
    resolve_scenarios,
    seed_rows,
    seed_summary,
    snapshot_fragment,
    topk_cutoffs,
    topk_table,
)


def _scores(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.random(n)
    y = (rng.random(n) < p).astype(int)
    return y, p


def test_topk_contacts_k_share_of_customers():
    _, p = _scores()
    for k in (0.05, 0.10, 0.20, 0.30):
        cutoff, medium = topk_cutoffs(p, k)
        assert abs((p >= cutoff).sum() - k * len(p)) <= 1
        assert medium <= cutoff


def test_savings_are_against_contacting_nobody():
    y, p = _scores()
    contact = p >= 0.4
    result = evaluate_policy(y, contact, offer_cost=30, miss_cost=266)
    assert result['savings'] == pytest.approx(y.sum() * 266 - result['policy_cost'])
    assert evaluate_policy(y, np.zeros_like(y, bool), 30, 266)['savings'] == 0


def test_cutoffs_and_thresholds_ignore_test_data():
    y_val, p_val = _scores(seed=1)
    y_a, p_a = _scores(seed=2)
    y_b, p_b = _scores(seed=3)
    scenarios = [{'scenario': 's', 'offer_cost': 30, 'miss_cost': 266}]
    cost_a = cost_table(y_val, p_val, y_a, p_a, scenarios)
    cost_b = cost_table(y_val, p_val, y_b, p_b, scenarios)
    assert cost_a['threshold'].equals(cost_b['threshold'])
    topk_a = topk_table(p_val, y_a, p_a, scenarios)
    topk_b = topk_table(p_val, y_b, p_b, scenarios)
    assert topk_a['cutoff'].equals(topk_b['cutoff'])


def test_policy_cost_matches_hand_calculation():
    y = [1, 1, 1, 0, 0, 0]
    contact = [1, 0, 0, 1, 1, 0]
    # 3 contacts x $30 + 2 missed churners x $266
    assert policy_cost(y, contact, 30, 266) == 3 * 30 + 2 * 266


def test_miss_cost_uses_churners_only():
    charges = [100, 50, 20, 80]
    y = [1, 1, 0, 0]
    assert miss_cost(charges, y, retention_rate=0.3, months=12) == pytest.approx(0.3 * 75 * 12)


def test_fairness_table_has_one_row_per_group():
    y, p = _scores(n=400)
    rng = np.random.default_rng(4)
    groups = {
        'SeniorCitizen': rng.integers(0, 2, len(y)),
        'gender': rng.choice(['Female', 'Male'], len(y)),
    }
    table = fairness_table(groups, y, p >= 0.7)
    assert len(table) == 4
    assert (table.groupby('attribute')['n'].sum() == len(y)).all()
    assert table['few_churners'].dtype == bool


def test_api_policy_marks_k_high_and_k_medium():
    _, p_val = _scores()
    scenario = {'scenario': 'moderate', 'offer_cost': 30, 'miss_cost': 266.4}
    policy = api_policy(p_val, DEFAULT_BUDGET, scenario)
    assert policy['k'] == DEFAULT_BUDGET
    assert policy['high_cutoff'] >= policy['medium_cutoff']
    high = (p_val >= policy['high_cutoff']).mean()
    medium = ((p_val >= policy['medium_cutoff']) & (p_val < policy['high_cutoff'])).mean()
    assert high == pytest.approx(DEFAULT_BUDGET, abs=0.002)
    assert medium == pytest.approx(DEFAULT_BUDGET, abs=0.002)


def test_resolve_scenarios_builds_d3_and_ratio_sweep():
    charges = [80.0, 60.0, 20.0, 120.0]
    y = [1, 1, 0, 0]  # churner mean = 70.0
    d3, ratios = resolve_scenarios(charges, y)
    assert [s['scenario'] for s in d3] == [s['scenario'] for s in D3_SCENARIOS]
    moderate = next(s for s in d3 if s['scenario'] == 'moderate')
    assert moderate['miss_cost'] == pytest.approx(0.3 * 70.0 * 12)
    assert [r['scenario'] for r in ratios] == [f'ratio {r}' for r in COST_RATIOS]
    assert all(r['offer_cost'] == moderate['offer_cost'] for r in ratios)


def test_a4_table_compares_half_and_optimal_threshold():
    y, p = _scores(n=300, seed=7)
    scenario = {'scenario': 'moderate', 'offer_cost': 30, 'miss_cost': 268.82}
    table = a4_table(y, p, threshold=0.25, scenario=scenario)
    assert list(table['policy']) == ['RF_Calibrated@0.5', 'RF_Calibrated@0.2500']
    assert table.loc[1, 'recall'] >= table.loc[0, 'recall']
    assert {'f1', 'contact_rate', 'precision', 'recall', 'lift', 'policy_cost', 'savings'} <= set(table.columns)


def test_seed_rows_and_summary_compute_mean_and_std():
    y_val, p_val = _scores(n=200, seed=10)
    y_test, p_test = _scores(n=200, seed=11)
    scenarios = [
        {'scenario': s['scenario'], 'offer_cost': s['offer_cost'], 'miss_cost': 200.0}
        for s in D3_SCENARIOS
    ]
    rows = []
    for seed in (1, 2):
        cost = cost_table(y_val, p_val, y_test, p_test, scenarios)
        topk = topk_table(p_val, y_test, p_test, scenarios)
        rows.extend(seed_rows(seed, cost, topk))
    summary = seed_summary(rows)
    assert list(summary['scenario']) == [s['scenario'] for s in D3_SCENARIOS]
    assert (summary['threshold_std'] == 0.0).all()
    assert {'threshold_mean', 'threshold_savings_mean', 'topk_savings_mean'} <= set(summary.columns)


def test_fairness_table_flags_few_churners_and_snapshot_renders():
    n = 300
    y = np.zeros(n, dtype=int)
    # SeniorCitizen=1 has 10 churners (< MIN_CHURNERS), SeniorCitizen=0 has 60 churners (>= MIN_CHURNERS)
    senior = np.array([1] * 30 + [0] * (n - 30))
    y[:10] = 1
    y[30:90] = 1
    gender = np.array(['Female', 'Male'] * (n // 2))
    contact = y.astype(bool)
    ft = fairness_table({'SeniorCitizen': senior, 'gender': gender}, y, contact)
    sc1 = ft[(ft['attribute'] == 'SeniorCitizen') & (ft['group'] == 1)].iloc[0]
    sc0 = ft[(ft['attribute'] == 'SeniorCitizen') & (ft['group'] == 0)].iloc[0]
    assert bool(sc1['few_churners']) is (10 < MIN_CHURNERS)
    assert bool(sc0['few_churners']) is (60 < MIN_CHURNERS)

    y_val, p_val = _scores(n=200, seed=5)
    y_test, p_test = _scores(n=200, seed=6)
    d3, ratios = resolve_scenarios(np.full(200, 70.0), y_val)
    cost = cost_table(y_val, p_val, y_test, p_test, d3 + ratios)
    topk = topk_table(p_val, y_test, p_test, d3)
    default = next(s for s in d3 if s['scenario'] == 'moderate')
    a4 = a4_table(y_test, p_test, cost.iloc[1]['threshold'], default)
    seeds = seed_summary(seed_rows(42, cost, topk))
    pol = api_policy(p_val, DEFAULT_BUDGET, default)
    md = snapshot_fragment(cost, topk, a4, seeds, ft, pol, n_seeds=1)
    assert md.startswith('### Cost and top-k contact policy')
    assert '#### Fairness of the chosen policy' in md

