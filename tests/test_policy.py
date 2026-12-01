import numpy as np
import pytest

from src.policy_analysis import (
    DEFAULT_BUDGET,
    api_policy,
    cost_table,
    evaluate_policy,
    fairness_table,
    miss_cost,
    policy_cost,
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

