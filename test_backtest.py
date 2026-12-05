"""
Synthetic checks for the backtest engine and the ratio prep.

Run with:  python -m pytest test_backtest.py -q
No Zacks, QuoteMedia or FRED access is needed.
"""
import numpy as np
import pandas as pd
import pytest

import analysis
import prep


def panel(n_names=25, n_months=5, funding=0.0, repo=0.0, tweak=None):
    """Month-end rows only: name Si has ratio i+1 and a flat price of 50."""
    rows = []
    for mi, d in enumerate(pd.date_range('2020-01-31', periods=n_months, freq='ME')):
        for i in range(n_names):
            row = dict(date=d, ticker=f'S{i}', adj_close=50.0, r=float(i + 1),
                       funding_rate=funding, repo_rate=repo)
            if tweak:
                tweak(row, mi, i)
            rows.append(row)
    return pd.DataFrame(rows)


def test_retained_position_books_its_gain_once():
    # S24 is the top long in month 1, slips to 3rd (inside the band, outside
    # the top 2) and rises 100 -> 110 once, then stays flat for three months.
    def tweak(row, mi, i):
        if i == 24:
            row['r'] = 25.0 if mi == 0 else 22.5
            row['adj_close'] = 100.0 if mi == 0 else 110.0
    df = panel(tweak=tweak)
    perf, cap = analysis.execute_strategy(df, 'r', 1_000_000, n_positions=2,
                                          retention_threshold=0.5, equal_weight=True)
    shares = 1_000_000 / 2 * 0.5 / 100.0          # half the long side at $100
    assert cap - 1_000_000 == pytest.approx(shares * 10.0)
    assert perf['num_long'].max() == 2             # the band keeps a name, it does not add one


def test_ladder_puts_largest_weight_on_most_extreme_name():
    df = panel(n_months=2)
    perf, _ = analysis.execute_strategy(df, 'r', 1_000_000, n_positions=3, equal_weight=False)
    # Capture the book by marking month 2 with a 10% move on each name in turn.
    gains = {}
    for name in ('S24', 'S22', 'S0', 'S2'):
        def tweak(row, mi, i, name=name):
            if mi == 1 and row['ticker'] == name:
                row['adj_close'] = 55.0
        _, cap = analysis.execute_strategy(panel(n_months=2, tweak=tweak), 'r', 1_000_000,
                                           n_positions=3, equal_weight=False)
        gains[name] = cap - 1_000_000
    assert gains['S24'] > gains['S22'] > 0            # top long carries the biggest weight
    assert gains['S0'] < gains['S2'] < 0              # lowest-ratio short carries the biggest weight


def test_financing_charges_longs_and_credits_shorts():
    df = panel(n_names=4, n_months=2, funding=0.05, repo=0.04)
    perf, cap = analysis.execute_strategy(df, 'r', 1_000_000, n_positions=1, equal_weight=True)
    days = (pd.Timestamp('2020-02-29') - pd.Timestamp('2020-01-31')).days
    expected = (0.04 * 500_000 - 0.05 * 500_000) * days / 365
    assert cap - 1_000_000 == pytest.approx(expected)
    assert perf['costs'].iloc[1] == pytest.approx(-expected)


def test_rates_are_required():
    df = panel(n_months=2).drop(columns=['funding_rate', 'repo_rate'])
    with pytest.raises(KeyError):
        analysis.execute_strategy(df, 'r')


def test_multiple_ratio_ascending_flips_the_book():
    def tweak(row, mi, i):
        row['q'] = row['r']
        if mi == 1 and i == 24:
            row['adj_close'] = 60.0
    df = panel(n_months=2, tweak=tweak)
    _, up = analysis.execute_strategy_multiple_ratio(df, ['r', 'q'], 1_000_000, n_positions=2, ascending=True)
    _, down = analysis.execute_strategy_multiple_ratio(df, ['r', 'q'], 1_000_000, n_positions=2, ascending=False)
    assert up > 1_000_000 > down


def test_sharpe_is_annualised_with_sqrt_12():
    caps = 100 * np.cumprod([1, 1.01, 0.99, 1.02, 1.00, 1.03])
    perf = pd.DataFrame({'capital': caps, 'notional_traded': 1.0})
    r = pd.Series(caps).pct_change().dropna()
    got = analysis.calculate_risk_metrics(perf).loc['Sharpe Ratio', 'Value']
    assert got == pytest.approx(r.mean() / r.std() * np.sqrt(12))


def test_downside_beta_is_measured_against_the_market():
    mkt = pd.Series([np.nan, 0.02, -0.03, 0.01, -0.02, -0.01, 0.03, -0.04])
    strat = 0.5 * mkt.fillna(0)
    caps = 100 * (1 + strat).cumprod()
    perf = pd.DataFrame({'capital': caps, 'notional_traded': 1.0, 'mkt_ret': mkt})
    m = analysis.calculate_risk_metrics(perf)['Value']
    assert m['Beta'] == pytest.approx(0.5, rel=0.05)
    assert m['Downside Beta'] == pytest.approx(0.5, rel=0.05)


def test_no_market_gives_nan_not_one():
    perf = pd.DataFrame({'capital': [100, 101, 99, 102.0], 'notional_traded': 1.0})
    assert np.isnan(analysis.calculate_risk_metrics(perf).loc['Downside Beta', 'Value'])


def test_attach_rates_keeps_bond_holidays():
    days = pd.to_datetime(['2023-10-06', '2023-10-09', '2023-10-10'])   # 10-09 bond market shut
    df = pd.DataFrame({'ticker': 'A', 'date': days, 'adj_close': 1.0})
    rates = pd.DataFrame({'date': days[[0, 2]], 'funding_rate': [0.053, 0.054], 'repo_rate': [0.043, 0.044]})
    out = analysis.attach_rates(df, rates)
    assert len(out) == 3
    assert out.loc[out['date'] == days[1], 'funding_rate'].item() == 0.053


def test_quarter_price_on_a_weekend_period_end_uses_the_friday_close():
    days = pd.bdate_range('2018-03-26', '2018-04-06')
    g = pd.DataFrame({'ticker': 'A', 'date': days, 'adj_close': np.arange(len(days), dtype=float) + 1,
                      'per_end_date': pd.Timestamp('2018-03-31')})   # a Saturday
    out = prep.process_ticker(g)
    friday = g.loc[g['date'] == '2018-03-30', 'adj_close'].item()
    assert (out['quarter_prices'] == friday).all()


def test_pe_is_nan_for_losses_and_dm_is_debt_over_market_value():
    d = pd.Timestamp('2018-06-29')
    base = dict(date=d, per_end_date=d, filing_date=d, effective_date=d, adj_close=20.0,
                net_lterm_debt=np.nan, tot_lterm_debt=50.0, basic_net_eps=np.nan,
                ret_invst=0.1, mkt_val=200.0, shares_out=10.0, tot_debt_tot_equity=0.5)
    df = pd.DataFrame([dict(base, ticker='WIN', eps_diluted_net=2.0),
                       dict(base, ticker='LOSS', eps_diluted_net=-1.0)])
    out = prep.calc_ratios_report(df).set_index('ticker')
    assert out.loc['WIN', 'daily P/E'] == pytest.approx(10.0)
    assert np.isnan(out.loc['LOSS', 'daily P/E'])
    assert out.loc['WIN', 'daily D/M'] == pytest.approx(50.0 / 200.0)


def test_flex_and_ratio_change_run_and_hold_full_books():
    def tweak(row, mi, i):
        row['adj_close'] = 50.0 * (1 + 0.01 * ((i * 7 + mi * 3) % 11 - 5))
        row['r'] = row['adj_close'] / (i + 1)
    df = panel(n_names=30, n_months=6, tweak=tweak)
    perf, _ = analysis.execute_strategy_flex(df, 'r', 1_000_000, long_short_ratio=0.1)
    assert (perf['target_positions'] == 3).all()
    assert (perf['num_long'] == 3).all() and (perf['num_short'] == 3).all()
    perf, _ = analysis.execute_strategy_ratio_change(df, 'r', 1_000_000, n_positions=3)
    assert perf['num_positions'].iloc[0] == 0          # no prior month to change from
    assert (perf['num_positions'].iloc[1:] == 6).all()
