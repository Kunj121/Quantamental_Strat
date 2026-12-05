import os
import itertools
from typing import Optional

import numpy as np
import pandas as pd


def fred(start_date: str = '2017-01-01',
         end_date: str = '2025-01-30',
         repo_spread_bps: float = 100.0) -> pd.DataFrame:
    """
    Load the 3-month T-bill rate (FRED DTB3) as the funding rate.

    FRED serves DTB3 in percent (5.25 means 5.25%), so it is divided by 100.
    The repo rate earned on short-sale proceeds is the funding rate minus
    `repo_spread_bps`. Both columns are annualised decimals (0.0525 = 5.25%).
    The repo rate can go negative when bills are under 1%; a short then pays.
    """
    import config
    from fredapi import Fred

    series = Fred(api_key=config.FRED_API_KEY()).get_series(
        'DTB3', observation_start=start_date, observation_end=end_date).dropna()

    df = pd.DataFrame({'funding_rate': series / 100.0})
    df['repo_rate'] = df['funding_rate'] - repo_spread_bps / 10_000.0
    df.index.name = 'date'
    return df.reset_index()


def attach_rates(df: pd.DataFrame, rates: pd.DataFrame) -> pd.DataFrame:
    """
    As-of merge the rates onto the daily panel.

    An inner merge on date drops every trading day the bond market is shut
    (Columbus Day, Veterans Day), which can delete a month-end. This keeps
    every price row and carries the last published rate forward.
    """
    left = df.drop(columns=['funding_rate', 'repo_rate'], errors='ignore').copy()
    left['date'] = pd.to_datetime(left['date'])
    right = rates.copy()
    right['date'] = pd.to_datetime(right['date'])
    out = pd.merge_asof(left.sort_values('date'), right.sort_values('date'),
                        on='date', direction='backward')
    return out.sort_values(['ticker', 'date']).reset_index(drop=True)


def calculate_ladder_weights(n_positions: int) -> np.ndarray:
    """
    Ladder weights that sum to 1, largest first.
    Example for 5 positions: [0.333, 0.267, 0.200, 0.133, 0.067]
    """
    steps = np.arange(n_positions, 0, -1)
    return steps / steps.sum()


def calculate_equal_weights(n_positions: int) -> np.ndarray:
    """
    Equal weights that sum to 1.
    Example for 5 positions: [0.2, 0.2, 0.2, 0.2, 0.2]
    """
    return np.ones(n_positions) / n_positions


# ---------------------------------------------------------------------------
# Backtest engine
# ---------------------------------------------------------------------------
#
# Every strategy below is the same monthly long-short loop with a different
# score. The loop lives in one place so a fix applies to all of them.
#
# Conventions:
#   * Positions are marked to the month-end close every month and the mark is
#     reset, so each month books only that month's price change.
#   * Longs pay the funding rate on their notional; shorts earn the repo rate
#     on their proceeds. Both accrue on actual days held at the rate known at
#     the previous rebalance.
#   * ascending=True puts the lowest scores in the short book and the highest
#     in the long book; ascending=False flips that.
#   * With ladder weights the most extreme name on each side gets the largest
#     weight.
#   * Retention: a held name stays while it is inside the band
#     n/N * (1 + retention_threshold) from its end; the rest of the side is
#     filled with the best-ranked new names, so each side holds n names.
#   * Every held name is rebalanced to its target weight each month and the
#     traded notional is the change in shares, not the full position.
#   * mkt_ret is the equal-weighted return of every name in the panel over the
#     same month, used as the market for beta and downside beta.


def _month_end_frames(df: pd.DataFrame) -> dict:
    """Last row of each ticker in each month, keyed by monthly Period."""
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df['month'] = df['date'].dt.to_period('M')
    last = df.sort_values(['ticker', 'date']).groupby(['month', 'ticker']).tail(1)
    return {m: g.set_index('ticker') for m, g in last.groupby('month')}


def _run_long_short(df: pd.DataFrame,
                    score_fn,
                    initial_capital: float = 10_000_000,
                    n_positions: Optional[int] = 5,
                    long_short_ratio: Optional[float] = None,
                    retention_threshold: float = 0.1,
                    ascending: bool = True,
                    equal_weight: bool = False,
                    gross_leverage: float = 1.0,
                    start: Optional[str] = None,
                    end: Optional[str] = '2024-06-30',
                    universe_columns: bool = False) -> tuple[pd.DataFrame, float]:
    """
    Run the monthly long-short loop.

    score_fn(eom, month, frames) returns a Series of scores indexed by ticker
    holding only the names that are valid to trade this month.

    gross_leverage is gross notional over capital. 1.0 means half the capital
    long and half short; the README spec of capital = 10x gross is 0.1.
    """
    for col in ('funding_rate', 'repo_rate'):
        if col not in df.columns:
            raise KeyError(f"'{col}' missing: run analysis.attach_rates(df, analysis.fred()) first")

    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    if start is not None:
        df = df[df['date'] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df['date'] <= pd.Timestamp(end)]

    frames = _month_end_frames(df)
    capital = float(initial_capital)
    positions: dict[str, float] = {}      # ticker -> signed shares
    marks: dict[str, float] = {}          # ticker -> last mark price
    prev_prices = None                    # all month-end prices last month
    prev_date = None
    prev_rates = None                     # (funding, repo) at last rebalance
    rows = []

    for month in sorted(frames):
        eom = frames[month]
        prices = eom['adj_close']
        month_date = eom['date'].max()

        # 1. Mark every held position to this month-end and reset the mark.
        pnl = 0.0
        long_notional = 0.0
        short_notional = 0.0
        for ticker, shares in positions.items():
            old = marks[ticker]
            px = prices.get(ticker, np.nan)
            if not np.isfinite(px):
                px = old                  # no print this month: hold the last mark
            pnl += shares * (px - old)
            marks[ticker] = px
            if shares > 0:
                long_notional += shares * old
            else:
                short_notional += -shares * old

        # 2. Financing over the days since the last rebalance.
        financing = 0.0
        if prev_date is not None and prev_rates is not None:
            days = (month_date - prev_date).days
            funding, repo = prev_rates
            financing = (repo * short_notional - funding * long_notional) * days / 365.0

        capital += pnl + financing

        # 3. Equal-weighted market return over the month.
        mkt_ret = np.nan
        if prev_prices is not None:
            common = prices.index.intersection(prev_prices.index)
            if len(common):
                mkt_ret = float((prices[common] / prev_prices[common] - 1).mean())

        # 4. Rank this month's valid names.
        scores = score_fn(eom, month, frames)
        scores = pd.to_numeric(scores, errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
        scores = scores[scores.index.isin(prices.dropna().index)]
        universe = len(scores)

        target: dict[str, float] = {}
        n = 0
        if universe >= 2:
            ordered = scores.sort_values(ascending=ascending, kind='mergesort')
            pct = pd.Series(np.arange(universe) / universe, index=ordered.index)

            if long_short_ratio is not None:
                n = int(universe * long_short_ratio)
                base = long_short_ratio
            else:
                n = int(n_positions)
                base = n / universe
            n = max(1, min(n, universe // 2))
            band = base * (1 + retention_threshold)

            held_short = [t for t, s in positions.items() if s < 0 and t in pct.index and pct[t] <= band]
            held_long = [t for t, s in positions.items() if s > 0 and t in pct.index and pct[t] >= 1 - band]

            short_book = list(held_short)
            for t in ordered.index:
                if len(short_book) >= n:
                    break
                if t not in short_book and t not in held_long:
                    short_book.append(t)
            long_book = list(held_long)
            for t in ordered.index[::-1]:
                if len(long_book) >= n:
                    break
                if t not in long_book and t not in short_book:
                    long_book.append(t)

            # Most extreme first, so the ladder's largest weight lands there.
            short_book = sorted(short_book[:n], key=lambda t: pct[t])
            long_book = sorted(long_book[:n], key=lambda t: -pct[t])

            weights = calculate_equal_weights if equal_weight else calculate_ladder_weights
            side_gross = capital * gross_leverage / 2.0
            for book, sign in ((long_book, 1.0), (short_book, -1.0)):
                if not book:
                    continue
                for t, w in zip(book, weights(len(book))):
                    target[t] = sign * side_gross * w / prices[t]

        # 5. Trade to target. Names that drop out are closed.
        notional_traded = 0.0
        for t in set(positions) | set(target):
            px = prices.get(t, np.nan)
            if not np.isfinite(px):
                px = marks.get(t, np.nan)
            notional_traded += abs(target.get(t, 0.0) - positions.get(t, 0.0)) * px
        positions = target
        marks = {t: float(prices[t]) for t in positions}

        funding_now = eom['funding_rate'].dropna()
        repo_now = eom['repo_rate'].dropna()
        prev_rates = (float(funding_now.iloc[-1]) if len(funding_now) else 0.0,
                      float(repo_now.iloc[-1]) if len(repo_now) else 0.0)
        prev_date = month_date
        prev_prices = prices

        row = {
            'month': month,
            'realized_pnl': pnl,          # month's mark-to-market P&L on the book held into it
            'costs': -financing,          # net financing paid (negative = earned)
            'capital': capital,
            'return': (capital - initial_capital) / initial_capital,
            'num_positions': len(positions),
            'num_long': sum(1 for s in positions.values() if s > 0),
            'num_short': sum(1 for s in positions.values() if s < 0),
            'notional_traded': notional_traded,
            'mkt_ret': mkt_ret,
        }
        if universe_columns:
            row['universe_size'] = universe
            row['target_positions'] = n
        rows.append(row)

    performance_data = pd.DataFrame(rows)
    performance_data['monthly_returns'] = performance_data['capital'].pct_change()
    return performance_data, capital


def _positive_ratio(ratio_column: str):
    def score(eom, month, frames):
        s = pd.to_numeric(eom[ratio_column], errors='coerce')
        return s[s > 0]
    return score


def execute_strategy(df: pd.DataFrame,
                     ratio_column: str = 'daily P/E',
                     initial_capital: float = 10_000_000,
                     n_positions: int = 5,
                     retention_threshold: float = 0.1,
                     ascending: bool = True,
                     equal_weight: bool = False,
                     **kwargs) -> tuple[pd.DataFrame, float]:
    """
    Long-short on one ratio, n_positions names a side.

    ascending=True shorts the lowest ratios and buys the highest.
    Extra keyword arguments (gross_leverage, start, end) go to the engine.
    """
    return _run_long_short(df, _positive_ratio(ratio_column),
                           initial_capital=initial_capital,
                           n_positions=n_positions,
                           retention_threshold=retention_threshold,
                           ascending=ascending,
                           equal_weight=equal_weight,
                           **kwargs)


def execute_strategy_flex(df: pd.DataFrame,
                          ratio_column: str = 'daily P/E',
                          initial_capital: float = 10_000_000,
                          long_short_ratio: float = 0.1,
                          retention_threshold: float = 0.1,
                          ascending: bool = True,
                          equal_weight: bool = False,
                          **kwargs) -> tuple[pd.DataFrame, float]:
    """Long-short on one ratio with a fraction of the universe on each side."""
    return _run_long_short(df, _positive_ratio(ratio_column),
                           initial_capital=initial_capital,
                           n_positions=None,
                           long_short_ratio=long_short_ratio,
                           retention_threshold=retention_threshold,
                           ascending=ascending,
                           equal_weight=equal_weight,
                           universe_columns=True,
                           **kwargs)


def execute_strategy_multiple_ratio(df: pd.DataFrame,
                                    ratio_columns: list[str] = ['daily P/E', 'daily D/M'],
                                    initial_capital: float = 10_000_000,
                                    n_positions: int = 5,
                                    retention_threshold: float = 0.1,
                                    ascending: bool = True,
                                    equal_weight: bool = False,
                                    **kwargs) -> tuple[pd.DataFrame, float]:
    """
    Long-short on the average percentile rank of several ratios.

    Each ratio is ranked low-to-high and the ranks are averaged. The engine
    then applies `ascending` once. (The old code applied it twice, so
    ascending=False gave the same book as ascending=True.)
    """
    def score(eom, month, frames):
        block = eom[ratio_columns].apply(pd.to_numeric, errors='coerce')
        block = block[(block > 0).all(axis=1)]
        if len(block) < 2:
            return pd.Series(dtype=float)
        ranks = (block.rank(ascending=True) - 1) / (len(block) - 1)
        return ranks.mean(axis=1)

    return _run_long_short(df, score,
                           initial_capital=initial_capital,
                           n_positions=n_positions,
                           retention_threshold=retention_threshold,
                           ascending=ascending,
                           equal_weight=equal_weight,
                           **kwargs)


def execute_strategy_ratio_change(df: pd.DataFrame,
                                  ratio_column: str = 'daily P/E',
                                  initial_capital: float = 10_000_000,
                                  n_positions: int = 5,
                                  retention_threshold: float = 0.1,
                                  ascending: bool = True,
                                  equal_weight: bool = False,
                                  lookback_periods: int = 1,
                                  **kwargs) -> tuple[pd.DataFrame, float]:
    """
    Long-short on the percentage change of a ratio over `lookback_periods` months.

    Note: inside a quarter the fundamentals are fixed, so the change in a daily
    price-scaled ratio is mostly the stock's own price return over the window.
    """
    def score(eom, month, frames):
        prev = frames.get(month - lookback_periods)
        if prev is None:
            return pd.Series(dtype=float)
        now = pd.to_numeric(eom[ratio_column], errors='coerce')
        before = pd.to_numeric(prev[ratio_column], errors='coerce').reindex(now.index)
        before = before.where(before != 0)
        return (now - before) / before.abs()

    return _run_long_short(df, score,
                           initial_capital=initial_capital,
                           n_positions=n_positions,
                           retention_threshold=retention_threshold,
                           ascending=ascending,
                           equal_weight=equal_weight,
                           **kwargs)


# def optimize_strategy(
#         strategy_func,  # The strategy function to optimize
#         df: pd.DataFrame,  # Input data
#         param_ranges: dict,  # Dictionary of parameters and their ranges
#         fixed_params: dict = None,  # Fixed parameters that don't change
#         n_steps: dict = None,  # Number of steps for each parameter
#         objective='sharpe'  # Metric to optimize ('sharpe', 'return', 'drawdown')
# ) -> dict:
#     """
#     Generic strategy optimizer using grid search.
#
#     Args:
#         strategy_func: Function that implements the trading strategy
#         df: Input DataFrame
#         param_ranges: Dict of parameter ranges, e.g. {'n_positions': (3, 10)}
#         fixed_params: Dict of fixed parameters
#         n_steps: Dict of number of steps for each parameter
#         objective: Metric to optimize for
#
#     Returns:
#         Dictionary containing optimal parameters and all results
#     """
#     fixed_params = fixed_params or {}
#     n_steps = n_steps or {}
#
#     # Generate parameter combinations
#     param_values = {}
#     for param, (start, end) in param_ranges.items():
#         if isinstance(start, int) and isinstance(end, int):
#             # Integer parameters
#             param_values[param] = range(start, end + 1)
#         else:
#             # Float parameters
#             steps = n_steps.get(param, 20)
#             param_values[param] = np.linspace(start, end, steps)
#
#     # Calculate total combinations
#     total_combinations = np.prod([len(values) for values in param_values.values()])
#     current = 0
#
#     # Store results
#     best_metric = -np.inf if objective != 'drawdown' else np.inf
#     best_params = None
#     results = []
#
#     # Generate all combinations of parameters
#     param_names = list(param_values.keys())
#     for params in itertools.product(*param_values.values()):
#         current += 1
#         param_dict = dict(zip(param_names, params))
#         param_dict.update(fixed_params)  # Add fixed parameters
#
#         print(f"\nTesting combination {current}/{total_combinations}")
#         print("Parameters:", param_dict)
#
#         try:
#             # Run strategy with current parameters
#             perf_data, final_capital = strategy_func(df=df, **param_dict)
#
#             # Calculate performance metrics
#             returns = perf_data['monthly_returns'].dropna()
#             if len(returns) > 0:
#                 metrics = calculate_metrics(returns, perf_data['capital'],
#                                             final_capital, param_dict['initial_capital'])
#
#                 # Store all results
#                 result_dict = {**param_dict, **metrics}
#                 results.append(result_dict)
#
#                 # Update best parameters based on objective
#                 current_metric = metrics[objective]
#                 is_better = (
#                     current_metric > best_metric if objective != 'drawdown'
#                     else current_metric < best_metric
#                 )
#
#                 if is_better:
#                     best_metric = current_metric
#                     best_params = result_dict
#
#                 print(f"Metrics: {metrics}")
#
#         except Exception as e:
#             print(f"Error with parameters {param_dict}: {str(e)}")
#             continue
#
#     return {
#         'best_params': best_params,
#         'all_results': pd.DataFrame(results)
#     }


def calculate_metrics(returns: pd.Series,
                      capital: pd.Series,
                      final_capital: float,
                      initial_capital: float) -> dict:
    """Calculate common strategy performance metrics."""
    sharpe = np.sqrt(12) * returns.mean() / returns.std()
    total_return = (final_capital - initial_capital) / initial_capital

    # Calculate drawdown
    roll_max = capital.expanding().max()
    drawdowns = capital / roll_max - 1
    max_drawdown = drawdowns.min()

    # Calculate other metrics
    volatility = returns.std() * np.sqrt(12)
    sortino = np.sqrt(12) * returns.mean() / returns[returns < 0].std()

    return {
        'sharpe': sharpe,
        'total_return': total_return,
        'max_drawdown': max_drawdown,
        'volatility': volatility,
        'sortino': sortino,
        'final_capital': final_capital
    }




import seaborn as sns
import matplotlib.pyplot as plt


import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import matplotlib.dates as mdates

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import matplotlib.dates as mdates

def plot_strategy_performance(performance_data: pd.DataFrame):
    """
    Plots the performance of the trading strategy over time using Seaborn.

    Args:
        performance_data (pd.DataFrame): DataFrame containing at least ['month', 'capital'] columns.
    """
    # Convert Period to Timestamp if necessary
    if isinstance(performance_data['month'].dtype, pd.PeriodDtype):
        performance_data['month'] = performance_data['month'].dt.to_timestamp()

    # Ensure 'month' is in datetime format
    if not pd.api.types.is_datetime64_any_dtype(performance_data['month']):
        performance_data['month'] = pd.to_datetime(performance_data['month'])

    # Drop any NaN values in 'month' or 'capital'
    performance_data = performance_data.dropna(subset=['month', 'capital'])

    # Set Seaborn style
    sns.set(style="darkgrid")

    # Create the plot
    plt.figure(figsize=(12, 6))
    sns.lineplot(data=performance_data, x='month', y='capital', marker='o', label='Capital Over Time')

    # Formatting
    plt.xlabel("Date")
    plt.ylabel("Capital ($)")
    plt.title("Strategy Performance Over Time")
    plt.legend()
    plt.xticks(rotation=45)

    # Format x-axis for better readability
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.gca().xaxis.set_major_locator(mdates.MonthLocator(interval=2))  # Adjust interval if needed

    # Show plot
    plt.show()


def plot_multiple_strategies(strategy_data_list: list, strategy_names: list):
    """
    Plots multiple strategy performances side by side.

    Args:
        strategy_data_list (list of pd.DataFrame): List of DataFrames, each containing ['month', 'capital'].
        strategy_names (list of str): List of names corresponding to each strategy.
    """
    num_strategies = len(strategy_data_list)
    fig, axes = plt.subplots(1, num_strategies, figsize=(6 * num_strategies, 6), sharey=True)

    # Ensure axes is iterable even for a single subplot
    if num_strategies == 1:
        axes = [axes]

    for i, (performance_data, name) in enumerate(zip(strategy_data_list, strategy_names)):
        # Ensure 'month' is in datetime format
        if isinstance(performance_data['month'].dtype, pd.PeriodDtype):
            performance_data['month'] = performance_data['month'].dt.to_timestamp()
        if not pd.api.types.is_datetime64_any_dtype(performance_data['month']):
            performance_data['month'] = pd.to_datetime(performance_data['month'])

        sns.lineplot(ax=axes[i], data=performance_data, x='month', y='capital', label=name)
        axes[i].set_title(f"{name} Performance")
        axes[i].set_xlabel("Date")
        if i == 0:  # Only show y-axis label on the first plot
            axes[i].set_ylabel("Capital ($)")
        axes[i].tick_params(axis='x', rotation=45)
        axes[i].legend()

    plt.tight_layout()
    plt.show()


def plot_overlayed_strategies(strategy_data_list: list, strategy_names: list):
    """
    Overlays multiple strategy performances on a single plot.

    Args:
        strategy_data_list (list of pd.DataFrame): List of DataFrames, each containing ['month', 'capital'].
        strategy_names (list of str): List of names corresponding to each strategy.
    """
    # Set Seaborn style
    sns.set(style="darkgrid")

    plt.figure(figsize=(12, 6))

    for performance_data, name in zip(strategy_data_list, strategy_names):
        # Ensure 'month' is in datetime format
        if isinstance(performance_data['month'].dtype, pd.PeriodDtype):
            performance_data['month'] = performance_data['month'].dt.to_timestamp()
        if not pd.api.types.is_datetime64_any_dtype(performance_data['month']):
            performance_data['month'] = pd.to_datetime(performance_data['month'])

        sns.lineplot(data=performance_data, x='month', y='capital', label=name)

    # Formatting
    plt.xlabel("Date")
    plt.ylabel("Capital ($)")
    plt.title("Overlayed Strategy Performance")
    plt.legend(title="Strategies")
    plt.xticks(rotation=45)

    # Format x-axis for better readability
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.gca().xaxis.set_major_locator(mdates.MonthLocator(interval=3))  # Adjust interval dynamically

    # Show plot
    plt.tight_layout()
    plt.show()


def _risk_metrics(capital: pd.Series,
                  notional: pd.Series,
                  market: Optional[pd.Series],
                  periods_per_year: int = 12) -> dict:
    """Shared metric maths. Returns are monthly, so annualise with sqrt(12)."""
    returns = capital.pct_change()
    r = returns.dropna()

    sharpe_ratio = r.mean() / r.std() * np.sqrt(periods_per_year)

    beta = np.nan
    downside_beta = np.nan
    if market is not None:
        pair = pd.concat([returns, market], axis=1, keys=['s', 'm']).dropna()
        if len(pair) > 2:
            beta = pair['s'].cov(pair['m']) / pair['m'].var()
        down = pair[pair['m'] < 0]
        if len(down) > 2:
            downside_beta = down['s'].cov(down['m']) / down['m'].var()

    drawdown = capital / capital.cummax() - 1
    max_drawdown = drawdown.min()

    var_5 = np.percentile(r, 5)
    cvar_5 = r[r <= var_5].mean()

    total_notional = notional.sum()
    pl_to_notional = (capital.iloc[-1] - capital.iloc[0]) / total_notional if total_notional else np.nan

    return {
        'Sharpe Ratio': sharpe_ratio,
        'Beta': beta,
        'Downside Beta': downside_beta,
        'Max Drawdown': max_drawdown,
        'VaR 5%': var_5,
        'CVaR 5%': cvar_5,
        'P&L to Notional': pl_to_notional,
    }


def calculate_risk_metrics(performance_data: pd.DataFrame,
                           market_returns: Optional[pd.Series] = None,
                           periods_per_year: int = 12) -> pd.DataFrame:
    """
    Sharpe, beta and downside beta against the market, tail metrics, maximum
    drawdown, and total P&L over total traded notional.

    The market defaults to the `mkt_ret` column the engine writes (the
    equal-weighted panel). Pass `market_returns` aligned to the rows to use
    SPY instead. Downside beta is the beta over the months the market fell.
    """
    market = market_returns
    if market is None and 'mkt_ret' in performance_data.columns:
        market = performance_data['mkt_ret']
    metrics = _risk_metrics(performance_data['capital'],
                            performance_data['notional_traded'],
                            market, periods_per_year)
    metrics_df = pd.DataFrame(metrics.items(), columns=['Metric', 'Value'])
    return metrics_df.set_index('Metric')


def rename_columns(dfs: dict, mapping: dict) -> dict:
    """
    Renames the columns of each DataFrame in `dfs` by prepending the corresponding name from `mapping`.

    Args:
        dfs (dict): Dictionary mapping string names to DataFrames.
        mapping (dict): Dictionary mapping string names to descriptive labels.

    Returns:
        dict: Dictionary of DataFrames with renamed columns.
    """
    renamed_dfs = {}
    for df_name, df in dfs.items():
        renamed_dfs[df_name] = df.rename(columns={col: f"{mapping[df_name]} - {col}" for col in df.columns})
    return renamed_dfs


def find_column_by_keyword(df: pd.DataFrame, keyword: str) -> str:
    """
    Finds the renamed column containing the keyword (e.g., "capital", "notional_traded").

    Args:
        df (pd.DataFrame): DataFrame with renamed columns.
        keyword (str): The original column name keyword to search for.

    Returns:
        str: The actual column name in the DataFrame after renaming.
    """
    for col in df.columns:
        if keyword in col.lower():
            return col
    raise KeyError(f"Column containing '{keyword}' not found in DataFrame: {df.columns}")


def calculate_risk_metrics_final(performance_data: pd.DataFrame,
                                 periods_per_year: int = 12) -> dict:
    """
    Same metrics as calculate_risk_metrics on a frame whose columns were
    renamed by rename_columns.
    """
    capital_col = find_column_by_keyword(performance_data, "capital")
    notional_col = find_column_by_keyword(performance_data, "notional")
    try:
        market = performance_data[find_column_by_keyword(performance_data, "mkt_ret")]
    except KeyError:
        market = None
    return _risk_metrics(performance_data[capital_col],
                         performance_data[notional_col],
                         market, periods_per_year)


def calculate_risk_metrics_for_all(dfs: dict, mapping: dict) -> pd.DataFrame:
    """
    Calculates risk metrics for all DataFrames in `dfs` and returns a consolidated DataFrame.

    Args:
        dfs (dict): Dictionary mapping string names to DataFrames.
        mapping (dict): Dictionary mapping string names to descriptive labels.

    Returns:
        pd.DataFrame: DataFrame where each column corresponds to a DataFrame’s calculated risk metrics.
    """
    # Rename columns before processing
    renamed_dfs = rename_columns(dfs, mapping)

    # Compute risk metrics for each DataFrame
    metrics_dict = {mapping[df_name]: calculate_risk_metrics_final(df) for df_name, df in renamed_dfs.items()}

    # Convert dictionary to a DataFrame
    metrics_df = pd.DataFrame(metrics_dict)

    return metrics_df


def concatenate_returns(dfs: dict, mapping: dict) -> pd.DataFrame:
    """
    Extracts and concatenates the 'returns' column from all DataFrames into a single DataFrame.

    Args:
        dfs (dict): Dictionary mapping string names to DataFrames.
        mapping (dict): Dictionary mapping string names to descriptive labels.

    Returns:
        pd.DataFrame: DataFrame where each column is the returns time series of a strategy.
    """
    renamed_dfs = rename_columns(dfs, mapping)
    returns_df = pd.DataFrame()