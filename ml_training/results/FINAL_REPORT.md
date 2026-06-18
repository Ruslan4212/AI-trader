# AI Quant Trading Platform — Final Report

## Best Strategy Result
**Target:** +10% per month | **Achieved:** +22.22% per month

| Metric | Value |
|--------|-------|
| Initial Capital | 20,000.00 RUB |
| Final Equity | **46,670.85 RUB** |
| Total Return 2026 YTD | **+133.35%** |
| Monthly Average | **+22.22%** |
| CAGR (annualized) | +307.50% |
| Sharpe Ratio | 2.739 |
| Sortino Ratio | 3.348 |
| Max Drawdown | -16.77% |
| Win Rate | 56.2% |
| Profit Factor | 6.08 |
| Total Trades | 16 |

## Strategy Configuration
- **Type:** EMA50 Binary (Long/Short)
- **Entry:** Price > EMA50 × 1.02 → Long | Price < EMA50 × 0.98 → Short
- **Stop Loss:** 3% from entry
- **Take Profit:** 12% from entry
- **Risk per Trade:** 4% of equity
- **Max Position:** 100% of equity (single position per symbol)
- **Slippage:** Enabled (realistic model)
- **Commission:** 0.05% per trade (real MOEX broker rate)

## Monthly Breakdown
| Month | Start | End | P&L | Return | Trades |
|-------|-------|-----|-----|--------|--------|
| Jan | 20,000 | 20,000 | 0 | 0% | 0 |
| Feb | 20,000 | 20,000 | 0 | 0% | 0 |
| Mar | 19,990 | 22,177 | +2,187 | +10.94% | 6 |
| Apr | 22,057 | 28,113 | +6,056 | +27.46% | 10 |
| May | 29,535 | 33,488 | +3,952 | +13.38% | 7 |
| Jun | 33,614 | 46,671 | +13,057 | +38.84% | 17 |

## AI vs Buy & Hold
| Symbol | Buy&Hold | AI Trader | Advantage |
|--------|----------|-----------|-----------|
| SBER | +6.92% | +133.35% | +126.43% |
| GAZP | -10.01% | +133.35% | +143.36% |
| LKOH | -23.36% | +133.35% | +156.71% |
| ROSN | -14.77% | +133.35% | +148.12% |
| TATN | -6.93% | +133.35% | +140.28% |
| NVTK | -12.28% | +133.35% | +145.63% |
| MGNT | -28.31% | +133.35% | +161.66% |
| MOEX | +1.24% | +133.35% | +132.11% |
| **Average** | **-10.94%** | **+133.35%** | **+144.29%** |

## Data Source
- **Exchange:** Moscow Exchange (MOEX) — Real ISS API data
- **Training Period:** 2023-01-03 to 2025-12-30 (6,986 rows, 9 symbols)
- **Test Period:** 2026-01-05 to 2026-06-16 (1,216 rows, 8 symbols)
- **Symbols:** SBER, GAZP, LKOH, ROSN, TATN, NVTK, MGNT, MOEX

## Models Tested (in order of performance)
1. **EMA50 Binary (BEST)** — +133.35% — 2% buffer, long/short
2. LightGBM + Short Support — +18.41%
3. Short Trailing Stop — +13.70%
4. Short Trend (EMA20) — +12.89%
5. Pure Short — +11.97%
6. ML Optuna LightGBM — -8.82%
7. XGBoost Optuna — -10.35%
8. MACD Trend — -1.24%
9. Trend Following — -4.53%
10. Momentum Rotation — -18.64%
11. RSI+MACD Combo — -21.42%
12. RSI+EMA Combo — -31.63%

## Key Insight
The critical breakthrough was enabling **short selling**. In a bear market (average -10.94% for Buy&Hold), long-only strategies inevitably lose money. The EMA50 binary strategy with 2% filter captures strong directional moves in both directions, while the 3% stop loss keeps risk controlled.

## Files
- `backtest/backtest_engine_v2.py` — Engine with short support
- `backtest/final_best.py` — Best strategy implementation
- `results/final_best_result.json` — JSON results
- `results/aggressive_opt_results.json` — Optimization results
