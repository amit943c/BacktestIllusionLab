# Backtest Illusion Lab

**A research platform for studying false discovery, selection bias, and overstated performance in backtested trading strategies.**

---

## Why This Project Exists

Every year, thousands of backtests are run across quantitative finance — in hedge funds, asset managers, academic papers, and personal research. Many of these backtests produce attractive results: strong Sharpe ratios, smooth equity curves, and compelling narratives about discovered edge.

**Most of them are wrong.**

Not necessarily because of obvious bugs or bad data, but because of a far more subtle problem: **selection bias**. When a researcher tests hundreds or thousands of ideas and presents the best one, the winning strategy's backtest is systematically inflated. What looks like skill may simply be the expected maximum of a noisy distribution.

This project quantifies exactly how dangerous this problem is.

---

## What This Project Does

Backtest Illusion Lab generates large numbers of **random, noisy, permuted, and weak factor signals** and evaluates them under a disciplined long-only equity backtesting framework with transaction costs and delayed execution.

It then answers questions like:

- How many noisy strategies produce Sharpe ratios that look "good"?
- What does the "best" candidate strategy look like, and could it fool you?
- How much does in-sample performance degrade out of sample?
- How does the best-of-N selection bias scale with the number of strategies tested?
- How much apparent performance evaporates after transaction costs?

The answers are sobering — and they should change how you evaluate any backtest.

---

## Key Findings

Headline numbers below come from the canonical extended config:

```bash
python main.py --config config/extended.yaml
```

Extended run: **1,000 candidate strategies**, 101 large-cap US stocks that passed data-quality filters, 2010-2023, weekly rebalance, top-30 equal-weight portfolios, 10 bps transaction cost + 5 bps slippage.

| Metric | Value |
|--------|-------|
| Strategies tested | 1,000 |
| Median Sharpe | 0.671 |
| Best observed Sharpe | 0.862 |
| 95th percentile Sharpe | 0.757 |
| % with Sharpe > 0.75 | 7.3% |
| % with Sharpe > 1.0 | 0.0% |
| Best observed CAGR | 14.6% |
| Median max drawdown | -37.3% |
| Median information ratio vs SPY | -0.367 |
| Avg top-20 IS Sharpe | 1.004 |
| Avg top-20 OOS Sharpe | 0.478 |
| Avg IS-to-OOS Sharpe degradation | 0.526 (52.4%) |
| Avg transaction-cost drag | 0.303 Sharpe / 6.05 pct points CAGR |

### The illusion in numbers

The experiment shows how selecting the best performer from many trials inflates apparent performance. The best observed strategy reached Sharpe 0.862, while the median information ratio versus SPY was negative. That distinction matters: this is a long-only equity demonstration, so absolute returns include market exposure.

Testing 50 candidate strategies produced a 98.4% empirical probability of finding at least one with Sharpe above 0.75. But the top 20 in-sample strategies degraded from average Sharpe 1.004 in-sample to 0.478 out-of-sample.

For claims about alpha, focus on benchmark-relative metrics such as information ratio and post-selection out-of-sample degradation, not absolute long-only Sharpe alone.

---

## Architecture

```
backtest-illusion-lab/
├── app/                    # Streamlit dashboard
├── config/                 # YAML configurations (quick, default, article, extended)
├── data/
│   ├── raw/               # Raw ticker lists
│   └── processed/         # Cached market data (parquet)
├── outputs/
│   ├── charts/            # Publication-quality PNG/SVG charts
│   ├── tables/            # CSV summary tables
│   └── reports/           # Markdown research reports
├── src/
│   ├── data/              # Universe loading, Yahoo Finance fetcher, caching
│   ├── signals/           # Signal generation framework (8 generator types)
│   ├── portfolio/         # Top-N selection, equal-weight, rebalance logic
│   ├── backtest/          # No-lookahead backtest engine with costs
│   ├── experiments/       # Batch runner, IS/OOS split execution
│   ├── analytics/         # Distributions, best-of-N, false discovery analysis
│   ├── visualization/     # Matplotlib charts, publication styling
│   ├── reporting/         # Automated Markdown report generation
│   └── utils/             # Config, logging, reproducibility, validation
├── tests/                 # Unit tests
├── notebooks/             # Exploratory notebooks
├── main.py                # CLI pipeline entry point
├── requirements.txt       # Python dependencies
└── README.md
```

---

## Signal Generation Framework

The platform generates signals across four categories. Some are pure noise; others deliberately include weak or destroyed price-derived structure to mimic realistic research variants:

| Category | Types | Description |
|----------|-------|-------------|
| **Pure Random** | Normal, Uniform, Rank | i.i.d. noise with zero information content |
| **Noisy Factors** | Momentum + noise, Mean-reversion + noise | Real factors drowned in heavy noise (SNR ≈ 0) |
| **Permutation** | Shuffled ranks, Shuffled assignments | Destroy cross-sectional and temporal structure |
| **Weak Synthetic** | Controlled SNR | Tiny embedded signal (5% or less) buried in noise |

Every generated signal is fully traceable: seed, type, parameters, and timestamp are recorded as metadata.

---

## Methodology

1. **Universe**: S&P 500-style large-cap subset, benchmark = SPY
2. **Signal generation**: configurable signal count across 8 generator types with independent deterministic seeds
3. **Portfolio construction**: Top-30 stocks by signal rank, equal weight, weekly rebalance (Fridays)
4. **Backtest execution**: No-lookahead (1-day trade delay), 10 bps transaction cost + 5 bps slippage
5. **Performance measurement**: CAGR, standard annualized Sharpe, Sortino, max drawdown, turnover, information ratio, skew, kurtosis
6. **False discovery analysis**: empirical best-of-N resampling, exceedance probabilities, IS/OOS degradation
7. **Reporting**: Automated charts, CSV tables, Markdown research reports

---

## Experiment Design

### Full-Period Analysis (2010–2023)
All configured signals are backtested over the configured date range. This characterizes how noisy long-only portfolio rules behave during the selected market period, including both market beta and selection effects.

### In-Sample / Out-of-Sample Split
The top in-sample strategies are selected, then their out-of-sample performance is reported without re-ranking. This is a post-selection test of degradation, not proof that market regime change is irrelevant.

### Best-of-N Bias
Empirical resampling shows how the expected best observed metric rises mechanically as the number of tested strategies increases.

### False Discovery Heatmap
The heatmap reports the empirical probability that at least one strategy exceeds a chosen threshold for each number of tested strategies.

---

## Generated Outputs

The pipeline writes publication-ready outputs after each run:

- `outputs/charts/` — histograms, equity curves, best-of-N chart, false-discovery heatmap, and cost-impact chart
- `outputs/tables/` — full strategy summary, top strategies, IS/OOS comparison, best-of-N table, and false-discovery probabilities
- `outputs/reports/` — Markdown research reports generated from the current run

Generated outputs are intentionally not treated as source of truth. If code, data, or config changes, rerun the pipeline before publishing numbers.

---

## All Visuals Produced

The article run generates 9 publication-quality PNG charts:

1. **Sharpe ratio histogram** — Distribution across candidate strategies
2. **CAGR histogram** — Return distribution
3. **Max drawdown distribution** — Risk profile
4. **Equity curves** — Top 5 candidate strategies vs. median vs. benchmark
5. **Best-of-N bias chart** — Selection bias scaling
6. **False discovery heatmap** — Probability of false discovery by N and threshold
7. **IS vs OOS equity curves** — Performance degradation
8. **IS vs OOS scatter** — Correlation between in-sample and out-of-sample Sharpe
9. **Transaction cost impact** — Gross vs. net performance

---

## Quick Start

### Installation

```bash
git clone https://github.com/amittomar/backtest-illusion-lab.git
cd backtest-illusion-lab
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Tests

```bash
pytest
```

### Quick Demo (50 strategies, ~5 minutes)

```bash
python main.py --quick
```

### Full Research Run (500 strategies)

```bash
python main.py
```

### Extended Experiment (1000 strategies)

```bash
python main.py --config config/extended.yaml
```

### Article Experiment (200 strategies)

```bash
python main.py --config config/article.yaml
```

### Launch Dashboard

```bash
python main.py --dashboard
```

### CLI Options

| Flag | Description |
|------|-------------|
| `--config PATH` | Path to YAML config file |
| `--quick` | Use the quick demo configuration |
| `--skip-fetch` | Skip data download, use cached data |
| `--export-only` | Regenerate charts/tables/reports only |
| `--dashboard` | Launch the Streamlit dashboard |
| `--log-level LEVEL` | Set logging verbosity (DEBUG, INFO, WARNING, ERROR) |

---

## Configuration

All experiment parameters are controlled through YAML config files:

- `config/default.yaml` — Standard research run (500 strategies)
- `config/quick.yaml` — Fast demo (50 strategies, smaller universe)
- `config/article.yaml` — Article-grade public run (200 strategies, 2010-2023)
- `config/extended.yaml` — Deep experiment (1000 strategies, longer history)

Key parameters include universe size, date range, train/test split, number of strategies, rebalance frequency, transaction costs, and analysis thresholds.

---

## Assumptions and Limitations

- **Survivorship bias**: The universe is based on current S&P 500 constituents, not historical membership
- **Equal weight only**: Real strategies may use optimization-based weighting
- **Simplified costs**: Fixed basis-point transaction costs, no market impact modeling
- **No capacity constraints**: Does not model liquidity limitations
- **Single asset class**: US large-cap equities only
- **Signal types are illustrative**: Not an exhaustive taxonomy of factor research

These simplifications are deliberate — the goal is to demonstrate the statistical phenomenon of false discovery, not to build a production trading system.

---

## Engineering Standards

- **Modular design**: Each module has a single, clear responsibility
- **Type hints**: All function signatures are typed
- **Docstrings**: Every public function is documented
- **Logging**: Structured logging throughout (no print statements)
- **Config-driven**: All parameters in YAML, no magic numbers in code
- **Reproducible**: Fixed seeds, deterministic pipelines, verification helpers
- **Tested**: Unit tests for signal generation, backtest engine, analytics, and validation
- **Clean exports**: Charts in PNG (optionally SVG), tables in CSV, reports in Markdown

---

## Future Extensions

- Walk-forward validation with rolling IS/OOS windows
- White's Reality Check and StepM implementation
- Signal-weighted and optimization-based portfolio construction
- Multi-asset universe (international equities, fixed income)
- Historical index membership for survivorship-bias correction
- Bayesian false discovery rate estimation
- Interactive Plotly charts in the dashboard
- Docker containerization for reproducible environments
- CI/CD pipeline for automated testing

---

## Contributing

Contributions are welcome. Please open an issue to discuss significant changes before submitting a pull request.

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## References

- Harvey, Liu, and Zhu (2016). *...and the Cross-Section of Expected Returns*. Review of Financial Studies.
- McLean and Pontiff (2016). *Does Academic Research Destroy Stock Return Predictability?* Journal of Finance.
- White (2000). *A Reality Check for Data Snooping*. Econometrica.
- Bailey, Borwein, Lopez de Prado, and Zhu (2014). *Pseudo-Mathematics and Financial Charlatanism*. AMS Notices.
- Lopez de Prado (2018). *Advances in Financial Machine Learning*. Wiley.

---

*Built as a research tool for the quantitative finance community. If you find this useful, please star the repository and share with colleagues who might benefit from a healthy dose of backtest skepticism.*
