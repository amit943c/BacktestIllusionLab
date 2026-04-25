# Backtest Illusion Lab — Main Findings Report

## Experiment Setup

- **Number of candidate strategies tested:** 1000
- **Universe:** sp500 (max 200 stocks)
- **Date range:** 2010-01-01 to 2023-12-31
- **In-sample cutoff:** 2019-12-31
- **Rebalance frequency:** weekly
- **Portfolio size:** top 30 equal-weight
- **Transaction costs:** 10 bps + 5 bps slippage

## Methodology

We generated a large number of pure-noise, noisy-factor, permuted, 
and weak synthetic signals. Each signal was evaluated under the 
same disciplined backtesting framework with realistic costs and no 
lookahead bias. The goal is to characterize the distribution of outcomes 
from a noisy research process and quantify the risk of mistaking 
post-selection performance for durable edge.

## Key Findings

### Sharpe Ratio Distribution (n=1000)

| Statistic | Value |
|-----------|-------|
| Mean | 0.668 |
| Median | 0.6713 |
| Std Dev | 0.0565 |
| 95th Percentile | 0.7574 |
| 99th Percentile | 0.791 |
| Maximum | 0.8624 |

### CAGR Distribution

| Statistic | Value |
|-----------|-------|
| Median CAGR | 0.1079 |
| 95th Percentile | 0.1263 |
| Best Observed | 0.1465 |

### Best-of-N Bias

|   n_strategies |   mean_best |   median_best |   p5_best |   p95_best |   std_best |
|---------------:|------------:|--------------:|----------:|-----------:|-----------:|
|             10 |      0.7523 |        0.7507 |    0.703  |     0.8084 |     0.0314 |
|             50 |      0.7925 |        0.7865 |    0.7552 |     0.8624 |     0.0269 |
|            100 |      0.8065 |        0.8078 |    0.7687 |     0.8624 |     0.0263 |
|            250 |      0.8255 |        0.8239 |    0.7881 |     0.8624 |     0.0244 |
|            500 |      0.8384 |        0.8369 |    0.8078 |     0.8624 |     0.0219 |
|           1000 |      0.8501 |        0.8624 |    0.8102 |     0.8624 |     0.0168 |

### False Discovery Probability

|       |   N=10 |   N=50 |   N=100 |   N=250 |   N=500 |   N=1000 |
|:------|-------:|-------:|--------:|--------:|--------:|---------:|
| >0.5  | 1      |  1     |       1 |       1 |       1 |        1 |
| >0.75 | 0.5285 |  0.984 |       1 |       1 |       1 |        1 |
| >1.0  | 0      |  0     |       0 |       0 |       0 |        0 |
| >1.25 | 0      |  0     |       0 |       0 |       0 |        0 |
| >1.5  | 0      |  0     |       0 |       0 |       0 |        0 |
| >2.0  | 0      |  0     |       0 |       0 |       0 |        0 |

### In-Sample vs Out-of-Sample Degradation

Average Sharpe degradation of top IS strategies: **0.53**

|   signal_id |   is_sharpe |   oos_sharpe |   degradation |
|------------:|------------:|-------------:|--------------:|
|         576 |      1.0509 |       0.3999 |        0.651  |
|         610 |      1.0396 |       0.5778 |        0.4618 |
|         617 |      1.0283 |       0.5037 |        0.5246 |
|         572 |      1.0258 |       0.4298 |        0.596  |
|         989 |      1.0239 |       0.6631 |        0.3608 |
|         634 |      1.0231 |       0.4018 |        0.6213 |
|         553 |      1.0192 |       0.474  |        0.5452 |
|         900 |      1.0108 |       0.4734 |        0.5374 |
|         564 |      1.0091 |       0.4078 |        0.6013 |
|         624 |      0.9997 |       0.5639 |        0.4358 |

### Confidence Intervals (Bootstrap)

| Statistic | Interval |
|-----------|----------|
| median_90% | [0.6674, 0.6744] |
| max_90% | [0.8102, 0.8624] |
| median_95% | [0.6671, 0.6754] |
| max_95% | [0.8102, 0.8624] |
| median_99% | [0.6654, 0.677] |
| max_99% | [0.8092, 0.8624] |

## Interpretation

Even with noisy or weak signals, a researcher who tests enough strategies will 
inevitably find several that appear to deliver strong backtested 
performance. This is not evidence of alpha — it is the mechanical consequence of 
selection from a distribution. The best-of-N analysis demonstrates that 
the expected maximum Sharpe ratio scales predictably with the number of 
strategies tested.

## Limitations

- Universe restricted to large-cap US equities (survivorship bias not fully addressed)
- Equal-weight portfolios only — real strategies may use optimization
- Transaction cost model is simplified (fixed basis points)
- Does not account for market impact or capacity constraints
- Signal types are illustrative, not exhaustive

## Why This Matters

These results underscore the importance of:
1. Out-of-sample validation before trusting any backtest
2. Adjusting significance thresholds for the number of strategies tested
3. Viewing exceptional backtest performance with deep skepticism
4. Requiring economic rationale alongside statistical evidence
5. Using techniques like White's Reality Check or step-down methods for multiple testing correction