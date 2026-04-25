# False Discovery in Backtesting — Detailed Analysis

## The Core Problem

When a researcher tests N strategies and selects the best performer, 
the selected strategy's backtest is upward-biased. This report 
quantifies how severe this bias becomes as N grows.

## Setup: 1000 Candidate Strategies

The candidate set mixes pure-noise, noisy-factor, permuted, and weak synthetic signals. 
Despite this:

- **0.0%** of candidates achieved Sharpe > 1.0
- **0.0%** of candidates achieved Sharpe > 1.5
- The best candidate had Sharpe = 0.86

## Best-of-N Selection Bias

The table below shows how the expected best Sharpe ratio escalates 
as more strategies are tested:

|   n_strategies |   mean_best |   median_best |   p5_best |   p95_best |   std_best |
|---------------:|------------:|--------------:|----------:|-----------:|-----------:|
|             10 |      0.7523 |        0.7507 |    0.703  |     0.8084 |     0.0314 |
|             50 |      0.7925 |        0.7865 |    0.7552 |     0.8624 |     0.0269 |
|            100 |      0.8065 |        0.8078 |    0.7687 |     0.8624 |     0.0263 |
|            250 |      0.8255 |        0.8239 |    0.7881 |     0.8624 |     0.0244 |
|            500 |      0.8384 |        0.8369 |    0.8078 |     0.8624 |     0.0219 |
|           1000 |      0.8501 |        0.8624 |    0.8102 |     0.8624 |     0.0168 |

## Probability of False Discovery

This table shows the probability that at least one candidate strategy 
exceeds a Sharpe threshold, given N strategies tested:

|       |   N=10 |   N=50 |   N=100 |   N=250 |   N=500 |   N=1000 |
|:------|-------:|-------:|--------:|--------:|--------:|---------:|
| >0.5  | 1      |  1     |       1 |       1 |       1 |        1 |
| >0.75 | 0.5285 |  0.984 |       1 |       1 |       1 |        1 |
| >1.0  | 0      |  0     |       0 |       0 |       0 |        0 |
| >1.25 | 0      |  0     |       0 |       0 |       0 |        0 |
| >1.5  | 0      |  0     |       0 |       0 |       0 |        0 |
| >2.0  | 0      |  0     |       0 |       0 |       0 |        0 |

## Transaction Cost Reality Check

Average cost drag on Sharpe: 0.303

Average cost drag on CAGR: 6.05%

## Recommendations for Practitioners

1. Always reserve an out-of-sample period and never optimize on it
2. Report how many strategies were tested alongside performance metrics
3. Apply Bonferroni or BH corrections when reporting p-values
4. Require an economic story — statistical significance alone is insufficient
5. Use walk-forward validation rather than a single IS/OOS split
6. Separate absolute long-only performance from benchmark-relative alpha claims