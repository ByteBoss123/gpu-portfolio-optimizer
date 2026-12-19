# GPU Batched Portfolio Optimizer (CUDA C++)

Solves thousands of long-only mean-variance portfolio problems at once on the GPU, one warp per problem and one lane
per asset, then backtests the resulting monthly-rebalanced portfolios out of sample on real data.

**Problem:** minimize w'Σw − λ·μ'w subject to Σw = 1 and 0 ≤ w ≤ 20%, solved with FISTA (accelerated projected
gradient, 3,000 iterations, step 1/L with L = 2·λmax(Σ)). The projection onto the capped simplex uses bisection on the
threshold. In the CUDA kernel each lane keeps one covariance row in registers, and warp shuffles do the matrix-vector
product and the bisection sums with no shared memory.

**Inputs:** at each of 108 month starts (2018–2026), a trailing 252-day Ledoit-Wolf covariance and mean of daily
returns for 30 real ETFs and stocks, crossed with 32 risk-aversion levels λ (0 = minimum variance), giving 3,456
problems. Data: Yahoo Finance via yfinance, in `data/`.

## Results (Kaggle, NVIDIA Tesla T4 vs 4-vCPU Xeon)

| | Time for 3,456 problems | |
|---|---:|---|
| OpenMP CPU, 4 threads, same algorithm | 74.5 s | |
| CUDA, one warp per problem | **3.79 s** | **19.7x** |

- **Correctness:** CPU and GPU weights agree to 8.5e-15. Against cvxpy (Clarabel interior point) on 300 random
  problems, the worst objective gap is 7.0e-9 (median 6.1e-10) and the largest weight difference is 5.2e-4.
- The GPU kernel runs in double precision, which the T4 executes at 1/32 of its FP32 rate. A float32 variant with an
  exact sort-based projection is the obvious next step.

**Out-of-sample backtest** (weights set from trailing data only, held one month, 2023-01-03 to 2026-12-18):

| Portfolio | Annual return | Annual vol | Sharpe | Max drawdown |
|---|---:|---:|---:|---:|
| Equal weight | 19.6% | 11.9% | 1.65 | 14.3% |
| Minimum variance | 8.0% | **6.1%** | 1.31 | **6.2%** |
| Mean-variance (λ = 0.032) | 13.4% | 8.6% | 1.56 | 7.9% |

Minimum variance roughly halved volatility and drawdown but did not beat equal weight on Sharpe in this period. Over
the full 2018–2026 window, mean-variance matched equal weight's Sharpe (0.95) at 58% of its volatility.

## Run
```bash
python python/prepare_data.py
make ARCH=sm_75
OMP_NUM_THREADS=4 ./bin/portfolio_cpu portfolio inputs/po results/w_cpu.bin 3000
./bin/portfolio_gpu portfolio inputs/po results/w_gpu.bin 3000 5
python python/analyze.py results/w_cpu.bin results/w_gpu.bin 300
```
