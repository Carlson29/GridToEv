# Load test: prediction API

Tests `POST /predict/from-dataset` with [k6](https://k6.io) and records a bottleneck that was found and fixed.

## Result

Median of three 20-second rounds, old and new code run alternately on the same machine.

| Users | Measure | Before | After |
| --- | --- | --- | --- |
| 1 | Median response | 189 ms | 89 ms |
| 1 | 95th percentile | 2.21 s | 0.23 s |
| 1 | Requests per second | 1.9 | 9.7 |
| 10 | Median response | 2.97 s | 0.79 s |
| 10 | 95th percentile | 8.81 s | 1.62 s |
| 10 | Requests per second | 2.2 | 10.6 |

No request failed in any of these rounds. The k6 metrics for each round are in `results/`.

## Cause

One prediction runs seven gradient-boosting models. By default scikit-learn shares every tree out
across all CPU cores (14 here). For a single row, coordinating the threads costs more than the work
itself, and concurrent requests compete for the same cores.

## Fix

- Limit scikit-learn to one OpenMP thread while predicting a single row.
- Convert the input row to `float64` once, instead of once per model.

Predictions are unchanged: 120 compared before and after were identical, and 500 predictions made
with 20 threads matched the same predictions made one at a time.

## Limits

- This was a busy Windows laptop running other programs, with k6 in Docker on the same machine.
  Results varied between rounds: at 10 users, throughput rose between 2.4 and 5.1 times.
  Treat the numbers as a comparison, not as the capacity of a server.
- After the fix, 10 users get about the same throughput as one, so one API process is still the
  limit. Running several workers is the next thing to test.

## Run it

With Docker running, from Git Bash (`run.sh` starts and stops the API):

```bash
loadtest/run.sh my-label dataset 10
```
