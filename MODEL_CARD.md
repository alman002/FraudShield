# FraudShield model card

**Version 1.0.0** · [Benchmark record](docs/benchmarks.json) · [Training code](fraudshield/train.py)

## Intended use

FraudShield demonstrates how to prioritize a queue of synthetic card transactions for human review. It is designed for ML engineering education, reproducible benchmarking and local software testing. A flag is a suggestion to inspect an event. It cannot establish fraud, justify a declined payment or support an adverse decision about a person.

## Data and provenance

The [generator](fraudshield/data.py) produces 50,000 events over 120 days starting January 1, 2025, using NumPy seed 42. All events are synthetic. It samples hour-of-day activity, a slowly rising online share, category-specific spending, rounded ATM amounts, device changes, distance and velocity. Fraud is a Bernoulli draw from a noisy function of the event, including interactions and gradual drift.

The historical average and prior-hour count represent simulated point-in-time summaries. The generator has no persistent cardholders, no real bank records and no rolling account ledger. It assumes these summaries are known at authorization time. Real systems would need point-in-time joins and a strategy for new accounts with no previous spend.

| Split in time order | Rows | Fraud | Prevalence | Use |
|---|---:|---:|---:|---|
| Earliest 60% | 30,000 | 233 | 0.777% | Fit transformations, class weights, reference values and estimators |
| Next 20% | 10,000 | 93 | 0.930% | Select model and operating point |
| Latest 20% | 10,000 | 105 | 1.050% | Evaluate frozen choices |

Exact UTC boundaries appear in the benchmark record. Tied timestamps stay in the same split. Only the ten declared transaction fields enter the pipeline. The outcome is passed separately during training.

## Model and decision rule

The pipeline derives log amount, log spend ratio, log velocity, log account age, log distance, two device and geography indicators, cyclic UTC hour and weekend status. It standardizes numerical features and one-hot encodes channel and category.

Candidates include a prior-only dummy, balanced logistic regression, a balanced-subsample random forest and a histogram XGBoost classifier with the training negative-to-positive ratio as its positive weight. Each candidate receives its own validation F1-maximizing threshold, with ties resolved toward the higher threshold. The largest validation average precision selects the served pipeline. There is no refit on validation or test data.

**Selected model** — Logistic Regression, validation AP 0.1142. Flag a transaction if its score is at least 0.8605881829485259. Class weighting changes the meaning of the score. A score of 0.90 does not imply that 90% of similar transactions are fraudulent.

## Evaluation

The [comparison table](README.md#benchmark) reports all candidates. With the selected policy, 283 of 10,000 held-out events enter the queue.

| Actual label | Sent for review | Below threshold |
|---|---:|---:|
| Fraud | 32 | 73 |
| Legitimate | 251 | 9,644 |

Precision was 11.31% and recall was 30.48%. A queue of this size contains about one labeled fraud per nine reviews. The system missed 73 of 105 positives. Test AP was 0.0734 against 0.0105 for a constant score. The different ranking on the later period illustrates the uncertainty of selecting a model with few positives and a changing event distribution.

## Local explanations

For a transaction with score s, replace one raw input with its training reference, rebuild all derived features and score again. The impact is s minus the replacement score. Positive values indicate a higher score with the observed input. The API returns the three largest absolute changes. References use the mode for categories and booleans, a central training timestamp and the nearest observed median for numeric values.

These effects are sensitive to the reference. They can create unusual combinations of correlated fields, need not sum to the risk score and have no causal interpretation.

## Limits and deployment boundary

- The synthetic label mechanism omits chargeback delays, intervention effects, evolving attack strategies and customer histories. Performance on real payments is unknown.
- A single time split cannot establish stability. No demographic attributes are generated, so the benchmark cannot assess demographic fairness. Geography, device and spending patterns can act as proxies.
- F1 treats precision and recall symmetrically. It ignores transaction losses, analyst capacity and the cost of false alarms.
- Before operational use, validate on authorized data with mature labels, backtest across several windows, calibrate scores and set a review budget. Monitor prevalence, feature drift, delayed recall, reviewer workload and subgroup performance.
- Keep the demo on loopback. It has no identity layer, rate limiter or durable audit trail. Use synthetic inputs only. Joblib deserialization requires trusted artifacts. Retrain from source instead of loading a file from an unknown publisher.
