# Regime shifts and delayed feedback

Each of the 96 evaluation recordings contains 240 H4 terminal forecasts. All methods share origins and target noise. Origin (t)'s outcome is first exposed at (t+4). The conditional Gaussian forecasts and convex mixtures are scored by analytic log density; MSE uses each forecast's mean. The fixed-share literature informs the hindsight comparator and the delay construction uses interleaved exponential weights. The discounted and rolling-change policies are empirical comparators.

| Scenario | Frozen high-state gate | Fixed half mixture | Delayed Hedge | Discounted risk | Change fallback |
|---|---:|---:|---:|---:|---:|
| Stable | −173.4 | −135.0 | −177.0 | −178.0 | −173.3 |
| Abrupt | +57.5 | −14.5 | +20.0 | **−95.8** | −89.2 |
| Gradual | +113.5 | +14.8 | +17.0 | **−66.5** | −62.3 |
| Recurrent | +168.1 | +43.4 | +45.0 | **−32.7** | −18.6 |
| Hidden reversal at start | +513.1 | +223.5 | +15.2 | **+8.6** | +23.4 |

Values are mean cumulative **unclipped** excess squared loss versus protected local, per recording. In abrupt reversal the discounted policy took a median **8 origins** to reach weight ≤0.25 at an active negative-state decision, and **13** to reach weight ≥0.75 after restoration. Its first-12-transition loss was **14.45** compared with **11.79** for the half mixture, even though its whole-run excess was much lower. On the recurrent case, false fallback in positively coupled active origins was **13.5%**. Hidden first-origin reversal still incurred excess loss. The previous synthetic calibration decision was instantiated as the original high-state rule with current fitted experts. The context-risk rule selected the same active states in stable development.

Scores split the bound-relevant weighted clipped expert loss and regret from scientific original MSE. Raw results report 96-recording intervals, clipped point excess, regret versus best static and three-switch hindsight, mixture NLL, escape and recovery censoring. The comparisons use full-information feedback about both experts after the same outcome, including experts that were not deployed. [Online raw results](raw/online/online_results.json) · [Safety assumptions](SAFE_ROUTING_IMPOSSIBILITY_AND_ASSUMPTIONS.md)
