# V5.62 — broad productivity prior helps active decisions but fails full gate

[Protocol freeze](https://github.com/Player-i/earthquake-forecasting/commit/4fdf109c64528da6f02cab0e815f8a279deb622c) · [Roundoff-only correction](https://github.com/Player-i/earthquake-forecasting/commit/0223b4cbcf2afd2386263abc3af3c4b9d51c0377) · [Full aggregate scores](synthetic_summary.csv)

**Synthetic-only mechanism test, no USGS score.** Five new processes
with 500 simulated independent sequences each, distinct from V5.60.
The evidence-weighted multi-decade productivity model compared with
unchanged V5.47 and the duration-matched V5.29 reference.

| Simulated process | M3+ hits | M4+ hits | Joint nats/decision vs V5.47 (95%) | Joint nats/decision vs V5.29 (95%) | Active total nats vs V5.47 | Active total nats vs V5.29 |
|---|---:|---:|---:|---:|---:|---:|
| rare_omori | 17 | 1 | +0.00048 (-0.00101, +0.00203) | -0.00309 (-0.01251, +0.00856) | +1.24 | +7.67 |
| broad_omori | 135 | 30 | +0.00759 (+0.00075, +0.01442) | +0.00893 (-0.00453, +0.02282) | +11.94 | +23.87 |
| episodic_background | 367 | 105 | +0.01953 (+0.01352, +0.02580) | +0.57188 (+0.48969, +0.65462) | +11.79 | +320.04 |
| variable_branching | 158 | 48 | -0.00652 (-0.01846, +0.00628) | -0.00203 (-0.02464, +0.02148) | +9.08 | +32.60 |
| nonuniform_dropout | 122 | 29 | +0.00605 (-0.00015, +0.01234) | +0.01274 (-0.00424, +0.03029) | +6.36 | +27.38 |

All ten primary active-window log contributions were positive, but
all ten quiet-window contributions were negative. The joint point
gains versus V5.47 were positive on four scenarios; the variable
branching scenario lost 0.00652 nats/decision. The broad-Omori
adjusted lower endpoints did not establish positive skill against
either reference. The candidate lost M4 binary score on the rare
scenario versus both references and on nonuniform dropout versus
V5.47. Consequently the preregistered robustness gate failed.
No model promotion, no selecting an ablation after the scores.

Evidence supports a tradeoff between the low-productivity prior's
quiet-window calibration and the broad prior's active-window
calibration under these simulated assumptions. These five distributions
are simplified, and the generated outcomes are not an independent
operational earthquake catalog. V5.60 and V5.62 used distinct DGPs,
so their numerical stress results are not direct matched comparisons.
The 0.57188-nat improvement against V5.29 in the episodic background
scenario is not an estimate of performance against issued USGS.

Independent quadrature and baseline identity tests passed; a numerical
correction before score access allowed only 1e-12 roundoff on class
probability bounds. No model, simulation or advancement criterion was
changed. Reproduce:
```bash
python -m pytest -q forecast_v562/test_model.py
python -m forecast_v562.synthetic verify
```
All previous ledgers are preserved. V5.61 found no new eligible
operational monthly panel. The next scientific priority is independently
authenticated, mature new target releases, not optimizing these
examined synthetic panels or changing the real-world endpoint.
