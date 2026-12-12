# etasfast

Space-time ETAS fitting, weekly forecasting and catalogue simulation in C, with the same answers as the ETH Zurich `etas` package (4.1.0). Built for the project's 57 plate-boundary zones; works on any catalogue and region polygon.

Speed on this machine (2 cores):
- fitting all 57 zones: 141x faster with the package's stopping rule (1,966 s to 13.9 s); 107x with a 1000x stricter rule;
- weekly forecasts and scores: 30x;
- simulator: 436x.

The validation, including why "same answers" means a fixed point of the package's own EM step, is in `results/speed_report.md`.

## Build

```sh
sh build.sh            # gcc with OpenMP; pair loops vectorized (512-bit where the CPU has AVX-512), the rest strict IEEE
```

`import etasfast` rebuilds the library by itself when a C source is newer than `etasfast/libetasfast.so`.

## Fit

```python
import sys; sys.path.insert(0, "etasfast")
import etasfast as ef

zone = ef.Zone(catalog, shape_coords, mc=5.0)      # catalog: id, latitude, longitude, time, magnitude
res = ef.fit(zone, theta0)                           # theta0: dict with the package's parameter names
res["theta"], res["P_background"], res["iterations"], res["invert_s"]
```

`Zone` takes the package's settings with the same defaults: `auxiliary_start` 1990-01-01, time window 2000-01-01 to 2020-01-01, `delta_m` 0.1, `coppersmith_multiplier` 100, `bw_sq` 900. It also takes `bg_term`, an extra background term per target quake (the hook for slow slip); its rate comes back as `log10_iota`.

Ways to fit:
- `fit(zone, theta0)`: the package's stopping rule (sum of parameter changes below 0.001).
- `fit(zone, theta0, tol=1e-6)`: tight. The same EM path until the step is below 0.001, then Anderson acceleration.
- `fit(zone, theta0, tol=1e-10)`: the reference solver, at the fixed point itself, also in the few zones where the likelihood is nearly flat.
- `fit(zone, theta0, mode="reference")`: the package's own inner optimizer (L-BFGS-B) on the C objective, for checks.

`ef.estep(zone, theta, P_background_prev)` runs one expectation step and returns the pair probabilities, background probabilities, expected aftershocks per quake, and the expected background count.

## Forecast

`etasfast.forecast` has:
- `strong_weeks` and `basic_weeks`: direct expected counts in 28 sub-bins of each week;
- `cascade`: the renewal-equation cascade;
- `window`: triggered density at points over a week;
- `gauss_density`: the background density.

`bench/score_fast.py` uses them to give the same output as the study's `score_zone_final`.

## Simulate

```python
from etasfast.simulate import simulate_window
counts = simulate_window(params, t0, t1, hist_t, hist_lat, hist_lon, hist_m, coords, mc_min, beta,
                         bg_rate=10**params["log10_mu"] * area, cand_lat=..., cand_lon=..., cand_p=...,
                         disks=[(lat, lon, 100.0)], nsim=20000, seed=1)
# counts: nsim x (3 + n_disks): events in the region in [t0, t1): all, background, triggered; then per disk
```

It uses the sampling rules of the package's `simulate_catalog_continuation`:
- the history's aftershocks in the window;
- background placement from the fitted background quakes with Gaussian offsets;
- the tapered Omori delays, the distance law and truncated Gutenberg-Richter magnitudes;
- aftershocks outside the region keep triggering, and the region filter comes at the end.

## Tests

```sh
python -m pytest -q tests      # needs the etas package and the project data (QUAKE_WORKDIR)
```

The six checks compare with the package itself:
1. the incomplete gamma function;
2. the pairs and the region area;
3. the expectation step, quake by quake;
4. the fitted answer is a fixed point of the package's EM step;
5. the stopping rule;
6. the C maximization step against the Python version.

## Files

- `csrc/etasfast.c`: strict-IEEE C. Holds:
  - the incomplete gamma function and the pairs;
  - the reference expectation step;
  - the maximization step: rest terms, series pair sums and damped Newton;
  - the forecasts and the simulator.
- `csrc/hot.c`: vectorized pair loops (compiled with `-ffast-math`). Holds:
  - the expectation-step passes and the moment pass;
  - the old-quake sums of the forecasts and the target densities.
- `etasfast/`: the Python wrapper. `core.py` (bindings), `fit.py`, `forecast.py`, `simulate.py`.
- `bench/score_fast.py`: the study's weekly scorer on the C loops.
