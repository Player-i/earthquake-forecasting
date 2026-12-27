# V5.60 · Cluster-aware maximum-event probability (synthetic-only first test)

## Frozen hypothesis

V5.47 integrates uncertain recent background activity but assumes conditional
Poisson counts. A secondary triggering mechanism can induce clusters and shift
the probabilities of any M3 or M4 event in a fixed window without a proportional
change in expected count. Use only published post-mainshock M3+ report times
(up to and including the issue's catalog cutoff d) and the M4+ count, with
the prior V5.47 magnitude share rule q4. No fitted parameters, observed
assessment labels, or previously studied target probabilities enter this
model. The model is a deliberately simplified unmarked Hawkes process:
future event magnitude class is an independent Bernoulli mark, and triggering
does not depend on it. This is not a claim of physical completeness.

For t > 0 the conditional M3 rate is:

    A/(t+.05) + kappa/tau sum_{ti<t} exp(-(t-ti)/tau)

A ~ Gamma(shape .25, rate 2), exactly the V5.29 immigrant prior;
tau=7 days (one weekly forecast period), and a subcritical branching ratio
kappa in {0,.25,.5} with prior weights {.5,.25,.25}. The grid expresses
structural uncertainty about modest branching, not fitted seismic parameters.
Same-timestamp events cannot trigger each other. The conditional likelihood
through cutoff factors into exp(-A F-kappa E) times the product of intensities,
where F=log1p(d/.05), E=sum(1-exp(-(d-ti)/tau)). The product after factoring
the common Omori kernels is a polynomial in A with nonnegative coefficients.
Integrating each term against the Gamma prior produces an exact finite
Gamma posterior mixture and marginal evidence, including the historical
offspring compensator. Use the evidence-adjusted branch weights, not
maximum-likelihood selection.

## Integrated target prediction

For q=1 (M3) and q=q4 (M4), and target [s,e), the probability g(t) that the
cluster of a future immigrant at t produces no marked target event is

    g(t) = w(t) exp(-kappa H(t))
    H(t) = integral_t^e exp(-(u-t)/tau) (1-g(u))/tau du
    J(t) = integral_t^e (1-g(u))/(u+.05) du

where w(t)=1-q in target and 1 before target. The reverse-time ODE has
H(e)=J(e)=0, H'(t)=(H-1+g)/tau, J'(t)=-(1-g)/(t+.05). Integrate
separately over target and gap using DOP853 with fixed relative tolerance
1e-9 and absolute tolerance 1e-11. Future immigrants and descendants in
the unobserved gap are included by this generating function. No gap
observations or post-cutoff reports enter the model. For each Gamma
posterior component with shape a and rate r, the no-hit probability is

    (r/(r+J(d)))^a * exp(-kappa S(d) H(d))

where S(d)=sum exp(-(d-ti)/tau) is the residual of *observed* parents. Average
over the exact Gamma and branch posterior weights. For zero branching
this equals duration-matched V5.29. Mathematical tests compare the posterior
against independent quadrature and the ODE against an independent discrete
Volterra integral; zero-gap M3 has an analytic no-event formula.

Primary candidate is a fixed 50:50 blend of evidence-averaged branch model
and unchanged V5.47. Pure branch mixture, fixed-prior branch, kappa=.25,
kappa=.5, zero branch and unchanged V5.47 are prespecified ablations and
controls. Under any future operational replay the original 30-day decision,
same M3/M4 reporting cells, chronology, 5-minute lead, 28-day maturation,
prior reservations, separate assessment, authentic issue pairs and prior
paired log-score adoption rules stay unchanged. Require d >= 2*30 days.

## Synthetic stress test (no operational baseline or result)

Until a new authenticated disjoint monthly assessment exists, test mechanism
robustness only on independent synthetic histories. No actual USGS products,
catalogs, or evaluation labels are loaded. Each of five fixed DGPs has 1000
independent sequences, seeds SeedSequence([56020261218, scenario_index]).
The simulation has no fit or calibration. A ~ Gamma(shape 2, scale 1.5);
q ~ Beta(2,18) independently; d sampled uniformly from {60,90,180,270}
days, release gap uniformly from {0,.25,2} days, and target always 30 days.
Post-mainshock immigration is an Omori process with c=.05. Generate exact
Poisson immigrants by inverse integrated intensity and all descendants by
Poisson offspring and continuous exponential waiting times; all events
before the target end remain in the DGP and receive independent Bernoulli
marks. In the following fixed order:

1. omori_null: no secondary branching or background.
2. short_hawkes: kappa=.4, exponential mean delay 7 days (intermediate
   branch ratio deliberately not one of the model grid values).
3. dual_hawkes: kappa=.65, mixture of mean delays 1/21 days with weights
   .4/.6, outside the candidate grid/model family.
4. new_background: no branching, constant added immigration rate drawn
   Gamma(shape 1, scale .03/day), activated d-45 days.
5. report_dropout: same generating process as short_hawkes, independently
   omit 50% M3-to-M4 and 10% M4+ historical reports in the first 3 days and
   last 14 days before cutoff; future targets fully reported.

All models receive exactly the same released histories and cutoff. Outcomes
are the maximum class (below M3, M3 only, M4+) observed in [s,e).
Use the same category floor of 1e-6 followed by normalization and separate
binary M3/M4 score floors. Report paired mean log-score differences in
nats (candidate or ablations against unchanged V5.47 and matched V5.29),
Brier differences, active/quiet contributions, M4 event contributions, and
95% paired bootstrap intervals (10000 independent row resamples per
scenario, SeedSequence([529, scenario_index])); also 99.5% intervals
for the ten prespecified primary joint scenario/reference comparisons.
No choosing a favorable scenario after scores. Conservative simulation-only
screen: both branching DGPs' adjusted lower bounds above zero for both
references, no negative joint mean in null/background/dropout DGPs, no
negative M4 binary mean and no negative active joint contribution among
all primary contrasts. A failure is retained without tuning this panel.
Even success would not establish improvement against USGS: simulated
results are mechanism/falsification diagnostics, not an operational score.

Reproduce after protocol commit:

    python -m pytest -q forecast_v560/test_model.py
    python -m forecast_v560.synthetic write
    python -m forecast_v560.synthetic verify

Only aggregate summaries are committed. No raw simulated catalogs or caches.
