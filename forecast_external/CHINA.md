# Geographic transfer · fixed before scoring in China

This additional test was chosen once the archived CENC data became
available. It follows the initial 2026 California results. Data availability,
counts, dates, a published ETAS score and pretest parameters were checked.
No V5 or matched regional scores in China have been computed.

Use the [Tian et al. archive](https://doi.org/10.5281/zenodo.16745818)
CSEP collection region M3.0, reading only ID, timestamp, position and
magnitude from the augmented catalog, SHA-256
`d7793df844f54e5bdc3e1ce7453e942b756fc9597e3d2cfb60d7aa31d5f62381`.
Use the original polygon and the archive's 1971–85 history (6,570),
1986–2012 fit (11,094) and 2013–2023 evaluation (5,627). Keep all
distinct IDs, including identical historical observations. Exclude
simultaneous events from each other's features and rate queries.

Transfer the V5.10 recipe. Refit the regional ETAS, adaptive ETAS and
learners locally, holding all California M3.0 feature, blending and
hyperparameter choices fixed. Include the published CENC ETAS parameter
transfer as the third reference. Score all three references both with
and without V5.10's count adjustment. Adapt the observation cells to the
catalog's actual 0.01 degree grid for all models. Integrate spatial rates
over the reported cell, resolving concentrated kernels at repeated sites
and verifying quadrature. Keep the regional expected-count charge. Include
the final partial interval. Retain the standard training, evaluation and
two calibration seeds (103, 104, 5100+i and 6100+i), using at least one
control per calibration block. Start all count adjustments at one.

Report every reference, the best full-window competitor, paired 30- and
180-day block resampling with 2,000 draws and seed 1, and the second
calibration stream. Report failures or numerical uncertainty. Keep this
regional transfer separate from the California results. It tests whether
the recipe travels after local fitting. It does not test direct transfer
of fitted California weights or reproduce the paper's point-density score.
