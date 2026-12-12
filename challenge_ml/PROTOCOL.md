# Equal-capacity adaptive control on Southern California M3.0

Replace the regional ETAS underlying V5.10 by the fitted adaptive-background
ETAS in training, calibration and assessment. Retain the six-arm feature
blend, fixed pre-2014 fitting window, same hyperparameters, 0.001° cell
mass, 30-day count updates and all 86 blocks. Refit both variants from
pinned inputs. Use three training draws per expected report (103), two
per closed block for updates (5100+i, secondary 6100+i) and five assessment
controls per expected report (104 separately per era).

Report V5.10 against adaptive plus boosting with and without updating,
for 2020–25 and January–November 2026. For numerical sensitivity average
both forecasts' compensators over eight fresh seeds 8600–8607 at 10
draws per expected report per seed per era. Use paired 180-day groups,
2,000 draws and seed 1 for descriptive intervals on 2020–25 only.
This is a matched in-house ML challenger. Earlier results are known.
