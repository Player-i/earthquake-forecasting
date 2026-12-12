# Step 3 replication on 2005-2009: pre-registration

Written 2026-12-11, after the 2020-2026 test passed and before any model output for 2005-2009 is computed.

## Question

The frozen AI correction (`.cache/aicat/final_model.pkl`, sha256 abcff12de4d0233c...) beat strong ETAS on 2020-2026 by 1.057x per M6+ quake. It was trained on 2010-2019 and selected on 2017-2019, so 2005-2009 is untouched. Does the gain repeat there?

## Rules

- Same model, same alpha (0.75), same 24 features, same 1-degree cells, same zones. Nothing is refitted.
- Weeks: the 261 weeks starting 2004-12-31 through 2009-12-25, on the study's 7-day grid.
- Strong ETAS expected counts: the study's fitted values (2000-2019 fit, so these years are inside its fitting window, as 2010-2019 was), computed on an extended grid starting 1999-12-31 so every feature window is filled.
- The only code change: `aicat/grid.py` `features()` takes the position of the first week in the expected-count grid as a parameter (`e_off`, default unchanged), so it can start before 2010.
- Primary: M6+ quakes, gain per quake over strong ETAS, exp(score / quakes), with a 95% interval from 2,000 block-bootstrap resamples of 13-week blocks (seed 1).
- Success: gain above 1 with the 95% interval above 1.
- Secondary: M5.5+ and M7+; leave-one-zone-out range.
