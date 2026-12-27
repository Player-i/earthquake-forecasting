# Compact AutoSTPP on Southern California M3.0

The original V5.10, Deep-STPP and six ETAS scores are known. Freeze these
choices before calculating AutoSTPP assessment scores. Use [EarthquakeNPP's
AutoSTPP source](https://github.com/ss15859/AutoSTPP/tree/25aec04f9f9ce38c852a310970a7181e09701462)
with a CPU implementation of the same separable product kernel. The full
SCEDC configuration uses 10 products on each side with width 128. Based on
training-only batch timings, use the upstream class default of two products
per side with width limited to 32. Retain two tanh hidden layers,
projected nonnegative weights, Adam at 0.004, 0.5 decay every 20 epochs,
batches of 128 and seed 1553. Use the minimum validation loss from 100 epochs.

Use [track B](../forecast_external/PROTOCOL.md) inputs for both training and
assessment, including pre-1985 burn-in, 1985–2004 training, 2005–2013
validation and 2014–19 history. Use the most recent 20 reports and training
normalization. Score clipped 0.001 degree cell mass per day and exact
regional exposure through all 86 consecutive periods. Include the final
quiet time. Compare V5.10 with raw AutoSTPP and with the same causal rate
update from prior completed blocks. Give exp(total log likelihood difference
per report) for 2020–25, January–November 2026, November alone. Keep
the stronger fixed variant within each comparison. Report all results
including losses. This tests a compact version of the published model.
It cannot determine the ranking of a full-size fit or a global ranking.
