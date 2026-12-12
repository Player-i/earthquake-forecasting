# Diagnostic addendum

Added after the first SCEDC M3.0 comparison was visible. The scoring protocol and
models above are unchanged. Decompose the learned-model differences by whether a
cell had a strictly earlier report, and separately by time since the previous
regional report (under one minute, one minute to under one hour, at least one hour).
Include every control, even where a group has no test events. Divide contributions
by the **whole task** event count to preserve additivity. These are descriptive,
post hoc checks. They cannot establish a mechanism or justify a new model choice.

After the SCEDC M3.0 and San Jacinto fits, add a negative control on the same
three synthetic SCEDC M3.0 catalogs as V5.1 (seeds 1003, 2003, 3003). Supply
the generating parameters and continuous prior history, then bin query events
and controls identically. Compare every arm to the generating ETAS model.
A systematic advantage in this setting would need investigation. This checks
the correction and control sampling. The common base cell mass cancels and
the simulations do not test the inverse jitter or quadrature code.

Also reverse the half-cell tie convention on San Jacinto, the first completed
task with a positive 180-day interval against geometry and frequent boundary
ties. Hold the bin sizes and past reports fixed. Repeat training, scoring and
integration with ties going toward negative infinity in both coordinates.
This deliberately selected sensitivity check is separate from the seven-task
table. Reversing the tie rule does not cover all possible shifts of the grid.
