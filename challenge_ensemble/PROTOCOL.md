# Adaptive rivals and hindsight stress tests

The individual block outcomes already exist. These are post hoc diagnostics.
Use all 86 contiguous scored blocks at SCEDC M2.0, M2.5 and M3.0.
Use six ETAS scores, plus a separate M3 eight-way pool adding both
Deep-STPP scores. Start with uniform weights in January 2020. Score the
block log mixture of joint likelihoods, then update by Bayes with a fixed
1/12 share back to uniform after every block. Never reset through 2026.
Also report zero-share Bayes, best fixed expert, optimal constant
block-mixture with a concave tangent upper bound and the hindsight winner
each block. Record counts of wins, ties and losses.

Compare both V5.10 streams by exp(total difference in nats / report count)
in 2020–25, January–November 2026, November 2026 and combined. Preserve
quiet and partial blocks. No tuning or inference of event-mixture or
global superiority. Hindsight quantities are not deployable strategies.
