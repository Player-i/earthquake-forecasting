# V5.12 · Locked November extension and historical replay

Retain the [seven-day design](../challenge_issue/PROTOCOL.md) and
[V5.11 contrasts](../forecast_v511/PROTOCOL.md) after the February–October
loss. Freeze before any November weekly scoring. This is a new period for
the weekly test. Overlapping observations have been used in continuous
experiments. Treat it as retrospective and too short to establish a rank.

1. Rebuild the four ETAS bases, the learned model and both pre-2026 feedback
   histories from the pinned inputs. Replay all 38 original issues with the
   original assessment ordinals. Compare every weekly field against the
   original ledger, requiring matching dates, counts and control sizes,
   and numerical agreement within 1e-7 absolute plus 1e-8 relative.
   Stop and document discrepancies before interpreting the extension.
2. Use all five November 2026 Sundays 00:00 UTC in [nov.csv](nov.csv).
   Each history uses the latest preceding SCEDC 2026 catalog commit
   within 36 hours, with no substitution. Each target is the next seven
   days including the issue instant and excluding the next Sunday.
   End at December 6 00:00 UTC. Use the same December 12 reference
   only for labels and the preceding-week revision audit. The final
   week has only six days of revision time. Reject ID overlap.
3. Keep M≥3.0 after the original magnitude rounding, the same Southern
   California rectangle and clipped 0.001° cells, and time-varying rates
   frozen to each snapshot. No new parents within the week. Only 30-day
   blocks closed by snapshot time update counts. Retain prior 200,
   clipping, the two calibration seed sequences and independent regional
   assessment, 128 controls per expected event with ordinals 38–42
   (seeds 931038–931042). Preserve quiet weeks and integrated exposure.
4. Compare V5.10 to 0.95 on the identical learned intensity as primary,
   then unscaled and the best single ETAS entry among the same eight.
   Repeat with the second stream. Report exp(total paired nats / reports),
   paired assessment error, deletion of each issue and the exact paired
   week bootstrap (all 5^5 ordered samples, reselect the fixed ETAS
   competitor in each). Exclude and count samples with no reports from
   per-report ratios only. Use the V5.11 survival criterion descriptively.
   Give all eight individual ETAS comparisons and a secondary pooled
   43-week V5.11 analysis resampling ten issue months. Keep the new period
   separate for the decision. No tuning or prospective claims.
