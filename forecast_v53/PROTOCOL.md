# V5.3 waveform injection and recovery

Frozen after a data-availability and template-quality screen, before running
either picker on injections. This is an offline detector study. V5.2 and
the earthquake forecast are unchanged. The question is how often the same
small signal can be recovered against different recorded backgrounds.

## Inputs and split

Use the [fixed panel](inputs.json) of eight Southern California earthquakes,
three distinct CI stations per sequence, 100 Hz HHZ, HHN and HHE in counts.
Use the first four sequences (2013–2018) for calibration only. Test on
Ridgecrest, South El Monte, Lamont and Malibu (2019–2024). No station,
anchor, or template event crosses the split. Selection is purposive.
A screened Ojai sequence lacked three suitable complete recordings and was
replaced by Malibu. Keep all eight selected sequences regardless of results.

At every site use three recordings. The two backgrounds cover the large
earthquake and the same UTC time seven days earlier. The latter is a
comparison window, with no assumption of complete seismic quiet. The probe
is a separate nearby cataloged event, including its measured interstation
P travel times. Templates can come from later dates because these are
controlled inputs to the detector, never available as precursors.
Check the channel IDs, timestamps and decoded sample hashes. No gap filling.

## Fixed experiment

* Draw 16 randomized new origin times in each interval [10,30), [30,60),
  [60,180), [180,600), [600,1200) seconds after the anchor origin. Use
  NumPy PCG64, seed 5301, stratified within each interval. Pair identical
  delays, amplitude factors and window placements between the backgrounds.
* Add one tapered copy per fresh 30.01 s three-component window, with
  the new origin 7–10 seconds from the start. Preserve relative amplitudes
  across stations and channels with one scalar per sequence and strength.
  Use median station P amplitude relative to pre-anchor noise in the
  week-earlier recording. Set the ratios to 0.5, 1, 2, 4, 8 and 16.
  These units are controlled strengths. Scaling preserves the waveform
  shape and cannot establish a magnitude of completeness.
* Score the unchanged window as a sham at every location and delay. Pickers
  receive only the waveform, without injection time, level or station identity.
  Primary detector is PhaseNet (SeisBench INSTANCE v2, provider P threshold,
  2.5 s edge exclusion). Secondary is a causal vertical 2–18 Hz bandpass
  with recursive STA/LTA (0.25 s, 6 s, on 4, off 1.5).
* A station recovers a probe if a P candidate falls within 0.5 seconds
  of the shifted reference arrival and the sham had no matching candidate.
  Require two of three stations. Also retain raw matches and sham counts.
  This is a timing-based recovery criterion with known truth at scoring,
  not a reconstruction of the network's event association pipeline.

## Endpoints

Compare the paired recovery rates at 10–60 s and 600–1200 s, weighting
each strength and sequence equally. Show all five intervals, strength
dependence and results by sequence. Report the range after leaving out
each test sequence. Overlapping windows, repeated templates and amplitude
sweeps are dependent. Treat the four held-out sequences as four cases.

Fit detection probabilities separately per detector on calibration data.
Use ridge logistic regression with strength indicators alone, then add
the post-event delay bin, the log of the pre-injection noise ratio, or
both. Use unit penalty on slopes and no penalty on the intercept.
Use only original samples before the injected origin for the noise feature.
Compare held-out log loss and Brier score for both backgrounds and by event.
The main model comparison is strength plus noise against strength alone.
Report losses even on failure. No V5.2 score multiplier or live deployment
will be inferred from this experiment.
