# Weekly aftershock forecast study

The [report](../results/oaf/README.md) summarizes the results. The
[protocol](PROTOCOL.md) defines the cohort, score and search. For a quick
arithmetic check from the project root use only the Python standard library.

```sh
python -m oaf.check_scores
```

## Reproduce

The benchmark definitions come from the project's
[research revision](https://github.com/Player-i/earthquake-forecasting/tree/036ca0b552a45c4dedbe0774b14c1ec6b448d29f).
The manifest comes from results/v5.23 there. The selection is the first
eligible issued circular forecast per mainshock with nominal lag 1–7 days.
Of 152 decisions outside the December 2025 embargo, 144 had a nominal
48-hour lag. The development and assessment sets have no mainshock IDs
in common. These archived forecasts had been analyzed in earlier studies.

Use Python 3.13 and the repository requirements. Run the following from a
fresh working copy with the included results. Keep the supplied reference
copy for comparison. To recheck the scores without fitting, skip the
download and model training, then run the last four commands under Scoring.

### Inputs and training

Use [the public archive](https://sciscape.io/p/06f1084f1a744733582e3a63a15947e064177f533a4b86e4f26b2d410d2df3b2)
and the paired release manifest. All source tables are pinned in panel.py.
See the [Stockman workflow](../stockman/README.md) for training prerequisites.
Use only trusted model files you generated locally. The package includes no pickles.

```sh
export QUAKE_WORKDIR="$HOME/quake-work" QUAKE_ROOT="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
D="$QUAKE_WORKDIR/oaf"
mkdir -p "$D"
ID=06f1084f1a744733582e3a63a15947e064177f533a4b86e4f26b2d410d2df3b2
curl -fsSL "https://github.com/azaho/sci-archive1/releases/download/sci-06/$ID.zip" -o "$D/source.zip"
echo "170c92454e69f5cfe0d9707a935bc96386e48e608b9cd77e75567660354c1d16  $D/source.zip" | sha256sum -c -
unzip -n "$D/source.zip" 'files/data/*' -d "$D"
python -m oaf.panel "$D/files/data" --manifest results/oaf/manifest.csv
python -m oaf.earlier "$D/files/data"
# Skip this if trusted local SCEDC refits already exist.
bash stockman/run.sh
python -m oaf.transfer
python -m oaf.transfer --histories 12 --bins 112 --samples 4 --seed 984 --out results/oaf/refined.csv
```

### Scoring

```sh
python -m oaf.score
N=$(python -c 'import json; print(json.load(open("results/oaf/lock.json"))["rounds"])')
python -m oaf.search "$N" --lock
python -m oaf.assess
python -m oaf.effects
python -m oaf.check_scores
python -m pytest -q oaf
```

Replaying search checks the existing development ledger exactly. Different
compilers and tree-fitting libraries can change predictions. Use a separate
working copy without the old rounds.csv to explore numerical differences.
The stored lock hashes code, formula weights, inputs and predictions. It is
a local integrity record. No external timestamping or prospective filing was done.

### Research forecast interface

With the trained checkpoints, use an issue CSV with exactly the columns of
[issues.csv](../results/oaf/issues.csv) except split. Supply optional earlier
observations built with the [same matching rules](earlier.py). Without them
the model falls back to the single-release variant. No verification labels or
USGS forecast probabilities are needed. The output path must be new.

```sh
python -m oaf.forecast issues_without_split.csv new_predictions.csv --earlier earlier.csv --workers 4
```

For a separately identified replay with every original raw product, use the
command below. It rejects missing files and inconsistent clocks, hashes,
counts and geometry. The cache format is one directory per update millisecond
containing forecast.json and forecast_data.json. The decoder was tested on
synthetic records only. Original USGS files were unavailable for this study.

```sh
python -m oaf.transfer --exact-cache "$D/raw" --manifest results/oaf/manifest.csv --out "$D/exact.csv"
```

## Forecast construction

* Use the frozen SCEDC fit through 2013 with M3 history, and separately learned
  M3 and M4 corrections. The fitted M4 fraction is 1,082 / 11,154. Only
  published post-mainshock counts by magnitude bin enter the latent histories.
  The broader catalog can include foreshocks. Its maximum is deliberately
  excluded. The raw cutoff for the M3 and M4 bins is 2.95 and 3.95.
* Sample histories with exchangeable Omori times, Gutenberg–Richter marks
  truncated to each published bin and an isotropic ETAS spatial prior around
  the published centroid. Mainshock location, magnitude and origin are
  observed. For zero M3+ counts there is no aftershock history to impute.
  Global circles have much shorter histories than the training catalog,
  and many coordinates lie outside Southern California.
* Integrate the ETAS rates of previously observed parents within each issued
  circle by radial quadrature in a local plane. The model integrates over the
  full published depth range of −5 to 700 km. Average trained corrections
  over sampled locations at the midpoint of each of 56 weekly bins and six
  gap bins. Use eight latent histories and four locations per bin per history.
  For empty histories use all 32 locations per bin. The time integrals of
  the uncorrected parent rates use the fitted ETAS kernel. Split corrected
  M3 intensity into M3-only and M4+ rates, enforcing nesting.
* Use a Poisson branching recursion to marginalize future descendants,
  including during the gap between catalog cutoff and forecast start.
  Only the first generation receives the learned multiplier. Later generations
  follow ordinary ETAS with central-parent spatial retention and a discrete
  mark law. Do not feed observed events from the forecast week to the model.
  The refined replay changes the seed, uses 12 histories and 112 weekly bins.
* The transfer baseline and all standalone proposals exclude USGS probability
  outputs. V5.29 uses issue counts and an Omori rate with a Gamma prior. V5.47
  needs 14 days of history and falls back to V5.29 for this cohort. V5.30 is
  a separately identified equal blend with USGS. Its score uses the same rows.
