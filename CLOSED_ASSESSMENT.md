# Closed assessments • replay only

This public branch restores historical evaluation tables at their original paths. Use a dedicated checkout to audit frozen forecasts. Do not train on the outcomes, use them for model selection or merge this branch into development. The underlying releases have different date and region boundaries. Consult each protocol before interpreting a score.

The GeoNet extract includes both training and evaluation periods. Its original digest, upstream source and terms are in [DATA.md](challenge_transfer/DATA.md). See [release notes](RESEARCH.md) for the file inventory, archived code revisions and verification steps.

Use a full clone with Git history, a fresh Python 3.13 environment and GCC. From the root, run the following.

```sh
python -m pip install -r requirements-ci.txt
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/check_release.py --replay
python tools/replay_tests.py
```

The replay script takes a temporary copy of the Git index. It runs the historical GeoNet transfer with V5 dependencies, then restores the two originally pinned files from commit 339a3d6 for the earlier earthquake experiments. It verifies both sets of source hashes without changing the locks. Keep your index clean and use separate external data directories. Ordinary pytest runs omit the explicit archive checks.
