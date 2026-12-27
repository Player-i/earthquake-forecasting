# Reproduction

The [findings](../results/independent/README.md) separate Alaska, development and the 47 old weekly issues. Run from the archive or repository root. The first command uses only the Python standard library. It checks archived scores and group membership, using the saved Alaska verification result. Full verification of the source catalogs uses the separate commands below.

```sh
python -m independent.audit
export QUAKE_ROOT="$PWD" QUAKE_WORKDIR="$HOME/quake-work"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install -r requirements.txt pyarrow==22.0.0
python -m training_week.study replay
python -m training_week.transfer_check --score c7f351da9231bdc36e3b9fff94f2196cfd0d81e5024116936f1c6e5c30e1b3a2
python -m pytest -q independent chron m4binary m4 oaf stockman results/m4/test_check_autumn.py
sha256sum --quiet -c SHA256SUMS
```

## Rebuild inputs in a separate directory

Use Python 3.13 with the [previous transfer setup](../oaf/README.md). The original V5.23 versions_qc.csv.gz and scored.csv.gz go into DATA. For full model recomputation use trusted, locally generated SCEDC checkpoints as documented there. Manifest and output files are immutable checks of the reference build. Different numeric libraries or fitting platforms can change low-order digits. No live USGS credentials are required.

For the Alaska recount, place the exact [October GeoJSON](https://raw.githubusercontent.com/KarakozN111/Data-Collection-SIS2/04a16ca9d414b4d76262f58008427071f37b069d/data/raw_response.json) in SOURCE/october.json. Save the zipped github-pages artifact 17484407697 from [workflow 50908403592](https://github.com/Astrorafy/seismic-data-pipeline/actions/runs/50908403592) as SOURCE/astro.zip. GitHub artifact links can expire. The script reads only relevant files without extracting the tar. The two files are retained in the workspace under quake-work/independent/source and excluded from the model package. The original Alaska and recovered inactive products are bundled. The file hashes, release metadata and outcome agreement appear in [verification.json](../results/independent/verification.json) and [discovery.json](../results/independent/discovery.json).

```sh
python -m independent.bind "$DATA"
python -m independent.alaska "$SOURCE" "$DATA"
```

For the metadata screen, download the [earlier](https://github.com/tjnewton/llm-aftershock-forecast/blob/fa7388d1d9da2fa06257f6b9c1810a29da1f144e/data/manifest.jsonl) and [updated](https://github.com/tjnewton/llm-aftershock-forecast/blob/8417592480cfe9dcf6aa5100a1ca912175d280f4/data/manifest.jsonl) archive manifests. The updated one appends 14 lines. Save just those lines in additions.jsonl. Use the paths in the updated manifest to obtain the 13 superseded event snapshots in [discovery.json](../results/independent/discovery.json) and the 25 products listed in [discovery.csv](../results/independent/discovery.csv), retaining only their basenames in SOURCE. Copy the bundled 1794339043790.json into SOURCE. These are metadata inputs only.

```sh
python -m independent.discovery "$SOURCE" "$DATA" manifest.jsonl additions.jsonl
```

For separate catalog development, set DEV to the directory of [monthly parquet files](https://github.com/Vaishu2524/quake-pipeline/tree/0c2a46b972c14922c10f7d6cc182331586239e6a/data/events) for 2022-01 through 2024-11. Use the [exact SHA-256 list](../training_week/catalog.sha256). The original trained checkpoints are required for catalog, lock and recount. The source records and model checkpoints stay outside the package. No step reads Alaska or California test files to train the model.

```sh
python -m training_week.catalog "$DEV"
python -m training_week.study lock
python -m training_week.study train "$DEV"
python -m training_week.study validate "$DEV"
python -m training_week.recount "$DEV"
python -m training_week.transfer_check
```

The [candidate function](../training_week/transfer_check.py) takes the [issue fields](../training_week/AGENT.md) as a DataFrame. It verifies the exact proposal weights before generating forecasts. The existing prospective registration command binds a different model. Neither workflow publishes forecasts or schedules collection. The PDF source uses ReportLab 4.4.9 and Liberation fonts.
