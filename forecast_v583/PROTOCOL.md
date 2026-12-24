# V5.83 — Repair external output path only; repeat authenticated CSEP member acquisition

V5.81 curl verified the archive HEAD identity, exact ZIP64 tail hash, and
exact selected local-header hash, but aborted locally before requesting any
compressed member payload because `/workspace/.git` is an ancestor of the
specified output sibling. Preserve that version and its failure unchanged.

This version changes **only** the output path, to the fresh external directory
`/tmp/csep-v583-cache/ETAS_DROneDayMd2.95_1day.hdf5`. Before freeze check
that its resolved path is outside the research checkout, no ancestor has a
`.git`, its output parent exists, output file is absent, and the host has more
free space than the 975,242,565-byte original member. These checks do not
access source forecast rates or outcome catalogs. Do not weaken the safety
path guard. No alternative model, date, source, transport, limits, retry,
selection, forecast or statistical protocol is introduced.

After this protocol is committed, run the unchanged V5.81 precommitted
program with its original V5.79 extractor, unchanged pinned Zenodo object,
exact original named member, metadata hashes, range checks, DEFLATE, raw and
compressed hashes, sizes and CRC, 1 GB transfer budget, max 64 MiB ranges,
360-second hard deadline, and no retries. Reproduce with:

```sh
mkdir -p /tmp/csep-v583-cache
python -m forecast_v581.acquire --output /tmp/csep-v583-cache/ETAS_DROneDayMd2.95_1day.hdf5
```

No HDF5 parsing or rates inspection, data catalog, score, or forecast claims
in this version, including if the transfer succeeds. Record aggregate result
or exact failure (including stage, bytes, and timing), tests, and hashes of
completed member only. Retain a reproducible source checkpoint if blocked;
never commit the HDF5 output, partial files or local caches. The source object
and named archive member do not authenticate the prior dashboard's ETAS_DR
identity or daily-unit transformation. Actual model scoring requires a
separately frozen protocol.
