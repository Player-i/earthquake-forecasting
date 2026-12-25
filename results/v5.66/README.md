# V5.66 · Three new mainshocks locked, no score

[Protocol](../../forecast_v566/PROTOCOL.md) · [Screen](screen.csv) · [Issue hashes and prediction commitments](manifest.csv)

The direct USGS search found 25 OAF IDs for October 24 through
December 19, 2026. Nineteen IDs had prior reservations. Of the six
remaining, one failed the release clock, one belongs to the V5.25
start period and one lacked a qualifying 48-hour product at cutoff.
Three fresh sequences passed, with original 30-day starts December
13–15 and public index leads of 1,786.878–2,945.518 seconds. Independent
integration reproduced all three prediction hashes.

The V5.29 declining-rate model is primary. The two references are
original USGS and the V5.63 mixture. No target data were requested.
The 28-day margin is complete February 11, 2027 at 02 UTC. Original
V5.25 reservations remain sealed until May 6 at 00 UTC and require
a separate overlap audit before retrieval. These conditions are
independent of any other research work. No schedule was added.

One interpretation risk carries forward. All 14 V5.63–64 issues had
published Mcat above 3 (ten at 3.5 and four at 4.6). A recorded
quiet month could reflect incomplete small-event reporting. The
prior gains do not establish a reduction in physical earthquake risk
or greater ability to forecast damaging events.

## Reproduce inputs only

Use the [V5.23 archive setup](../v5.23/README.md) and V5.63 dependencies.
Rebuild from the public discovery query and superseded issue products.
A changed catalog identity, discovery inventory, clock, source pair
or prediction fingerprint must stop the replay.

~~~bash
work66=$(mktemp -d)
python -m forecast_v566.checkpoint "$data" "$work66" verify
OAF_ARCHIVE="$data" OAF_DEC_RAW="$work66/raw" python -m pytest -q --import-mode=importlib forecast_v566
~~~
