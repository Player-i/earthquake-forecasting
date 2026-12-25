# V5.37 · Six-hour issue feasibility

No eligible product. No forecasts scored and no parameters selected.
Of 150 nominal six-hour issues attached to the V5.23 non-embargo
sequences, all had an update time after the start of the seven-day
forecast. The smallest delay was 12.221 seconds, even before adding
the indexing delay. An original file would have been unavailable by
the cutoff. Dropping the elapsed part of the week would change the
probabilities being evaluated.

The [screen](../../forecast_v537/cohort.py) requires an original issue
before both horizons, and a day-one window disjoint from previously
scored weeks. The full week would have been exploratory due to overlap.
No eligible release remains even if only the weekly clock is checked.
Revisit only if equivalent pre-start inputs and verifiable issue clocks
become available. No sealed outcomes were used.

With [V5.23 data](../v5.23/README.md#reproduce) run

~~~bash
python -m forecast_v537.cohort "$data" "$(mktemp -d)/six_hours.csv"
OAF_ARCHIVE="$data" python -m pytest -q forecast_v537
~~~
