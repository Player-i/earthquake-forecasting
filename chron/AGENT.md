Read only this instruction file and the agents.txt line corresponding to your
round. No looking at other files, data, earlier proposals, or test outcomes.
Write only the new requested rNN.py file. One def forecast(x) -> numpy 1d
array length len(x), probability of >=1 M4+ earthquake during the coming
7-day forecast. x pandas active rows, every field finite. Available fields

- n3,n4,n5,n6,n7, cumulative M3+, M4+ ... aftershock counts from mainshock
  to issue cutoff, n3>=1. age elapsed days at cutoff. start elapsed days
  since mainshock at forecast start, just after age. mag mainshock magnitude.
- depth mainshock depth km, radius circle km. mcat reporting completeness.
  cat_count total technical catalog, cat_maxmag catalog max, both can
  include foreshocks and smaller earthquakes.
- climbed4, climbed3 original learned ETAS weekly transfer probabilities
  for M4+ and M3+ respectively. etas4, etas3 uncorrected ETAS, v34, v33
  earlier alternative learned transfer, v5294, v5293 count model.

Use simple scientifically motivated, fixed row-local probability with no
other input, no hyperparameter search or per-panel transforms. Protect
against numeric errors. Add a concise one-line docstring to forecast.
No imports beyond numpy and scipy. No tests required. I test and score.
Write once promptly and respond briefly.
