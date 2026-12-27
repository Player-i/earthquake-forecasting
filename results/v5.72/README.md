# V5.72 · Syntax repair works; acquisition remains incomplete

[Protocol lock](https://github.com/Player-i/earthquake-forecasting/commit/dc07529c9b43ddf2abb455889756857cf8ce7f6e) · [Access ledger](access.csv)

The UTC syntax-only repair returned 13 successful requests (10 HTTP
204 empty responses, three parseable HTTP 200 QuakeML responses).
The remaining V5.64 query, us7000thsx, received HTTP 429 Too Many
Requests. As preregistered, do not score or treat this as a negative
observation. No class or skill results are published. The empty
responses do not establish completeness. The V5.64 original ComCat
digest drift remains unresolved. The one new serialization regression
test passed; V5.71 parser and paired-score tests remain unchanged.
Retain all successful response hashes and retry only the transport
failure once after a cooldown, in a separately locked continuation;
never re-fetch or substitute the 13 successful responses to seek
different outcomes. No further syntax changes or sample selection.
