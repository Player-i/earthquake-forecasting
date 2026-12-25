# V5.84 — New Zealand Harte NZ-OEF short-horizon source-access checkpoint (metadata only)

## Purpose and scope

Identify whether genuinely independent, fixed-deadline forecast and outcome artifacts exist for an externally operated ETAS research forecasting stream. No forecasts, probabilities, event lists, realized counts, PDFs, simulation CSV contents, or scores may be acquired in this checkpoint. No candidate fitting/correction or evaluation. The previous GeoNet M4+ local benchmark V5.33 trained 2005–2015 and examined 2016–2025; a pre-2016 vintage would not be a blind temporal holdout even if accessible. The source is independent research forecasting, not an Earth Sciences NZ government operational warning or USGS archive.

Source website https://www.statsresearch.co.nz/dsh/sslib/forecast.php and technical description https://www.statsresearch.co.nz/dsh/sslib/notes1.html#forecasts (method DOI 10.1093/gji/ggz088) state that David Harte's ETAS research forecasts use events available at a forecast cutoff and Monte Carlo simulated counts; M38 corrects CUSP magnitudes relative to SeisComp3. Current rectangle longitude 165.5–180°E, latitude −47.5 to −36°, 28-day forecast every two weeks, nominal UTC cutoff 18:00, online approximately 20:25 UTC. Forecasts overlap; distribution highly contagious, not necessarily Poisson. No historical actual release clock or exact depth threshold is established by these generic statements.

## Fixed metadata source selection

Pre-2019 direct archive named by source: https://sftp.gns.cri.nz/pub/davidh/NZ-OEF/ . Source's post-2019 folder https://drive.google.com/drive/folders/1QhAylXKKCWTHJRo3scfHKVEedIeFkM4C ; M38 subfolder ID 1rHy1vAMc5TeLvu9tU5bPYoFK6u3NGJXi; old M40 1iVKPQkRMp_FvEdMDi2yP43rripxStsql. Public embedded listing https://drive.google.com/embeddedfolderview?id=1rHy1vAMc5TeLvu9tU5bPYoFK6u3NGJXi#list gives dated directory names and folder URLs without file payloads; ordinary listing paginates 50. Issue/assessment data vintages archive https://drive.google.com/drive/folders/16sEVe3E73GjNlr31cwPag5BOhk1RntC- ; old pre-2019 https://sftp.gns.cri.nz/pub/davidh/sslib/r-repo/src/contrib/Archive/ . Never read the data packages in V5.84.

Prospective future assessment eligibility reconnaissance only: UTC January–June 2026, first dated M38 folder with cutoff ≥ Jan 1 and a full 28-day horizon ending before July 1, then greedily first available cutoff at least 28 days from previous selected cutoff. No model search or substitution of a different row after access/provenance failure. Listing-based fixed dates/IDs (pre-protocol source metadata discovery; no file payload accessed):

| Nominal cutoff UTC | Nominal end UTC | Google Drive folder ID |
|---|---|---|
| 2026-01-05 18:00 | 2026-02-02 18:00 | 1hQc7r2SlEVKYr0p7Ux4waMqDnemWVr8r |
| 2026-02-09 18:00 | 2026-03-09 18:00 | 1HEGoBNtYc1kcxsxbXY2CQ2HDtOB-grPh |
| 2026-03-09 18:00 | 2026-04-06 18:00 | 1oaB4cb8c1YZ5Mvd6nFkuOs3R3Q92LeTY |
| 2026-04-06 18:00 | 2026-05-04 18:00 | 1hUGNNhawsD7MQ5MZPil-a_wKSgiMmuKF |
| 2026-05-04 18:00 | 2026-06-01 18:00 | 1vdvC2gH6trVeZD6hHgo9gjYjalmHvXF2 |
| 2026-06-01 18:00 | 2026-06-29 18:00 | 10edxbejvN_M0Ho_QBCAC-RAYFOh1-ZNT |

Metadata inventory may record item names, IDs, displayed dates and rounded sizes, HTTP status, listing-body SHA-256 (dynamic HTML, not immutable historical provenance). Permit only website methods and listing-page GETs. Do not follow item URLs, read item contents or fetch target data. Check previous local geographic/time registry and any global USGS OAF bounds using only exact issuance/geometry metadata. Conservative exclusion: if overlapping time/space cannot be ruled out or disjointness of entire named interval cannot be authenticated, no new assessment authorization. No target outcomes are required to check geometric eligibility.

## Conditions for a later scoring protocol

Required before any evaluation: recover actual, exact historical availability clock and prove the original forecast bytes were issued before the target interval begins, or, if published after nominal model cutoff, reconstruct a shorter common post-release reporting horizon from as-issued simulated event-time catalogs (not simple prorating expected counts/probability distributions). Google Drive modified date without hour or immutable receipt evidence is insufficient; file may have been revised. Authenticate exact magnitude scale/threshold, longitude edges, latitude bounds, depth/event selection, UTC horizons, and corresponding archived assessment catalog version including target completeness. Archive message and data-version metadata, then forecast-only simulation artifacts; freeze scoring protocol before fetching any forecast values or target bytes. Do not infer a Poisson probability law from a Monte Carlo count histogram; compare exact count PMFs or a predeclared common integrated Poisson count quasi-score based on matched expected count, clearly labeled. To score a joint process, require compatible time-space-magnitude rate integrals or a properly defined common catalog likelihood; aggregated marginal spatial and count plots cannot alone establish it.

If an authenticated cohort is available, a later protocol may use pre-2026 development only for calibration (prior-examined V5.33 geography/time explicitly not holdout) and reserve all six eligible 2026 nonoverlapping windows, or split January/March calibration and April/June assessment before any values. Freeze selection, model hyperparameters, history availability, matched input deadlines and baselines/ablations before assessment. Very small window count makes uncertainty descriptive; expanding assessment prospectively would demand a separate authorized future research step, not schedules. V5.84 itself is intentionally an access/metadata checkpoint, never a scoring experiment. No sensitive data or raw catalogs committed.
