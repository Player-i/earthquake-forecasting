# Peru · IGP

Data © Instituto Geofísico del Perú (IGP). Contains information from the
[Catálogo Sísmico desde 1960](https://www.datosabiertos.gob.pe/dataset/cat%C3%A1logo-s%C3%ADsmico-desde-1960-instituto-geof%C3%ADsico-del-per%C3%BA-igp),
made available under the [Open Data Commons Attribution License](https://opendatacommons.org/licenses/by/1-0/).
The [mirror documentation](https://github.com/vicdocumet04/peru-earthquakes-analysis/blob/b242260e2b043691bb1217e341c2fc8e9f033abf/README.md)
specifies this attribution and license. The government portal was inaccessible
during acquisition. We verified identical CSV bytes in that repository and the
[second mirror](https://github.com/wsaucedov/catalogo-sismico-dashboard/tree/388f723726b4cd26fea3bf70630d2a8eb81e92a1).
These are copies of a single catalog covering 1960 through 2025.

Run `python acquire.py` with pandas 3.0.5 and pyarrow 22.0.0 installed. The script
pins both mirrors by commit, verifies SHA-256, uses the UTC date and zero-padded
UTC clock, and ignores the publication field FECHA_CORTE. It prefixes IGP row
IDs, keeps the original magnitudes, and stores UTC Unix milliseconds,
latitude and longitude in degrees, and depth in km. It filters to latitude
[−16.95, −3], longitude [−85, −68], depth [−5, 700] and magnitude ≥2.95,
then removes exact duplicates on time, location, depth and magnitude.
The output contains 2000–2016 for training and 2017–2025 for evaluation.
The split uses UTC calendar boundaries. The filtered IGP extract has a
454-day gap from late 2023 into 2025, so these years are incomplete.
No evaluation summaries were used to choose these filters.

The training file contains 9,319 events including 1,448 of M≥5. Its minimum
magnitude is 4.0, with just 173 events below 4.5 and 3,056 reported as 4.5.
Reporting varies over time. The CSV gives no event-specific magnitude scale,
detection completeness, or as-issued timestamp. Interpret the target as
escalation **recorded by IGP**. An empty neighborhood can reflect missed
activity, especially at lower magnitudes or near network edges. A geographic
buffer cannot correct changes in detection, catalog revisions, or differences
among magnitude conventions. This source can contain physical earthquakes
also reported in global catalogs.

| File | SHA-256 |
|---|---|
| CSV | `72ce039181bb42ce04f2fd3369c17eeecf7f7fa01f65b8e8c8816be4217c0f86` |
| train.parquet | `3519afe1060a0b4d70326830101301564e184c10492e07d47a7cde2149abbeed` |
| test.parquet | `0b5f7ff2b73410de91b4d709226cd457010de02df81a061808b3d56e4798aaf8` |
