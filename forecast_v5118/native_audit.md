# V5.118 audit notes

The official PDL OAF product uses `forecast.json` and `forecast_data.json`, while current API association and version timestamps are not an historical public-release archive. This adapter therefore checks identity, chronology, content hashes and external attestation fields without opening any product. It deliberately rejects extra fields so probabilities, rates and target information cannot enter the metadata gate.

The exact forecast comparison remains blocked until an authorized source steward supplies a complete original-release manifest and prior reservation inventory. No empirical multiplier or operational SOTA claim follows from this code.
