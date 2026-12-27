"""Check eligibility by UTC date alone. No network, file access or scoring."""
from datetime import datetime, timezone, timedelta

FIRST = datetime(2026, 12, 18, tzinfo=timezone.utc)
END = datetime(2027, 4, 1, tzinfo=timezone.utc)
FINAL = END + timedelta(days=35)


def status(now):
    if now.utcoffset() is None:
        raise ValueError("Aware timestamp required")
    if now < FINAL:
        return f"Sealed until {FINAL.isoformat()}"
    return "Verify prior study boundaries and pin all release and label hashes before scoring."


if __name__ == "__main__":
    print(status(datetime.now(timezone.utc)))
