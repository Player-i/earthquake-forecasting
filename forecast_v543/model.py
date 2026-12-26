"""Shrink V5.41's background contribution toward V5.29 at weak evidence."""
from forecast_v541.model import forecast as ungated, inclusion


def gate(times, d):
    """Positive posterior movement from equal prior odds, scaled to [0,1]."""
    return max(0., 2*inclusion(times, d)-1)


def forecast(times, n4, d, s, mc):
    """Forecast the original week with one weight for M3+ and M4+."""
    arms = ungated(times, n4, d, s, mc)
    base, background = arms["nested"], arms["persistent"]
    # The normalized positive part is a heuristic, not a posterior.
    w = gate(times, d)
    return dict(candidate=(1-w)*base + w*background,
                previous=arms["candidate"], persistent=background, nested=base)
