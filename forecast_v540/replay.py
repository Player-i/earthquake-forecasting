"""Run the locked day-42 USGS comparison."""
from forecast_v539.replay import run
from .model import forecast

PIN = "1168a0f2b89a4db152a380c2a5e2d0c6f63eb8df9a88909155abbb4a3617d64d"

if __name__=="__main__":
    run(42, 40, PIN, forecast, ("floor",))
