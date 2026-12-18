"""Run the locked day-56 USGS comparison."""
from forecast_v539.replay import run
from .model import forecast

PIN = "1e1914af872e4a228a885732137de99863d383bd802afb6af05bc7a8c2a3185d"

if __name__=="__main__":
    run(56, 41, PIN, forecast, ("floor", "pulse",))
