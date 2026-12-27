"""Register the three non-EMSC sites while materializing the shared features."""
from contextlib import contextmanager
from unittest.mock import patch
from pulse import transport
from . import replay
from .data import BOXES,EMSC

@contextmanager
def sites():
    # materialize() expects each network name to have a finite temporary index.
    # frozen.forecast replaces it with the actual site analogs before prediction.
    registry={**transport.NEW,**{n:BOXES[n] for n in BOXES if n not in EMSC}}
    with patch.object(transport,'NEW',registry):
        yield

def run():
    with sites():
        replay.run('transfer')
        replay.replay('transfer')
    replay.outcomes('transfer')
if __name__=='__main__':run()
