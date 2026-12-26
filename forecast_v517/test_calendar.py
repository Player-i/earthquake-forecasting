import pytest
from .calendar_lock import DAY, START, FINAL, windows, lock, select


def test_bounds():
    rows = list(windows())
    assert len(rows) == 322 and len(set(r.frozen for r in rows)) == 46
    assert rows[-1].issue + DAY == START.replace(month=12,day=20)
    assert rows[-1].deadline == FINAL
    assert len({s for w in rows for s in (w.seed,w.check_seed)}) == 644
    assert all(0 <= (w.issue-w.frozen).days < 7 for w in rows)


def test_seal_and_strict_cutoff():
    chain = [(FINAL-i*DAY,str(i)) for i in range(355)]
    with pytest.raises(ValueError,match="Incomplete"):
        lock(chain[1:])
    pairs = lock(chain)
    assert pairs[-1][-1] == chain[1]
    assert all(a[0] < w.issue and b[0] < w.frozen and c[0] < w.deadline
               for w,a,b,c in pairs)
    with pytest.raises(ValueError,match="Stale"):
        select([(START-5*DAY,"x")],START,4*DAY)
