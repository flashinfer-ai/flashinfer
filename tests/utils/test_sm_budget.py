import threading

import pytest

from flashinfer import set_sm_budget, sm_budget
from flashinfer.utils import get_sm_budget, sm_budget_cache_key


@pytest.fixture(autouse=True)
def _clear_default_budget():
    set_sm_budget(None)
    yield
    set_sm_budget(None)


def _in_thread(fn):
    result = []
    t = threading.Thread(target=lambda: result.append(fn()))
    t.start()
    t.join()
    return result[0]


def test_scoped_budget_nests_and_restores():
    assert get_sm_budget() is None
    with sm_budget(100):
        with sm_budget(120):
            assert get_sm_budget() == 100
        with sm_budget(50):
            assert get_sm_budget() == 50
            assert sm_budget_cache_key() == (("num_sms", 50),)
        assert get_sm_budget() == 100
    assert get_sm_budget() is None
    assert sm_budget_cache_key() == ()
    with pytest.raises(ValueError), sm_budget(0):
        pass


def test_scoped_budget_stays_in_its_thread():
    # Two threads in overlapping blocks: each sees only its own budget, and
    # neither leaves a budget behind once both blocks exit.
    entered = threading.Barrier(2)
    seen = {}

    def worker(name, n):
        with sm_budget(n):
            entered.wait()
            seen[name] = get_sm_budget()
            entered.wait()

    threads = [
        threading.Thread(target=worker, args=("a", 100)),
        threading.Thread(target=worker, args=("b", 120)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert seen == {"a": 100, "b": 120}
    assert get_sm_budget() is None
    with sm_budget(100):
        assert _in_thread(get_sm_budget) is None  # new threads do not inherit it


def test_default_budget_reaches_every_thread():
    set_sm_budget(120)
    assert get_sm_budget() == 120
    assert _in_thread(get_sm_budget) == 120
    with sm_budget(100):
        assert get_sm_budget() == 100
    with sm_budget(140):
        assert get_sm_budget() == 120  # the smaller of the two wins
    set_sm_budget(None)
    assert get_sm_budget() is None
    with pytest.raises(ValueError):
        set_sm_budget(0)
