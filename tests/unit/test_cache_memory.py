import time

from cppagent.cache.memory import MemoryCache
from cppagent.result import TaskResult


def test_get_set_miss():
    cache = MemoryCache()
    assert cache.get("task:abc", TaskResult) is None
    result = TaskResult(task_id="1", success=True)
    cache.set("task:abc", result)
    assert cache.get("task:abc", TaskResult) == result


def test_ttl_expiry():
    cache = MemoryCache()
    result = TaskResult(task_id="1", success=True)
    cache.set("task:abc", result, ttl=0)
    time.sleep(0.01)
    assert cache.get("task:abc", TaskResult) is None


def test_lru_eviction():
    cache = MemoryCache(max_entries=2)
    for i in range(3):
        cache.set(f"task:{i}", TaskResult(task_id=str(i), success=True))
    # first entry ("task:0") should have been evicted
    assert cache.get("task:0", TaskResult) is None
    assert cache.get("task:1", TaskResult) is not None
    assert cache.get("task:2", TaskResult) is not None
