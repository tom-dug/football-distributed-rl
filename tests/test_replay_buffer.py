import os
import sys
import threading
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from replay_buffer import ThreadSafeReplayBuffer


def make_batch(start_id: int, n: int, state_dim: int = 115):
    ids = np.arange(start_id, start_id + n, dtype=np.float32)
    states = np.broadcast_to(ids[:, None], (n, state_dim)).copy()
    actions = np.arange(start_id, start_id + n, dtype=np.int64) % 19
    rewards = ids.copy()
    next_states = states + 1.0
    dones = np.zeros((n,), dtype=np.float32)
    return states, actions, rewards, next_states, dones


def test_wrap_around_and_total_pushed():
    buf = ThreadSafeReplayBuffer(capacity=50, state_dim=115)

    cursor = 0
    for batch_size in [20, 35, 0, 45, 50]:
        buf.push_batch(*make_batch(cursor, batch_size))
        cursor += batch_size

    assert len(buf) == 50, f"Expected len=50, got {len(buf)}"
    assert buf.get_total_pushed() == 150, f"Expected total_pushed=150, got {buf.get_total_pushed()}"

    expected_rewards = set(range(100, 150))
    actual_rewards = set(int(r) for r in buf.rewards)
    assert actual_rewards == expected_rewards, "Invalid circular buffer contents after wrap-around"


def test_batch_larger_than_capacity():
    buf = ThreadSafeReplayBuffer(capacity=50, state_dim=115)
    buf.push_batch(*make_batch(0, 120))

    assert len(buf) == 50
    assert buf.get_total_pushed() == 120
    assert np.array_equal(buf.rewards, np.arange(70, 120, dtype=np.float32))


def test_concurrent_push_and_sample():
    buf = ThreadSafeReplayBuffer(capacity=50, state_dim=115)
    n_producers = 4
    batches_per_producer = 25
    batch_size = 15
    expected_total = n_producers * batches_per_producer * batch_size

    errors = []
    done_producing = threading.Event()

    def producer(worker_idx: int):
        try:
            for b in range(batches_per_producer):
                buf.push_batch(*make_batch(worker_idx * 10000 + b * batch_size, batch_size))
        except Exception as e:
            errors.append(e)

    def consumer():
        try:
            while not done_producing.is_set():
                if len(buf) >= 16:
                    s, a, r, ns, d = buf.sample(16)
                    assert s.shape == (16, 115)
                    assert a.shape == (16,)
                    assert r.shape == (16,)
                    assert ns.shape == (16, 115)
                    assert d.shape == (16,)
        except Exception as e:
            errors.append(e)

    producers = [threading.Thread(target=producer, args=(i,)) for i in range(n_producers)]
    cons = threading.Thread(target=consumer)

    cons.start()
    for t in producers:
        t.start()
    for t in producers:
        t.join()

    done_producing.set()
    cons.join()

    assert not errors, f"Concurrency errors detected: {errors}"
    assert len(buf) == 50, f"Expected len=50, got {len(buf)}"
    assert buf.get_total_pushed() == expected_total, (
        f"Expected total_pushed={expected_total}, got {buf.get_total_pushed()}"
    )


if __name__ == "__main__":
    test_wrap_around_and_total_pushed()
    test_batch_larger_than_capacity()
    test_concurrent_push_and_sample()
    print("OK - All ThreadSafeReplayBuffer tests passed.")