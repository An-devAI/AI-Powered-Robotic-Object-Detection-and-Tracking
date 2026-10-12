from concurrent.futures import ThreadPoolExecutor

from robotic_vision.latest import LatestFrameBuffer


def test_only_latest_pending_frame_is_kept():
    buffer = LatestFrameBuffer()
    buffer.put("first")
    buffer.put("second")
    buffer.put("latest")
    assert buffer.get(timeout=0) == "latest"
    assert buffer.get(timeout=0.01) is None
    assert buffer.dropped == 2


def test_close_wakes_waiter_and_rejects_new_frames():
    buffer = LatestFrameBuffer()
    with ThreadPoolExecutor(max_workers=1) as pool:
        waiting = pool.submit(buffer.get)
        buffer.close()
        assert waiting.result(timeout=1) is None
    assert not buffer.put("late")
    assert buffer.closed


def test_close_drains_last_pending_frame():
    buffer = LatestFrameBuffer()
    buffer.put(42)
    buffer.close()
    assert buffer.get() == 42
    assert buffer.get() is None
