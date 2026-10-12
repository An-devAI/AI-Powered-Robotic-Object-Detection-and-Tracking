import numpy as np
import pytest


@pytest.mark.inference
@pytest.mark.parametrize("tracker_name", ["botsort.yaml", "bytetrack.yaml"])
def test_real_tracker_ids_occlusion_expiration_and_reset(tracker_name):
    pytest.importorskip("ultralytics", reason="Install the inference extra to test real trackers")
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml

    args = IterableSimpleNamespace(**YAML.load(check_yaml(tracker_name)))
    tracker_type = BOTSORT if tracker_name == "botsort.yaml" else BYTETracker
    tracker = tracker_type(args, frame_rate=30)
    image = np.zeros((128, 160, 3), np.uint8)

    def step(x=None):
        values = (
            np.empty((0, 6), np.float32)
            if x is None
            else np.array([[x, 20, x + 30, 80, 0.95, 0]], dtype=np.float32)
        )
        return tracker.update(Boxes(values, image.shape[:2]), image)

    first = step(20)
    original_id = int(first[0, 4])
    assert int(step(22)[0, 4]) == original_id
    assert len(step()) == 0
    assert int(step(25)[0, 4]) == original_id
    for _ in range(args.track_buffer + 2):
        step()
    step(70)  # New tracks after the first frame may require confirmation.
    assert int(step(72)[0, 4]) != original_id
    tracker.reset()
    assert int(step(20)[0, 4]) == original_id
