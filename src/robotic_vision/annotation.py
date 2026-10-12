"""Drawing and bounded trajectories, separate from inference and transport."""

from collections import deque

import numpy as np

from robotic_vision.types import FrameResult


class FrameRenderer:
    def __init__(self, trail_length: int = 30):
        self.trail_length = trail_length
        self._history: dict[int, deque] = {}
        self._seen: dict[int, int] = {}

    def reset(self) -> None:
        self._history.clear()
        self._seen.clear()

    def render(self, frame: np.ndarray, result: FrameResult) -> np.ndarray:
        import cv2

        annotated = frame.copy()
        for track_id in list(self._seen):
            if result.frame_index - self._seen[track_id] > self.trail_length:
                self._seen.pop(track_id)
                self._history.pop(track_id)
        for obj in result.objects:
            key = obj.track_id if obj.track_id is not None else obj.class_id
            color = tuple(70 + ((key * factor) % 185) for factor in (37, 67, 97))
            x1, y1, x2, y2 = (int(value) for value in obj.bbox_xyxy)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            track_label = obj.track_id if obj.track_id is not None else "?"
            text = f"{obj.label} {obj.confidence:.2f} id={track_label}"
            cv2.putText(
                annotated,
                text,
                (x1, max(15, y1 - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
            if obj.track_id is not None:
                history = self._history.setdefault(obj.track_id, deque(maxlen=self.trail_length))
                history.append(((x1 + x2) // 2, (y1 + y2) // 2))
                self._seen[obj.track_id] = result.frame_index
                if len(history) > 1:
                    points = np.asarray(history, dtype=np.int32).reshape(-1, 1, 2)
                    cv2.polylines(annotated, [points], False, color, 2)
        cv2.putText(
            annotated,
            f"Objects: {len(result.objects)}  inference: {result.processing_ms:.1f} ms",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        return annotated
