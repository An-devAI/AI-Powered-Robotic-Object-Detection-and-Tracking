"""Bounded handoff for live streams; pending frames are replaced, never queued."""

from threading import Condition
from time import monotonic
from typing import Generic, TypeVar

T = TypeVar("T")


class LatestFrameBuffer(Generic[T]):
    def __init__(self) -> None:
        self._condition = Condition()
        self._item: T | None = None
        self._closed = False
        self._dropped = 0

    @property
    def dropped(self) -> int:
        with self._condition:
            return self._dropped

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    def put(self, item: T) -> bool:
        with self._condition:
            if self._closed:
                return False
            if self._item is not None:
                self._dropped += 1
            self._item = item
            self._condition.notify()
            return True

    def get(self, timeout: float | None = None) -> T | None:
        deadline = monotonic() + timeout if timeout is not None else None
        with self._condition:
            while self._item is None and not self._closed:
                remaining = deadline - monotonic() if deadline is not None else None
                if remaining is not None and remaining <= 0:
                    return None
                self._condition.wait(remaining)
            item, self._item = self._item, None
            return item

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
