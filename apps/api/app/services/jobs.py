from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from threading import Lock


class RunJobRunner:
    def __init__(self, execute: Callable[[str, str], None], max_workers: int = 2) -> None:
        self.execute = execute
        self.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="image-run")
        self.active: set[str] = set()
        self.lock = Lock()

    def submit(self, run_id: str, api_key: str) -> bool:
        with self.lock:
            if run_id in self.active:
                return False
            self.active.add(run_id)
        try:
            future = self.executor.submit(self.execute, run_id, api_key)
            future.add_done_callback(lambda _: self._release(run_id))
            return True
        except RuntimeError:
            self._release(run_id)
            return False

    def is_active(self, run_id: str) -> bool:
        with self.lock:
            return run_id in self.active

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=False)

    def _release(self, run_id: str) -> None:
        with self.lock:
            self.active.discard(run_id)
