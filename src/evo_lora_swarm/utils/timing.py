"""Timing Utilities."""

import time
import functools
from typing import Callable, Any, Dict
from contextlib import contextmanager
import logging

logger = logging.getLogger(__name__)


class Timer:
    """Simple timer for measuring execution time."""

    def __init__(self, name: str = ""):
        self.name = name
        self.start_time = None
        self.elapsed = 0.0

    def __enter__(self):
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self.start_time
        if self.name:
            logger.debug(f"{self.name}: {self.elapsed:.4f}s")

    def reset(self):
        self.elapsed = 0.0
        self.start_time = None


@contextmanager
def timed_block(name: str = ""):
    """Context manager for timing blocks of code."""
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        if name:
            logger.debug(f"{name}: {elapsed:.4f}s")


def profile_function(func: Callable) -> Callable:
    """Decorator to profile function execution time."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.debug(f"{func.__name__}: {elapsed:.4f}s")
        return result
    return wrapper


class PerformanceTracker:
    """Track performance metrics over time."""

    def __init__(self):
        self.metrics: Dict[str, list] = {}

    def record(self, name: str, value: float):
        if name not in self.metrics:
            self.metrics[name] = []
        self.metrics[name].append(value)

    def get_avg(self, name: str) -> float:
        if name not in self.metrics or not self.metrics[name]:
            return 0.0
        return sum(self.metrics[name]) / len(self.metrics[name])

    def get_summary(self) -> Dict[str, float]:
        return {name: self.get_avg(name) for name in self.metrics}

    def clear(self):
        self.metrics = {}
