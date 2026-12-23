"""Decorators, a context manager and logging set-up."""

import functools
import logging
import time
from contextlib import contextmanager

logger = logging.getLogger("trafficflow")


def configure_logging(log_file):
    """Write log records to a file. Calling it twice does not duplicate output."""
    if not logger.handlers:
        handler = logging.FileHandler(log_file, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)


def timed(func):
    """Decorator: log how long a function takes."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            logger.info("%s took %.3fs", func.__qualname__, time.perf_counter() - start)

    return wrapper


def require_trained(method):
    """Decorator: refuse to run a predictor method until fit() has been called."""
    from .exceptions import ModelNotTrainedError

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        if not self.is_trained:
            raise ModelNotTrainedError(self.name)
        return method(self, *args, **kwargs)

    return wrapper


@contextmanager
def step(message):
    """Context manager: announce a pipeline step and report its duration."""
    print(f"-> {message} ...", flush=True)
    start = time.perf_counter()
    yield
    print(f"   done in {time.perf_counter() - start:.1f}s")
