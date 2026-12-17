"""Module-level helpers that spawned child processes can import."""

import time


def sleep_then_return(seconds: float, value: str) -> str:
    time.sleep(seconds)
    return value
