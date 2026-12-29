"""Shared test helpers."""

from threading import Event


def start_with_baseline(engine):
    """Start the engine and wait for its first complete check of stable."""
    done = Event()
    complete = engine._complete_monitor

    def record(scores):
        complete(scores)
        done.set()

    engine._complete_monitor = record
    engine.start()
    assert done.wait(5)
