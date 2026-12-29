"""Draft run control for a standalone mesa_frames.Model: a subset of Mesa 4's names and behaviour, without events."""
import math
import numpy as np


class Model:
    def __init__(self, *, rng=None):
        self.rng = np.random.default_rng(rng)
        self._time = 0.0
        self._next_step = 1.0
        self._stopped = self._running = False
        self._user_step = self.step
        self.step = self._called_step

    time = property(lambda self: self._time)
    stopped = property(lambda self: self._stopped)

    def step(self):
        """Say what happens in one step. Fill in here."""

    def _called_step(self):
        if not self._running:
            raise RuntimeError("Calling model.step() doesn't advance the model. Use model.run_for(1).")
        self._user_step()

    def stop(self):
        self._stopped = True

    def run_for(self, duration):
        self.run_until(self._time + duration)

    def run_until(self, end_time):
        if self._running:
            raise RuntimeError("The model is already running.")
        if self._stopped:
            raise RuntimeError("Cannot run a stopped model; create a new one.")
        if not math.isfinite(end_time) or end_time < self._time:
            raise ValueError(f"end_time must be finite and not before {self._time}, got {end_time}")
        self._running = True
        try:
            while self._next_step <= end_time and not self._stopped:
                self._time = self._next_step
                self._next_step += 1.0
                self._user_step()
            if not self._stopped:
                self._time = float(end_time)
        finally:
            self._running = False
