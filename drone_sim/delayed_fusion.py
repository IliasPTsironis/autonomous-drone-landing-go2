"""Fusing measurements that arrive LATE and possibly OUT OF ORDER (step 7a).

A camera frame captured at t_c reaches the PC at t_c + latency (~0.1-0.2 s over WiFi),
while e.g. the Flow-deck relative velocity arrives almost immediately. Stamping the
camera measurement with its arrival time makes the tracker lag the GO2 by v * latency
(4-8 cm at 0.4 m/s - comparable to the pad margin).

DelayedFusion wraps ANY filter that offers
    f.predict(t)              propagate to absolute time t
    f.update(z, R, kind)      measurement update (kind lets one filter take several sensor types)
and is deep-copyable (the IMM of drone_sim is). It keeps the filter state at a 'base' time
and the measurements of the last `horizon` seconds; a new measurement is inserted at its
capture time and the short history is re-run. Cost: a few dozen small updates per frame.
"""
import bisect
import copy


class DelayedFusion:
    def __init__(self, filt, t0=0.0, horizon=1.0):
        self.base = filt
        self.base.predict(t0)
        self.t_base = t0
        self.horizon = horizon
        self.meas = []                 # sorted list of (t, seq, z, R, kind)
        self._seq = 0
        self.cur = copy.deepcopy(self.base)
        self.t_cur = t0
        self.n_late_dropped = 0

    def add(self, t_cap, z, R, kind="pos", now=None):
        if t_cap < self.t_base:        # older than the history we keep: cannot be fused correctly
            self.n_late_dropped += 1
            return False
        bisect.insort(self.meas, (t_cap, self._seq, z, R, kind))
        self._seq += 1
        self._fold(now if now is not None else t_cap)
        self._replay()
        return True

    def _fold(self, now):
        """Move measurements older than now - horizon permanently into the base filter."""
        while self.meas and self.meas[0][0] < now - self.horizon:
            t, _, z, R, kind = self.meas.pop(0)
            self.base.predict(t)
            self.base.update(z, R, kind)
            self.t_base = t

    def _replay(self):
        f = copy.deepcopy(self.base)
        for t, _, z, R, kind in self.meas:
            f.predict(t)
            f.update(z, R, kind)
        self.cur = f
        self.t_cur = self.meas[-1][0] if self.meas else self.t_base

    def estimate(self, t):
        """Filter state predicted to time t (does not modify the stored history)."""
        f = copy.deepcopy(self.cur)
        f.predict(max(t, self.t_cur))
        return f
