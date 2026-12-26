"""
Each engine, pick and catalogue draws from generators of its own, seeded from the seed and its name, so that one
doesn't change the others' draws. Prosimos draws from the global generators, so an engine puts its states there
while it is called (ProsimosEngine). That swapping exists only because the prototype runs every engine in one Python
program (docs/engine-internals.md).
"""
import hashlib
import random

import numpy as np


def engine_random_states(seed, process_name):
    """Initial Python and NumPy generator states for one engine. A stable hash of the seed and the
    process name, not Python's hash(), which differs between runs."""
    if seed is None:
        python_seed, numpy_seed = random.getrandbits(64), random.getrandbits(32)
    else:
        digest = hashlib.sha256(f"{seed}/{process_name}".encode("utf-8")).digest()
        python_seed, numpy_seed = int.from_bytes(digest[:8], "big"), int.from_bytes(digest[8:12], "big")
    return random.Random(python_seed).getstate(), np.random.RandomState(numpy_seed).get_state()


class _GlobalGenerators:
    """Whose states the global Python and NumPy generators hold: the caller's (holder None) or one engine's, whose
    own copy (engine._states) is then out of date. Swapping costs more than many engine calls take, so an engine's
    states stay in the globals after its call and are swapped only when another engine is called; give_back puts the
    caller's back."""

    def __init__(self):
        self.holder, self._callers = None, None

    def take(self, engine):
        if self.holder is engine:
            return
        states = random.getstate(), np.random.get_state()
        if self.holder is None:
            self._callers = states
        else:
            self.holder._states = states
        random.setstate(engine._states[0])
        np.random.set_state(engine._states[1])
        self.holder = engine

    def give_back(self):
        """Puts the caller's states back, keeping the holder's for its next call."""
        if self.holder is None:
            return
        self.holder._states = random.getstate(), np.random.get_state()
        random.setstate(self._callers[0])
        np.random.set_state(self._callers[1])
        self.holder, self._callers = None, None

    def states_of(self, engine):
        """The engine's Python and NumPy states as they are now, wherever they are."""
        return (random.getstate(), np.random.get_state()) if self.holder is engine else engine._states


generators = _GlobalGenerators()
