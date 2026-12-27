"""
A Prosimos engine's own log as tests read it during the run.
"""


class EngineLog:
    """The header and rows a Prosimos engine keeps of its own log: the rows of a step are there once the step is over,
    as they reach the engine's final report."""

    def __init__(self, engine):
        self._kept = engine._log

    @property
    def header(self):
        return self._kept.columns

    @property
    def rows(self):
        return self._kept.rows
