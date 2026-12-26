"""
One organization's side of a run: its setup reads its settings from its own file, checks them, and builds its
engines from them, the Prosimos engine adapter runs each of its processes, and its catalogues and picks give their
objects. It reaches the orchestrator only through protocol.py, and sees no other organization's settings.
"""
