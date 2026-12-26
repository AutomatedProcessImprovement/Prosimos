"""
One organization's side of a run: its settings are read from its own file, its setup builds its engines from those
settings, the Prosimos engine adapter runs each of its processes, and its catalogues and picks give their objects. It reaches the orchestrator only
through protocol.py, and sees no other organization's settings.
"""
