"""
The orchestrator: an app of its own that steps private engines on one clock and routes their messages, talking to
each only through protocol.py. It imports nothing else from Prosimos, so it sees no model, catalogue, or setting of
any organization; a Prosimos simulation is one engine among any that implement the protocol.
"""
