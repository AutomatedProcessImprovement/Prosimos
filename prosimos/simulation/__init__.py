"""
The runner: reads the configuration, starts each organization's setup, runs the orchestrator, joins what the engines
reported at the end, and writes the merged CSV log, the combined OCEL file, and the report. Starting every
organization's setup from this one program is a convenience of the prototype: each organization would set up its
own engines, and the runner would only run the orchestrator and gather the output. It is the only package that
imports all the others.
"""
