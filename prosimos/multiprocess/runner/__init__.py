"""
The runner: reads the configuration, starts each organization's setup, runs the orchestrator, joins what the engines
reported at the end, and writes the merged CSV log, the combined OCEL file, and the report. Starting every
organization's setup from this one program is a convenience of the prototype: each organization would set up its
own engines, and the runner would only run the orchestrator and gather the output. Of each organization it holds
only the name and the file, which it hands to the setup, and it gets back only engines. It is the only package that
imports from all the others, and it never imports the organizations' catalogues: it never reads one.
"""
