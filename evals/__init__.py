"""Operon's benchmarks and scripted evals."""

import os

# KAN-573: the browser profile is on by default for people, and keeps sign-ins and site storage between runs.
# No eval task may start with what another left. Every eval is run as ``python -m evals.<name>``, so this runs
# first, and the ``operon run`` children inherit it. A server started apart is checked by live_bench.
os.environ["OPERON_BROWSER_PROFILE"] = "off"
