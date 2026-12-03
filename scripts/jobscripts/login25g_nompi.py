#!/usr/bin/env python3
"""Run a Lightning training script on the login node login25-g-1 (via login25g_run.sh) with Lightning's MPI cluster
detection switched off: on the login node mpi4py's MPI_Init aborts (PMI2_Job_GetId), so Trainer(strategy="auto") dies
at start. Single GPU, no cluster environment needed. Usage:
    scripts/jobscripts/login25g_run.sh <gpu> scripts/jobscripts/login25g_nompi.py <script.py> [args...]
"""
import runpy
import sys

from lightning.fabric.plugins.environments import mpi

mpi.MPIEnvironment.detect = staticmethod(lambda: False)
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
