"""Add timing output to the verified column worker without changing its equations."""
import json
import sys
import time
from pathlib import Path

import casadi as ca

from mea_absorption_column import benchmark_worker, column


def main():
    original_run = column._run_conserved_column_in_process
    original_nlpsol = ca.nlpsol
    checkpoint = {}
    timing = []

    def run(config, state, **kwargs):
        nonlocal checkpoint
        checkpoint = state
        return original_run(config, state, **kwargs)

    def counters():
        return {name: values.copy() for name, values in checkpoint.get("native_calls", {}).items()}

    class TimedSolver:
        def __init__(self, solver):
            self.solver = solver

        def __getattr__(self, name):
            return getattr(self.solver, name)

        def __call__(self, **kwargs):
            before = counters()
            wall, cpu = time.perf_counter(), time.process_time()
            try:
                return self.solver(**kwargs)
            finally:
                timing.append({
                    "wall_s": time.perf_counter() - wall, "cpu_s": time.process_time() - cpu,
                    "native_before": before, "native_after": counters(),
                })

    def nlpsol(name, plugin, expression, options):
        if name != "conservative_column":
            return original_nlpsol(name, plugin, expression, options)
        options = {**options, "ipopt.print_timing_statistics": "yes", "ipopt.print_level": 5}
        return TimedSolver(original_nlpsol(name, plugin, expression, options))

    column._run_conserved_column_in_process = run
    ca.nlpsol = nlpsol
    try:
        return benchmark_worker.main()
    finally:
        print("COLUMN_TIMING_JSON", json.dumps(timing), flush=True)


if __name__ == "__main__":
    sys.exit(main())
