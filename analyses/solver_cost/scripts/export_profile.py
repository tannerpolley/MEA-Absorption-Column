"""Export the profiled solve's native sample stacks and Python function statistics."""
import argparse
from collections import Counter
from pathlib import Path
import pstats
import re
import subprocess

from benchmark import SCRATCH, write
from summarize import table

SAMPLE = re.compile(r"^\S+\s+\d+/\d+\s+[\d.]+:\s+(\d+)\s*$")
FRAME = re.compile(r"^\s*[0-9a-f]+ (.+) \((.*)\)$")


def native_samples(path):
    command = ["perf", "script", "-i", str(path), "-F", "comm,pid,tid,time,period,ip,sym,dso"]
    stack = None
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as perf:
        for line in perf.stdout:
            if SAMPLE.fullmatch(line.strip()):
                if stack is not None:
                    yield tuple(stack)
                stack = []
            elif frame := FRAME.fullmatch(line.rstrip()):
                symbol, library = frame.groups()
                stack.append((symbol, Path(library).name))
        if stack is not None:
            yield tuple(stack)
        if perf.wait():
            raise RuntimeError("perf could not decode native profile samples")


def classify(stack):
    symbols = tuple(symbol for symbol, _ in stack)
    libraries = {library for _, library in stack}
    if any("mumps" in lib for lib in libraries):
        return "MUMPS"
    if any("HelmholtzModel::pressure_action" in symbol or "HelmholtzModel::directional_actions" in symbol
           for symbol in symbols):
        return "Engine pressure and directional actions"
    if any(lib.startswith("libepcsaft_native") or lib.startswith("_core.cpython-313") for lib in libraries):
        return "Other Engine stacks"
    if any("casadi" in lib for lib in libraries):
        return "CasADi library stacks outside Engine"
    if not stack:
        return "Unresolved"
    return "Other"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--profile-attempt", default="3C-33-1-profile-1")
    args = parser.parse_args()
    scratch = SCRATCH / args.run_dir.name / args.profile_attempt
    target = args.run_dir / "profile"
    target.mkdir(exist_ok=True)
    stacks = Counter(native_samples(scratch / "perf.data"))
    categories = Counter()
    inclusive = Counter()
    for stack, count in stacks.items():
        categories[classify(stack)] += count
        for name, pattern in {
            "CppAD forward_any": "sweep::forward_any",
            "HelmholtzTape implicit_taylor": "HelmholtzTape::implicit_taylor",
            "Pressure state or density calculation": "HelmholtzModel::state_at_pressure",
            "Solved-state action": "equilibrium::solved_state_actions",
            "Reactive equilibrium solve": "equilibrium::solve_equilibrium",
        }.items():
            if any(pattern in symbol for symbol, _ in stack):
                inclusive[name] += count
    count = sum(stacks.values())
    write(target / "native.json", {
        "event": "cpu-clock:u", "nominal_frequency_hz": 49, "samples": count,
        "scope": "profiled column solve, including process startup and output",
        "exclusive_stack_groups": dict(categories.most_common()),
        "inclusive_symbol_counts": dict(inclusive.most_common()),
    })
    table(target / "native_stacks.csv", [
        {"samples": count, "group": classify(stack),
         "frames_leaf_first": "\n".join(f"{symbol} ({library})" for symbol, library in stack)}
        for stack, count in stacks.most_common()
    ])
    stats = pstats.Stats(str(scratch / "python.pstats"))
    table(target / "python.csv", [
        {"file": file, "line": line, "function": function, "primitive_calls": cc, "calls": nc,
         "self_s": tt, "inclusive_s": ct}
        for (file, line, function), (cc, nc, tt, ct, _) in
        sorted(stats.stats.items(), key=lambda entry: entry[1][2], reverse=True)
    ])
    table(target / "python_callers.csv", [
        {"file": file, "line": line, "function": function, "caller_file": caller_file,
         "caller_line": caller_line, "caller": caller, "calls": nc, "primitive_calls": cc,
         "self_s": tt, "inclusive_s": ct}
        for (file, line, function), (_, _, _, _, callers) in stats.stats.items()
        if (file.endswith("/epcsaft/eos.py") and function in ("pressure_actions", "state"))
        or (file.endswith("/casadi_reactive.py") and function == "actions")
        for (caller_file, caller_line, caller), (nc, cc, tt, ct) in callers.items()
    ])


if __name__ == "__main__":
    main()
