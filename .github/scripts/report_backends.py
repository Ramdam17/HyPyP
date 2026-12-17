"""Report which HyPyP compute backends a CI job could use and really tested.

The availability flags come from ``hypyp.sync.base``, which probes every
backend once, when the module is imported. Availability alone does not prove
that a backend was exercised, so when a pytest log is given (pytest run with
``-rs``) the script also counts, for each backend, the tests skipped with one
of that backend's skip reasons. A backend counts as tested when it is
available and no test was skipped for it.

The report is printed and, on GitHub Actions, appended to the job summary.

With ``--expect``, the script is also the guard of the job: it exits with
status 1 when one of the named backends was not tested, that is when it is
not available or when at least one test was skipped for it. Each job names
the backends its machine is set up to execute, so a backend that silently
stops installing or resolving turns the job red instead of leaving it green
with fewer tests.

Usage
-----
    python .github/scripts/report_backends.py                      # availability
    python .github/scripts/report_backends.py pytest.log           # and skip counts
    python .github/scripts/report_backends.py pytest.log --expect numba,torch
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import os
import platform
import re
import sys
from collections import Counter

# Availability flags of hypyp.sync.base, in the order of the report.
FLAGS = {
    "numba": "NUMBA_AVAILABLE",
    "torch": "TORCH_AVAILABLE",
    "mps": "MPS_AVAILABLE",
    "metal": "METAL_AVAILABLE",
    "cupy": "CUPY_AVAILABLE",
    "torch on CUDA": "CUDA_AVAILABLE",
}

# Skip reasons that mean "this backend was not executed", per backend. The
# first form is written by tests/test_sync.py ("Numba not available"); the
# second by the backend reference tests, which skip a case when the request
# does not resolve to the backend ("torch-cpu is not executed on this
# machine: ..."). A pattern is matched at the start of the reason.
SKIP_PATTERNS = {
    "numba": [r"Numba not available", r"numba is not executed on this machine"],
    "torch": [r"Torch not available", r"torch-cpu is not executed on this machine"],
    "mps": [r"MPS not available", r"torch-mps is not executed on this machine"],
    "metal": [r"Metal not available", r"metal is not executed on this machine"],
    "cupy": [r"CuPy not available", r"cuda_kernel is not executed on this machine"],
    "torch on CUDA": [r"torch-cuda is not executed on this machine"],
}

# Names accepted by --expect, mapped to the rows of the report.
EXPECT_NAMES = {
    "numba": "numba",
    "torch": "torch",
    "mps": "mps",
    "metal": "metal",
    "cupy": "cupy",
    "torch-cuda": "torch on CUDA",
}

# One line of pytest's short summary with -rs, for example
# "SKIPPED [9] tests/test_sync.py:286: CuPy not available"; the path uses
# backslashes on Windows.
SKIP_LINE = re.compile(r"^SKIPPED \[(\d+)\] [^:]+:\d+: (.*)$")
# pytest's final line, framed by "=" signs, or bare when pytest ran with -q.
FINAL_LINE = re.compile(
    r"^(=+ )?\d+ (passed|failed|skipped|xfailed|xpassed|errors?|deselected)\b"
    r".* in [\d.]+s\b.*$"
)


def module_version(name: str, distribution: str | None = None) -> str:
    """Return the version of an importable module, or why it is missing.

    Modules without ``__version__`` (the PyObjC bindings) are looked up by
    their distribution name in the installed metadata.
    """
    try:
        module = importlib.import_module(name)
    except Exception as error:  # report any import failure, not only absence
        return f"not importable ({type(error).__name__})"
    version = getattr(module, "__version__", None)
    if version is None and distribution is not None:
        try:
            version = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            version = None
    return str(version or "unknown version")


def read_skips(log_path: str) -> tuple[Counter, str]:
    """Count skipped tests per reason and return pytest's final line."""
    skips: Counter = Counter()
    final = "no final pytest line found"
    with open(log_path, encoding="utf-8", errors="replace") as log:
        for raw in log:
            line = raw.rstrip("\n")
            match = SKIP_LINE.match(line)
            if match:
                skips[match.group(2).strip()] += int(match.group(1))
            elif FINAL_LINE.match(line):
                final = line.strip("= ")
    return skips, final


def backend_of(reason: str) -> str | None:
    """Return the backend whose skip pattern the reason starts with, if any."""
    for backend, patterns in SKIP_PATTERNS.items():
        if any(re.match(pattern, reason) for pattern in patterns):
            return backend
    return None


def write_report(lines: list[str]) -> None:
    """Print the report and append it to the GitHub job summary if any."""
    report = "\n".join(lines)
    print(report)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(report + "\n")


def parse_expect(value: str) -> list[str]:
    """Turn "numba,torch" into report rows, refusing unknown names."""
    names = [name.strip() for name in value.split(",") if name.strip()]
    unknown = [name for name in names if name not in EXPECT_NAMES]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown backend(s) {unknown}; known: {sorted(EXPECT_NAMES)}"
        )
    return [EXPECT_NAMES[name] for name in names]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("log", nargs="?", help="pytest log written with -rs")
    parser.add_argument(
        "--expect",
        type=parse_expect,
        default=[],
        help="comma-separated backends this job must test: " + ", ".join(EXPECT_NAMES),
    )
    args = parser.parse_args(argv)
    if args.expect and not args.log:
        parser.error("--expect needs the pytest log")

    machine = (
        f"- Machine: {platform.system()} {platform.machine()}, "
        f"Python {platform.python_version()}"
    )
    try:
        import hypyp
        from hypyp.sync import base
    except Exception as error:  # a job whose package does not import
        write_report(
            [
                "## Backends of this job",
                "",
                machine,
                f"- hypyp does not import: {type(error).__name__}: {error}",
                f"- numpy {module_version('numpy')}",
                "",
                "No backend was tested.",
            ]
        )
        if args.expect:
            print(f"::error::hypyp does not import; expected backends {args.expect}")
            return 1
        return 0

    lines = [
        "## Backends of this job",
        "",
        machine,
        f"- hypyp imported from `{os.path.dirname(hypyp.__file__)}`",
        f"- numpy {module_version('numpy')}, scipy {module_version('scipy')}, "
        f"mne {module_version('mne')}",
        f"- numba {module_version('numba')}, torch {module_version('torch')}, "
        f"Metal bindings {module_version('Metal', 'pyobjc-framework-Metal')}",
        "",
    ]

    skips: Counter = Counter()
    per_backend: Counter = Counter()
    if args.log:
        skips, final = read_skips(args.log)
        for reason, count in skips.items():
            backend = backend_of(reason)
            if backend is not None:
                per_backend[backend] += count
        lines += [f"pytest: {final}", ""]

    header = "| Backend | Available |"
    rule = "|---|---|"
    if args.log:
        header += " Tests skipped for it | Tested | Expected |"
        rule += "---|---|---|"
    lines += [header, rule]
    tested: dict[str, bool] = {}
    for backend, flag in FLAGS.items():
        available = bool(getattr(base, flag, False))
        tested[backend] = available and per_backend[backend] == 0
        row = f"| {backend} | {'yes' if available else 'no'} |"
        if args.log:
            expected = "yes" if backend in args.expect else "-"
            row += (
                f" {per_backend[backend]} | {'yes' if tested[backend] else 'no'} |"
                f" {expected} |"
            )
        lines.append(row)

    if args.log:
        others = {
            reason: count
            for reason, count in skips.items()
            if backend_of(reason) is None
        }
        if others:
            lines += ["", "Other skip reasons:", ""]
            lines += [f"- {count} × {reason}" for reason, count in others.items()]

    missing = [backend for backend in args.expect if not tested[backend]]
    if args.expect:
        lines += [""]
        if missing:
            lines += [f"**Guard: expected backends not tested: {', '.join(missing)}.**"]
        else:
            lines += [
                f"Guard: every expected backend was tested ({', '.join(args.expect)})."
            ]

    write_report(lines)
    for backend in missing:
        print(
            f"::error::{backend} was expected in this job but was not tested "
            f"(available: {bool(getattr(base, FLAGS[backend], False))}, "
            f"tests skipped for it: {per_backend[backend]})"
        )
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
