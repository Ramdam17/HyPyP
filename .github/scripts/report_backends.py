"""Report which HyPyP compute backends a CI job could use and really tested.

The availability flags come from ``hypyp.sync.base``, which probes every
backend once, when the module is imported. Availability alone does not prove
that a backend was exercised, so when a pytest log is given (pytest run with
``-rs``) the script also counts, for each backend, the tests skipped with that
backend's skip reason. A backend counts as tested when it is available and no
test was skipped for it.

The report is printed and, on GitHub Actions, appended to the job summary.
The script never fails a job on what it finds: the guard that fails a job when
an expected backend was skipped is a separate step.

Usage
-----
    python .github/scripts/report_backends.py               # availability
    python .github/scripts/report_backends.py pytest.log    # and skip counts
"""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import platform
import re
import sys
from collections import Counter

# Skip reasons written by the test suite for each backend (tests/test_sync.py).
SKIP_REASONS = {
    "numba": "Numba not available",
    "torch": "Torch not available",
    "mps": "MPS not available",
    "metal": "Metal not available",
    "cupy": "CuPy not available",
}

# Availability flags of hypyp.sync.base, in the order of the report.
FLAGS = {
    "numba": "NUMBA_AVAILABLE",
    "torch": "TORCH_AVAILABLE",
    "mps": "MPS_AVAILABLE",
    "metal": "METAL_AVAILABLE",
    "cupy": "CUPY_AVAILABLE",
    "torch on CUDA": "CUDA_AVAILABLE",
}

# One line of pytest's short summary with -rs, for example
# "SKIPPED [9] tests/test_sync.py:286: CuPy not available"; the path uses
# backslashes on Windows.
SKIP_LINE = re.compile(r"^SKIPPED \[(\d+)\] [^:]+:\d+: (.*)$")
FINAL_LINE = re.compile(r"^=+ .*(passed|failed|error).* in [\d.]+s.* =+$")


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


def write_report(lines: list[str]) -> None:
    """Print the report and append it to the GitHub job summary if any."""
    report = "\n".join(lines)
    print(report)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(report + "\n")


def main() -> int:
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

    log_path = sys.argv[1] if len(sys.argv) > 1 else None
    skips: Counter = Counter()
    if log_path:
        skips, final = read_skips(log_path)
        lines += [f"pytest: {final}", ""]

    header = "| Backend | Available |"
    rule = "|---|---|"
    if log_path:
        header += " Tests skipped for it | Tested |"
        rule += "---|---|"
    lines += [header, rule]
    for backend, flag in FLAGS.items():
        available = bool(getattr(base, flag, False))
        row = f"| {backend} | {'yes' if available else 'no'} |"
        if log_path:
            reason = SKIP_REASONS.get(backend)
            skipped = skips.get(reason, 0) if reason else 0
            if reason is None:
                tested = "no own skip reason"
            else:
                tested = "yes" if available and skipped == 0 else "no"
            row += f" {skipped if reason else '-'} | {tested} |"
        lines.append(row)

    if log_path:
        others = {
            reason: count
            for reason, count in skips.items()
            if reason not in SKIP_REASONS.values()
        }
        if others:
            lines += ["", "Other skip reasons:", ""]
            lines += [f"- {count} × {reason}" for reason, count in others.items()]

    write_report(lines)
    return 0


if __name__ == "__main__":
    sys.exit(main())
