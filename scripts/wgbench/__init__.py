"""wgbench: score a model of the graphene-water interface against the paper.

    compute_observables.py   trajectories -> observables (one model)
    score_method.py          observables + reference bundle -> scores

The scoring itself is not re-implemented here: it is the repository's own
``benchmark_all_references.py`` (the script that produced the paper's numbers
and the website's data), imported from the repository root.
"""

import importlib
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
DEFAULT_BUNDLE = os.path.join(REPO_ROOT, "scripts", "reference_data",
                              "reference_observables.npz")


def benchmark():
    """The repository's benchmark_all_references module."""
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    return importlib.import_module("benchmark_all_references")
