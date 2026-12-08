#!/usr/bin/env python3
"""Build scripts/reference_data/reference_observables.npz (maintainers only).

Reads the reduced observables of every level of theory, either from the raw
analysis trees the paper was computed from or from the reduced-data cache that
``benchmark_all_references.py`` leaves behind (``.benchmark_cache.pkl``), and
writes them as the bundle ``score_method.py`` scores against.

    # from the cache of the run that produced the committed CSVs
    python scripts/build_reference_bundle.py --from-cache path/to/.benchmark_cache.pkl

    # or straight from the analysis trees
    python scripts/build_reference_bundle.py \
        --interf-root ../17_FINAL_PROD_out --bulk-root ../12_analyse_final_prods

The experimental VSFG spectra (reference_data/experimental_vsfg_wang2024.csv)
enter the bundle as the four descriptors the scoring reads from them (peak
positions, intensity ratio, width), per interface.

Check the result with ``python scripts/validation/check_bundle.py``, which
re-scores the bundle and compares with benchmark_all_references/*.csv.
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from wgbench import DEFAULT_BUNDLE, benchmark        # noqa: E402
from wgbench.reference import save_bundle            # noqa: E402

# Spectra are only ever read between 2500 and 4100 cm^-1 (sfg_window); the
# margin keeps the stored grid well clear of it.
SFG_TRIM = (2000.0, 4600.0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-cache", metavar="PKL")
    src.add_argument("--interf-root")
    ap.add_argument("--bulk-root")
    ap.add_argument("--sfg-expt-path",
                    help="digitised experimental VSFG csv (default: the path "
                         "benchmark_all_references.py uses)")
    ap.add_argument("-o", "--out", default=DEFAULT_BUNDLE)
    a = ap.parse_args(argv)

    B = benchmark()
    cfg = dict(B.CFG)
    if a.sfg_expt_path:
        cfg["sfg_expt_path"] = a.sfg_expt_path

    if a.from_cache:
        with open(a.from_cache, "rb") as f:
            blob = pickle.load(f)
        if blob["key"]["cfg"].get("system") != cfg["system"]:
            sys.exit("cache was built for another system")
        data, functionals = blob["data"], blob["functionals"]
        source = "reduced-data cache of benchmark_all_references.py"
    else:
        if not a.bulk_root:
            ap.error("--bulk-root is needed with --interf-root")
        functionals = B.discover_functionals(a.interf_root, cfg["system"])
        data = B.load_all(os.path.abspath(a.interf_root),
                          os.path.abspath(a.bulk_root), functionals,
                          list(B.ALL_PROPERTIES), cfg, cache_path=None)
        source = "analysis trees, read by benchmark_all_references.load_all"

    ctx = B.ref_sfg_experimental(cfg)
    if ctx is None:
        print("[warn] experimental VSFG spectra not found; the bundle will "
              "not score against experiment")
    meta = {
        "generated": date.today().isoformat(),
        "source": source,
        "functionals": list(functionals),
        "properties": sorted(data),
        "cfg": {k: (list(v) if isinstance(v, tuple) else v)
                for k, v in cfg.items() if k != "sfg_expt_path"},
        "sfg_trim_cm1": list(SFG_TRIM),
        "sfg_experimental": {
            "reference": ("Wang et al., Angew. Chem. Int. Ed. 63, e202319503 "
                          "(2024), Fig. 1D (digitised HD-VSFG)"),
            "columns": {"mode2": "Air/water", "mode3": "Air/graphene/water"},
            "descriptors": ctx["desc"] if ctx else None,
        },
        "n_runs": {fn: len(data["density"][fn]["runs"])
                   for fn in data.get("density", {})},
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    save_bundle(a.out, data, meta, sfg_trim=SFG_TRIM)
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB, "
          f"{len(functionals)} levels of theory)")


if __name__ == "__main__":
    sys.exit(main())
