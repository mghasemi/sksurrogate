"""D2 — Head-to-head surrogate comparison (Hilbert vs GP vs RF vs library families).

Fits surrogate *regressors* on the same training samples drawn from the
closed-form synthetic objectives and measures RMSE on a dense test grid.

Two groups are compared:

- the classical three: ``HilbertRegressor(deg=3)`` (the custom Hilbert-space
  method), a stock ``GaussianProcessRegressor`` and a stock
  ``RandomForestRegressor`` (100 trees);
- the selectable families that ship with the search itself, taken straight from
  ``SKSurrogate.build_surrogate`` so the benchmark cannot drift from the library:
  ``gpr``, ``krr``, ``svr``, ``gpr_ard``, ``poly3``, ``bayesridge``.

The regime grid spans objective family x dimension x sample size x noise. For
each cell the mean RMSE over repeated draws is recorded, and the winning
surrogate is flagged — producing the "regime map" (which surrogate wins where).

TPE is not a point-predictor regressor (it is a density-ratio sampler), so it is
not in this regressor table; it enters the study as a search baseline in the
write-up (evals-to-target, cf. the B4 benchmark on real datasets).

Results land in ``benchmarks/results/dtrack/d2/`` (raw JSON per cell + long-format
CSV aggregate). Raw dirs are git-ignored; aggregates are promoted into docs.

Usage::

    python -m benchmarks.dtrack.d2_compare                 # classical three
    python -m benchmarks.dtrack.d2_compare --smoke         # tiny fast subset
    python -m benchmarks.dtrack.d2_compare --families      # + library families
    python -m benchmarks.dtrack.d2_compare --smoke --families
    python -m benchmarks.dtrack.d2_compare --surrogates gpr_ard,poly3
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .objectives import DIMS, FAMILIES, make_objective, sample_domain, test_grid

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_ROOT = REPO_ROOT / "benchmarks" / "results" / "dtrack" / "d2"

#: regime grid
N_SMALL, N_MED, N_LARGE = 20, 100, 500
N_LEVELS = [N_SMALL, N_MED, N_LARGE]
NOISE_LEVELS = [0.0, 0.05]
REPS = 10
TEST_N = 2000

#: Classical comparator set (default, keeps the historic regime map comparable).
SURROGATES = ["hilbert", "gp", "rf"]


def library_families() -> list[str]:
    """Surrogate families the search itself can be configured with."""
    from SKSurrogate import SURROGATE_ESTIMATORS

    return list(SURROGATE_ESTIMATORS)


def available_surrogates() -> list[str]:
    """Every regressor name this benchmark can build."""
    return SURROGATES + library_families()


def _make_regressor(name: str):
    if name == "hilbert":
        from SKSurrogate import HilbertRegressor

        return HilbertRegressor(deg=3)
    if name == "gp":
        from sklearn.gaussian_process import GaussianProcessRegressor

        return GaussianProcessRegressor()
    if name == "rf":
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(n_estimators=100, random_state=0)
    if name in library_families():
        # Reuse the exact estimator the pipeline search consumes (an inner
        # RandomizedSearchCV for the tuned families, the plain estimator
        # otherwise), so a change in the library shows up in this benchmark.
        from SKSurrogate import build_surrogate

        regressor, _itrs, _sampler, _solver = build_surrogate(name)[0]
        return regressor
    raise ValueError(f"unknown surrogate {name!r}; choose from {available_surrogates()}")


def _fit_rmse(reg, X, y, Xtest, ytest):
    try:
        reg.fit(X, y)
        pred = reg.predict(Xtest)
        if not np.all(np.isfinite(pred)):
            return None
        return float(np.sqrt(np.mean((pred - ytest) ** 2)))
    except Exception:
        return None


def run_d2(smoke: bool = False, surrogates: list[str] | None = None) -> list[dict]:
    surrogates = list(surrogates) if surrogates else list(SURROGATES)
    rows: list[dict] = []
    n_levels = N_LEVELS if not smoke else [N_SMALL, N_MED]
    noise_levels = NOISE_LEVELS if not smoke else [0.0, 0.05]
    reps = REPS if not smoke else 2

    for family in FAMILIES:
        for d in DIMS:
            f, _name = make_objective(family, d)
            Xtest = test_grid(TEST_N, d, np.random.default_rng(12345))
            ytest = f(Xtest)
            for n in n_levels:
                for sigma in noise_levels:
                    for rep in range(reps):
                        rng = np.random.default_rng(rep)
                        X = sample_domain(n, d, rng)
                        y = f(X) + (sigma * rng.standard_normal(n) if sigma > 0 else 0.0)
                        for sname in surrogates:
                            reg = _make_regressor(sname)
                            rmse = _fit_rmse(reg, X, y, Xtest, ytest)
                            rows.append({
                                "family": family, "dim": d, "n": n, "sigma": sigma,
                                "rep": rep, "surrogate": sname, "rmse": rmse,
                                "ok": rmse is not None,
                            })
    return rows


def _parse_surrogates(spec: str, include_families: bool) -> list[str]:
    if spec:
        names = [name.strip() for name in spec.split(",") if name.strip()]
        unknown = [name for name in names if name not in available_surrogates()]
        if unknown:
            raise SystemExit(
                f"unknown surrogate(s) {unknown}; choose from {available_surrogates()}"
            )
        return names
    return available_surrogates() if include_families else list(SURROGATES)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="D2 surrogate head-to-head")
    ap.add_argument("--smoke", action="store_true", help="tiny fast subset")
    ap.add_argument(
        "--families",
        action="store_true",
        help="also benchmark the SKSurrogate search families (gpr, krr, svr, gpr_ard, poly3, bayesridge)",
    )
    ap.add_argument(
        "--surrogates",
        default="",
        help="comma-separated explicit list, overrides --families",
    )
    args = ap.parse_args(argv)

    surrogates = _parse_surrogates(args.surrogates, args.families)
    t0 = time.perf_counter()
    rows = run_d2(smoke=args.smoke, surrogates=surrogates)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    import csv

    with open(OUT_ROOT / "d2_aggregate.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (OUT_ROOT / "d2_manifest.json").write_text(
        json.dumps({"smoke": args.smoke, "surrogates": surrogates, "n_cells": len(rows),
                    "elapsed_s": round(time.perf_counter() - t0, 1)}, indent=2),
        encoding="utf-8",
    )

    import pandas as pd

    df = pd.DataFrame(rows)
    ok = df[df["ok"]]
    if not ok.empty:
        # regime map: mean RMSE by (family, dim, n, sigma, surrogate)
        g = ok.groupby(["family", "dim", "n", "sigma", "surrogate"])["rmse"].mean().reset_index()
        # winner per cell
        g["winner"] = g.groupby(["family", "dim", "n", "sigma"])["rmse"].transform("min")
        g["is_winner"] = np.isclose(g["rmse"], g["winner"])
        print("Regime map (mean RMSE; * = winner):")
        for (fam, d, n, sig), sub in g.groupby(["family", "dim", "n", "sigma"]):
            line = f"{fam:8s} d={d} n={n:4d} sig={sig:.2f}: "
            for sname in surrogates:
                row = sub[sub["surrogate"] == sname]
                if row.empty:
                    continue
                v = row["rmse"].iloc[0]
                star = "*" if row["is_winner"].iloc[0] else " "
                line += f"{sname}={v:.4f}{star}  "
            print(line)

        print("\nMean RMSE by surrogate (all cells):")
        stats = ok.groupby("surrogate")["rmse"].agg(["mean", "median", "count"])
        for sname in surrogates:
            if sname not in stats.index:
                print(f"  {sname:12s} no successful fits")
                continue
            row = stats.loc[sname]
            print(f"  {sname:12s} mean={row['mean']:.4f}  "
                  f"median={row['median']:.4f}  cells={int(row['count'])}")

    fail_rate = 1.0 - df["ok"].mean()
    print(f"\nfit-failure rate across all cells: {fail_rate:.3f}")
    print(f"wrote {len(rows)} cells -> {OUT_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
