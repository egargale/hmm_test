"""FSHMM default re-anchor sweep — full walk-forward cells only (issue #123).

Ranks candidate defaults by median Δ-Sharpe versus buy-and-hold on the
5-ticker statistical panel, using the same engine window, walk-forward path
and metric definitions as the panel (ADR-0027). Dwell bars and hysteresis are
pinned to the shipped values (0 / 0.0); they are not sweep axes.

Waves:
  refit     -- refit cadence 20/50/100 at the shipped pca/saliency
  pca       -- pca_variance variants at the shipped saliency
  saliency  -- saliency_threshold variants at the shipped pca

Rows append to a CSV keyed by (ticker, pca, saliency, refit) so a run that
hits its wall-time budget can be resumed without repeating cells.

Usage:
  OMP_NUM_THREADS=1 python scripts/fshmm_reanchor_sweep.py --wave refit
  python scripts/fshmm_reanchor_sweep.py --summary
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hmm_futures_analysis.data_processing.csv_auto_detect import load_prices
from hmm_futures_analysis.eval import buy_and_hold_stats
from hmm_futures_analysis.regime.engine_configs import FSHMMConfig
from hmm_futures_analysis.regime.pipeline import run as pipeline_run

ROOT = Path(__file__).resolve().parents[1]
PANEL = ("SPY", "NVDA", "BTC", "KO", "XLE")
DATA = ROOT / "test_data"
OUT = DATA / "eval-results" / "fshmm_reanchor"
CELLS_CSV = OUT / "cells.csv"
MIN_TRAIN = 252
DWELL_BARS = 0
HYSTERESIS_DELTA = 0.0

# Derived, never re-typed: a hardcoded baseline is how the sweep this ADR
# replaces went stale against the config it was supposed to justify.
_SHIPPED = FSHMMConfig()
SHIPPED_PCA = _SHIPPED.pca_variance
SHIPPED_SALIENCY = _SHIPPED.saliency_threshold
SHIPPED_REFIT = _SHIPPED.default_refit_every


def wave_configs(
    wave: str, refit: int, pca: float | None
) -> list[tuple[float | None, float, int]]:
    if wave == "refit":
        return [(SHIPPED_PCA, SHIPPED_SALIENCY, r) for r in (20, 50, 100)]
    if wave == "pca":
        return [(p, SHIPPED_SALIENCY, refit) for p in (None, 0.90, 0.95, 0.99)]
    if wave == "saliency":
        return [(pca, s, refit) for s in (0.3, 0.5, 0.7, 0.9)]
    raise SystemExit(f"unknown wave {wave!r}")


def key(row: dict) -> tuple:
    """Normalise to strings: CSV round-trips ``None`` as "" and numbers as str."""
    pca = row["pca_variance"]
    return (
        row["ticker"],
        "" if pca is None else str(pca),
        str(row["saliency_threshold"]),
        str(row["refit_every"]),
    )


def load_done() -> set:
    if not CELLS_CSV.exists():
        return set()
    with open(CELLS_CSV) as f:
        return {key(r) for r in csv.DictReader(f)}


def append(row: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    new = not CELLS_CSV.exists()
    with open(CELLS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def cell(ticker: str, pca, saliency: float, refit: int) -> dict:
    csv_path = DATA / f"{ticker}.csv"
    prices, ohlcv, _ = load_prices(csv=str(csv_path))
    cfg = FSHMMConfig(
        n_states=3,
        pca_variance=pca,
        saliency_threshold=saliency,
        default_refit_every=refit,
    )
    start = time.monotonic()
    result = pipeline_run(
        prices=prices,
        source=ticker,
        engine_config=cfg,
        min_train=MIN_TRAIN,
        ohlcv=ohlcv,
        dwell_bars=DWELL_BARS,
        hysteresis_delta=HYSTERESIS_DELTA,
        duration_forecast=False,
    )
    wall = time.monotonic() - start
    wf = result.walk_forward
    bh = buy_and_hold_stats(prices.to_numpy(), min_train=MIN_TRAIN)["sharpe"]
    return {
        "ticker": ticker,
        "pca_variance": pca,
        "saliency_threshold": saliency,
        "refit_every": refit,
        "sharpe": round(wf["sharpe"], 6) if wf["sharpe"] is not None else "",
        "bh_sharpe": round(bh, 6),
        "delta_sharpe": round(wf["sharpe"] - bh, 6) if wf["sharpe"] is not None else "",
        "n_trades": wf["n_trades"],
        "max_drawdown": round(wf["max_drawdown"], 6) if wf["max_drawdown"] is not None else "",
        "wall_seconds": round(wall, 2),
    }


def summary() -> None:
    seen: set = set()
    rows = []
    with open(CELLS_CSV) as f:
        for r in csv.DictReader(f):
            if r["delta_sharpe"] == "" or key(r) in seen:
                continue
            seen.add(key(r))
            rows.append(r)
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(
            (r["pca_variance"], r["saliency_threshold"], r["refit_every"]), []
        ).append(r)
    print("| pca | saliency | refit | med Δ-Sharpe | med Sharpe | trades | med cell s | n |")
    print("|---|---|---|---|---|---|---|---|")
    for k in sorted(groups, key=lambda k: -statistics.median(
        float(r["delta_sharpe"]) for r in groups[k]
    )):
        g = groups[k]
        print(
            f"| {k[0]} | {k[1]} | {k[2]} "
            f"| {statistics.median(float(r['delta_sharpe']) for r in g):+.3f} "
            f"| {statistics.median(float(r['sharpe']) for r in g):+.3f} "
            f"| {sum(int(r['n_trades']) for r in g)} "
            f"| {statistics.median(float(r['wall_seconds']) for r in g):.0f} "
            f"| {len(g)} |"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", choices=("refit", "pca", "saliency"))
    ap.add_argument("--refit", type=int, default=SHIPPED_REFIT)
    ap.add_argument("--pca", default="", help="pca_variance for the saliency wave")
    ap.add_argument("--tickers", default=",".join(PANEL))
    ap.add_argument("--budget", type=float, default=7200.0, help="wall-time cap, seconds")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()

    if args.summary:
        summary()
        return

    pca = None if args.pca in ("", "none", "None") else float(args.pca)
    done = load_done()
    start = time.monotonic()
    for ticker in args.tickers.split(","):
        for pca, saliency, refit in wave_configs(args.wave, args.refit, pca):
            if key({"ticker": ticker, "pca_variance": pca,
                    "saliency_threshold": saliency, "refit_every": refit}) in done:
                print(f"skip {ticker} pca={pca} st={saliency} refit={refit}", file=sys.stderr)
                continue
            row = cell(ticker, pca, saliency, refit)
            append(row)
            print(
                f"{ticker} pca={pca} st={saliency} refit={refit} "
                f"sharpe={row['sharpe']} delta={row['delta_sharpe']} "
                f"trades={row['n_trades']} {row['wall_seconds']}s",
                file=sys.stderr,
                flush=True,
            )
            if time.monotonic() - start > args.budget:
                print(f"budget {args.budget}s reached — stopping, rerun to resume",
                      file=sys.stderr)
                return


if __name__ == "__main__":
    main()
