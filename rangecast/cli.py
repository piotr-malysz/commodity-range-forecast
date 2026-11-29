from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from . import data, evaluate, features, predict, report


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _features(args) -> tuple[pd.DataFrame, pd.DataFrame]:
    extra = [data.read_csv(Path(p), args.csv_market) for p in (args.csv or [])]
    df, quality = data.load(Path(args.data), extra, args.start)
    return features.build(df), quality


def cmd_download(args) -> None:
    for s in data.SOURCES:
        _log(f"{data.download(s, Path(args.data))}")


def cmd_evaluate(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    feat, quality = _features(args)
    quality.to_csv(out / "data_quality.csv", index=False)
    pred = evaluate.walk_forward(feat, args.first_test_year, args.step, tuple(args.models), log=_log)
    pred.to_csv(out / "predictions.csv.gz", index=False)
    evaluate.scores(pred, tuple(args.models)).to_csv(out / "scores.csv", index=False)
    evaluate.scores(pred, tuple(args.models), by="market").to_csv(out / "scores_by_market.csv", index=False)
    evaluate.scores(pred, tuple(args.models), by="event").to_csv(out / "scores_by_event.csv", index=False)
    errors = evaluate.price_errors(pred, tuple(args.models))
    errors = pd.concat([pd.DataFrame([evaluate.naive_price_errors(pred)]), errors], ignore_index=True)
    errors.to_csv(out / "price_errors.csv", index=False)
    report.plot_calibration(pred, tuple(args.models), out / "calibration.png")
    report.plot_example(pred, "CL", "har_quantile" if "har_quantile" in args.models else args.models[-1], out / "example_cl.png", "2024-01-01", "2024-06-30")
    report.write_summary(out)
    _log(f"wrote {out}")


def cmd_predict(args) -> None:
    feat, _ = _features(args)
    table = predict.forecast(feat, args.model, args.market)
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(table.T.to_string(header=False))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="rangecast", description="Quantile forecasts of tomorrow's high and low for commodity futures")
    parser.add_argument("--data", default=str(data.DATA_DIR))
    parser.add_argument("--out", default="results")
    parser.add_argument("--start", default="2000-01-01")
    parser.add_argument("--csv", nargs="+", default=None, help="extra OHLC files with columns date, open, high, low, close and optionally market")
    parser.add_argument("--csv-market", default=None, help="market name for --csv files without a market column")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download").set_defaults(func=cmd_download)
    p = sub.add_parser("evaluate")
    p.add_argument("--first-test-year", type=int, default=2010)
    p.add_argument("--step", type=int, default=2)
    p.add_argument("--models", nargs="+", default=list(evaluate.MODELS))
    p.set_defaults(func=cmd_evaluate)
    p = sub.add_parser("predict")
    p.add_argument("market", nargs="*")
    p.add_argument("--model", default="har_quantile")
    p.set_defaults(func=cmd_predict)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
