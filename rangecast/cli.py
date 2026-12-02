from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import calibrate, data, econ, evaluate, experiments, fatigue, features, foundation, horizons, llm, news, predict, report, text, textevaluate
from .textmodel import TextAdjuster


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
    _score(pred, list(args.models), out, feat)


def _score(pred: pd.DataFrame, models: list[str], out: Path, feat: pd.DataFrame | None = None) -> None:
    """Recalibrates the event-aware models, then writes all scores, backtests and figures."""
    base = [m for m in calibrate.CALIBRATED if m in models]
    offsets = []
    for m in base:
        pred, state = calibrate.recalibrate(pred, m)
        offsets.append(state)
        _log(f"recalibrated {m}")
    models = models + [m + calibrate.SUFFIX for m in base]
    if offsets:
        pd.concat(offsets).to_csv(out / "calibration_offsets.csv", index=False)
        tested = ["empirical"] * ("empirical" in models) + [x for m in base for x in (m, m + calibrate.SUFFIX)]
        tests = calibrate.backtests(pred, tested)
        tests.to_csv(out / "calibration_tests.csv", index=False)
        calibrate.rejections(tests).to_csv(out / "calibration_rejections.csv", index=False)
        calibrate.sensitivity(pred, base[0]).to_csv(out / "calibration_sensitivity.csv", index=False)
        report.plot_market_coverage(pred, base[0], out / "coverage_by_market.png")
    if feat is not None:
        best = "ensemble" if "ensemble" in base else base[-1] if base else models[-1]
        traders = [m for m in ("unscaled", "empirical") if m in models] + [m + calibrate.SUFFIX for m in base if m in ("har_quantile", best)]
        risk = [m for m in ("unscaled", "empirical") if m in models] + [x for m in base if m in ("har_quantile", best) for x in (m, m + calibrate.SUFFIX)]
        for name, table in econ.report(pred, feat, traders, risk).items():
            table.to_csv(out / name, index=False)
        _log("wrote the trading and risk-budget tables")
    evaluate.scores(pred, tuple(models)).to_csv(out / "scores.csv", index=False)
    evaluate.scores(pred, tuple(models), include_gaps=True).to_csv(out / "scores_including_gap_days.csv", index=False)
    evaluate.scores(pred, tuple(models), by="market").to_csv(out / "scores_by_market.csv", index=False)
    evaluate.scores(pred, tuple(models), by="event").to_csv(out / "scores_by_event.csv", index=False)
    clean = pred[~pred["roll_or_error"].astype(bool)]
    errors = evaluate.price_errors(clean, tuple(models))
    errors = pd.concat([pd.DataFrame([evaluate.naive_price_errors(clean)]), errors], ignore_index=True)
    errors.to_csv(out / "price_errors.csv", index=False)
    report.plot_calibration(clean, tuple(m for m in models if not m.endswith(calibrate.SUFFIX)), out / "calibration.png")
    report.plot_example(pred, "CL", "har_quantile" if "har_quantile" in models else models[-1], out / "example_cl.png", "2024-01-01", "2024-06-30")
    report.write_summary(out)
    _log(f"wrote {out}")


def cmd_calibrate(args) -> None:
    """Recalibration and scores from the stored walk-forward predictions, without refitting the models."""
    out = Path(args.out)
    pred = pd.read_csv(out / "predictions.csv.gz", parse_dates=["date", "next_date"])
    models = [m for m in evaluate.MODELS if f"{m}:up:0.5" in pred.columns]
    feat, _ = _features(args)
    _score(pred, models, out, feat)


def cmd_experiments(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    feat, _ = _features(args)
    pred, table = experiments.run(feat, args.first_test_year, args.step, log=_log)
    pred.to_csv(out / "experiments_predictions.csv.gz", index=False)
    table.to_csv(out / "experiments.csv", index=False)
    _log(f"wrote {out / 'experiments.csv'}")


def cmd_foundation(args) -> None:
    out = Path(args.out)
    feat, _ = _features(args)
    stored = pd.read_csv(out / "predictions.csv.gz", parse_dates=["date", "next_date"])
    ser = foundation.series(feat)
    rows = foundation.forecast_rows(ser, stored, args.stride)
    for name in args.models:
        if name == "ttm":
            ttm = foundation.ttm_feature(feat, log=_log)
            ttm.to_csv(out / "foundation_ttm_forecast.csv.gz", index=False)
            pred, table = foundation.feature_test(feat, ttm, stored, args.first_test_year, args.step, trees=args.with_trees, log=_log)
            table.to_csv(out / "foundation_ttm_feature.csv", index=False)
            _log(f"wrote {out / 'foundation_ttm_feature.csv'}")
            continue
        if name == "chronos-2-lora":
            res = foundation.chronos_lora(ser, rows, args.context, args.lora_steps, args.lora_lr, log=_log)
        elif name.startswith("chronos"):
            res = foundation.chronos(ser, rows, name, args.context, log=_log)
        else:
            res = foundation.kronos(ser, rows, Path(args.kronos_dir), "Kronos-" + name.split("-")[1], args.samples, log=_log)
        res.to_csv(out / f"foundation_{name}{'' if args.stride == 10 else f'_s{args.stride}'}.csv.gz", index=False)
    # forecasts on every 10th day are scored together; other strides (the covariate ablation) separately
    files = sorted(f for f in out.glob("foundation_*.csv.gz") if "ttm_forecast" not in f.name)
    for stride in sorted({int(f.name.split("_s")[-1].split(".")[0]) if "_s" in f.name.removeprefix("foundation_") else 10 for f in files}):
        group = [f for f in files if (f"_s{stride}." in f.name) or (stride == 10 and "_s" not in f.name.removeprefix("foundation_"))]
        table = foundation.score(stored, [pd.read_csv(f, parse_dates=["date"]) for f in group])
        table.to_csv(out / ("foundation_scores.csv" if stride == 10 else f"foundation_scores_s{stride}.csv"), index=False)
        print(table.round(4).to_string(index=False))


def cmd_horizons(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    feat, _ = _features(args)
    scores, rel = [], []
    for H in args.horizons:
        pred = horizons.walk_forward(feat, H, args.first_test_year, args.step, log=_log)
        scores.append(horizons.scores(pred))
        rel.append(horizons.reliability(pred))
    pd.concat(scores, ignore_index=True).to_csv(out / "horizons_scores.csv", index=False)
    pd.concat(rel, ignore_index=True).to_csv(out / "horizons_reliability.csv", index=False)
    report.write_summary(out)
    _log(f"wrote {out / 'horizons_scores.csv'}")


def cmd_touch(args) -> None:
    feat, _ = _features(args)
    table = horizons.live(feat, args.market, args.levels, tuple(args.horizons))
    wide = table.pivot_table(index="level", columns="sessions", values="p_touch").rename(columns=lambda h: f"within {h}")
    low, high = 1 - horizons.TAUS[-1], 1 - horizons.TAUS[0]
    shown = wide.apply(lambda col: col.map(lambda p: f"<= {low:.2f}" if p <= low + 1e-9 else f">= {high:.2f}" if p >= high - 1e-9 else f"{p:.2f}"))
    close = table["close"].iloc[0]
    print(f"{args.market}: close {close:g} on {table['last_date'].iloc[0]}; probability of trading at each level within N sessions")
    print(shown.to_string())


def cmd_fatigue(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    feat, _ = _features(args)
    medians, slopes = fatigue.sn_summary(fatigue.sn_curve(feat))
    medians.to_csv(out / "fatigue_sn_medians.csv", index=False)
    slopes.to_csv(out / "fatigue_sn_slopes.csv", index=False)
    _log("S-N curve done")
    f = fatigue.failures(feat)
    table = fatigue.hazard_table(f)
    table.to_csv(out / "fatigue_hazard.csv", index=False)
    base_rate = float(f.loc[np.isfinite(f["sessions_since_failure"]) & ~f["roll_or_error"].astype(bool), "failure_next"].mean())
    fatigue.plot_hazard(table, base_rate, out / "fatigue_hazard.png")
    fatigue.hazard_test(f).to_csv(out / "fatigue_hazard_test.csv", index=False)
    _log("hazard done")
    raw, gains = fatigue.level_tests(feat)
    raw.to_csv(out / "fatigue_levels_raw.csv", index=False)
    gains.to_csv(out / "fatigue_levels_test.csv", index=False)
    _log("tested levels done")
    fatigue.damage_in_range_model(feat).to_csv(out / "fatigue_damage.csv", index=False)
    report.write_summary(out)
    _log(f"wrote the fatigue tables to {out}")


def cmd_predict(args) -> None:
    feat, _ = _features(args)
    offsets = None
    if args.calibrated:
        path = Path(args.out) / "calibration_offsets.csv"
        if not path.exists():
            raise SystemExit(f"{path} not found: run `rangecast evaluate` (or `rangecast calibrate`) first")
        offsets = pd.read_csv(path, parse_dates=["last_date"])
    table = predict.forecast(feat, args.model, args.market, offsets)
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(table.T.to_string(header=False))


def _documents(args, feat):
    folder = Path(args.data)
    if args.text == "fomc":
        return text.load_documents(folder), 400
    if args.text == "reuters":
        return news.daily_documents(feat, news.load_reuters(folder), "reuters", args.window), 128
    return news.daily_documents(feat, news.load_marketwatch_gold(folder), "marketwatch", args.window), 64


def _student(args, report: bool = False, before: pd.Timestamp | None = None, size_of: pd.Timestamp | None = None):
    folder = Path(args.data)
    heads = news.load_reuters(folder)
    labeled = llm.labeled_headlines(heads)
    if before is not None:
        labeled = labeled[labeled["time_utc"] < before].reset_index(drop=True)
    if size_of is not None:
        # same number of labels as before `size_of`, drawn from all years: separates the effect of having fewer
        # labels from the effect of labels written about the test years
        n = int((labeled["time_utc"] < size_of).sum())
        labeled = labeled.sample(n, random_state=0).reset_index(drop=True)
    titles = heads["title"].drop_duplicates()
    vocab = set()
    for t in titles:
        vocab.update(text.tokens(t))
    vectors = text.load_glove(folder, vocab)
    if report:
        cv = llm.cross_validate(labeled, vectors, titles)
        cv.to_csv(Path(args.out) / "llm_tagger_cv.csv", index=False)
        _log("\n" + cv.round(3).to_string(index=False))
    _log(f"training the headline tagger on {len(labeled)} teacher labels")
    return llm.Student().fit(labeled["title"], labeled, vectors, titles)


def cmd_llm_train(args) -> None:
    Path(args.out).mkdir(parents=True, exist_ok=True)
    student = _student(args, report=True)
    sample = news.load_reuters(Path(args.data)).sample(20, random_state=1)["title"].tolist()
    probs = student.predict(sample)
    tags = pd.DataFrame({h: [llm.HEADS[h][k] for k in probs[h].argmax(1)] for h in llm.HEADS})
    _log("\n" + pd.concat([pd.Series(sample, name="title").str[:70], tags], axis=1).to_string(index=False))


def cmd_tagger_encoders(args) -> None:
    from . import encoders
    labeled = llm.labeled_headlines(news.load_reuters(Path(args.data)))
    table = encoders.run(labeled, args.encoders, log=_log)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "tagger_encoders_cv.csv", mode="a", header=not (out / "tagger_encoders_cv.csv").exists(), index=False)
    print(table.round(3).to_string(index=False))


def cmd_llm_label(args) -> None:
    heads = news.load_reuters(Path(args.data))
    titles = heads["title"].drop_duplicates().sample(args.n, random_state=args.seed).tolist()
    out = llm.label_with_endpoint(titles, args.url, args.model)
    out.to_csv(args.output, index=False)
    _log(f"wrote {len(out)} labels to {args.output}")


def cmd_news_build(args) -> None:
    _log(f"wrote {news.build_reuters(Path(args.reuters_dir), Path(args.data))}")


def cmd_text_evaluate(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    feat, _ = _features(args)
    docs, max_sentences = _documents(args, feat)
    vocab = set()
    for t in docs["text"]:
        vocab.update(text.tokens(t))
    vectors = text.load_glove(Path(args.data), vocab)
    enc = text.encode(docs, vectors, max_sentences)
    _log(f"{len(docs)} documents, {int(enc.mask.sum())} sentences or headlines")
    if args.text != "fomc":
        student = _student(args)
        enc.llm = llm.doc_features(docs, student)
        if args.tagger_walk_forward or args.tagger_size_control:
            # one tagger per test block, trained only on teacher labels of headlines published before the block,
            # so neither the labels nor the tagger have seen the test years
            enc.llm_blocks = {}
            last = int(docs["release"].dt.year.max())
            for year in range(args.first_test_year, last + 1, args.step):
                start = pd.Timestamp(f"{year}-01-01")
                if args.tagger_walk_forward:
                    _log(f"tagger for {year}-{year + args.step - 1}: teacher labels before {start.date()}")
                    enc.llm_blocks[year] = llm.doc_features(docs, _student(args, before=start))
                else:
                    _log(f"tagger for {year}-{year + args.step - 1}: as many labels as before {start.date()}, from all years")
                    enc.llm_blocks[year] = llm.doc_features(docs, _student(args, size_of=start))
        if args.placebo:
            rng = np.random.default_rng(0)
            for kind in docs["kind"].unique():
                idx = np.flatnonzero(docs["kind"].to_numpy() == kind)
                perm = rng.permutation(idx)
                enc.llm[idx] = enc.llm[perm]
                for block in getattr(enc, "llm_blocks", {}).values():
                    block[idx] = block[perm]
    pred = textevaluate.walk_forward(feat, docs, enc, args.first_test_year, args.step, horizon=args.horizon, control_open=args.control_open, log=_log)
    tag = args.text if args.text == "fomc" else f"{args.text}_{args.window}"
    tag = f"{tag}_h{args.horizon}" + ("_placebo" if args.placebo else "") + ("_open" if args.control_open else "") + ("_wftagger" if args.tagger_walk_forward else "") + ("_sizetagger" if args.tagger_size_control else "")
    pred.to_csv(out / f"text_predictions_{tag}.csv.gz", index=False)
    textevaluate.scores(pred).to_csv(out / f"text_scores_{tag}.csv", index=False)
    textevaluate.scores(pred, by="kind").to_csv(out / f"text_scores_by_kind_{tag}.csv", index=False)
    textevaluate.scores(pred, by="market").to_csv(out / f"text_scores_by_market_{tag}.csv", index=False)
    pd.concat([textevaluate.direction_tests(pred, lags=args.horizon + 1), textevaluate.direction_tests(pred, by="market", lags=args.horizon + 1)]).to_csv(out / f"text_direction_tests_{tag}.csv", index=False)
    if args.horizon == 1 and args.text == "fomc":
        panel = textevaluate.event_panel(feat, docs)
        har = textevaluate.HarQuantile().fit(feat[features.usable(feat)])
        base = har.predict(panel)
        for t in features.TARGETS:
            for k, tau in enumerate(features.TAUS):
                panel[f"base:{t}:{tau}"] = base[t][:, k]
        model = TextAdjuster(text="attention").fit(panel, textevaluate.SIDE, enc=enc)
        ids = docs.index[(docs["kind"] == "statement") & (docs["release"] >= "2020-01-01")].to_numpy()
        textevaluate.top_sentences(model, enc, docs, ids).to_csv(out / "text_attention_sentences.csv", index=False)
    _log(f"wrote {out}")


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
    p = sub.add_parser("news-build")
    p.add_argument("--reuters-dir", required=True)
    p.set_defaults(func=cmd_news_build)
    p = sub.add_parser("llm-train")
    p.set_defaults(func=cmd_llm_train)
    p = sub.add_parser("tagger-encoders", help="cross-validate pretrained Hugging Face encoders as the headline tagger")
    p.add_argument("encoders", nargs="+", help="frozen:<model> or finetune:<model>, e.g. frozen:BAAI/bge-base-en-v1.5")
    p.set_defaults(func=cmd_tagger_encoders)
    p = sub.add_parser("llm-label")
    p.add_argument("--url", default="http://localhost:11434/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--n", type=int, default=1400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default="teacher_labels_local.csv")
    p.set_defaults(func=cmd_llm_label)
    p = sub.add_parser("text-evaluate")
    p.add_argument("--placebo", action="store_true")
    p.add_argument("--text", choices=["fomc", "reuters", "marketwatch"], default="fomc")
    p.add_argument("--window", choices=["close", "preopen"], default="close")
    p.add_argument("--first-test-year", type=int, default=2010)
    p.add_argument("--step", type=int, default=2)
    p.add_argument("--horizon", type=int, default=1)
    p.add_argument("--control-open", action="store_true", help="add the gap to the next open to the price features of every adjuster")
    p.add_argument("--tagger-walk-forward", action="store_true", help="retrain the headline tagger for each test block on earlier teacher labels only")
    p.add_argument("--tagger-size-control", action="store_true", help="as --tagger-walk-forward, but with the same number of labels drawn from all years")
    p.set_defaults(func=cmd_text_evaluate)
    p = sub.add_parser("predict")
    p.add_argument("market", nargs="*")
    p.add_argument("--model", default="har_quantile")
    p.add_argument("--calibrated", action="store_true", help="shift the quantiles by the per-market offsets stored by evaluate")
    p.set_defaults(func=cmd_predict)
    p = sub.add_parser("horizons", help="range of the next 1, 5 and 10 sessions: walk-forward scores and touch reliability")
    p.add_argument("--horizons", type=int, nargs="+", default=list(horizons.HORIZONS))
    p.add_argument("--first-test-year", type=int, default=2010)
    p.add_argument("--step", type=int, default=2)
    p.set_defaults(func=cmd_horizons)
    p = sub.add_parser("touch", help="probability that a market touches price levels within 1, 5 and 10 sessions")
    p.add_argument("market")
    p.add_argument("levels", type=float, nargs="+")
    p.add_argument("--horizons", type=int, nargs="+", default=list(horizons.HORIZONS))
    p.set_defaults(func=cmd_touch)
    p = sub.add_parser("fatigue", help="tests of the materials-fatigue analogy: S-N curve, hazard, Miner damage, tested levels")
    p.set_defaults(func=cmd_fatigue)
    p = sub.add_parser("experiments", help="candidate improvements of the price model in the same walk-forward")
    p.add_argument("--first-test-year", type=int, default=2010)
    p.add_argument("--step", type=int, default=2)
    p.set_defaults(func=cmd_experiments)
    p = sub.add_parser("foundation", help="pretrained time-series networks: as forecasters and the TTM forecast as a feature")
    p.add_argument("--models", nargs="+", default=["ttm", "chronos-bolt-small", "chronos-2"],
                   choices=["ttm", *foundation.CHRONOS, "kronos-small", "kronos-mini"])
    p.add_argument("--stride", type=int, default=10, help="forecast every n-th row of the walk-forward (the networks are slow on a CPU)")
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--samples", type=int, default=20, help="Kronos: sampled candles per forecast")
    p.add_argument("--kronos-dir", default="Kronos", help="clone of github.com/shiyu-coder/Kronos")
    p.add_argument("--with-trees", action="store_true", help="ttm: also refit the boosted trees with and without the TTM column")
    p.add_argument("--lora-steps", type=int, default=300)
    p.add_argument("--lora-lr", type=float, default=1e-4)
    p.add_argument("--first-test-year", type=int, default=2010)
    p.add_argument("--step", type=int, default=2)
    p.set_defaults(func=cmd_foundation)
    p = sub.add_parser("calibrate", help="recalibrate and rescore the stored walk-forward predictions")
    p.set_defaults(func=cmd_calibrate)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
