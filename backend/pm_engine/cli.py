"""Command-line entry point: ``python -m pm_engine.cli {download,validate,train,eda-report}``."""

from __future__ import annotations

import argparse
import json
import sys

from pm_engine.config import SUBSETS, get_settings
from pm_engine.logging_config import configure_logging, get_logger

log = get_logger("pm_engine.cli")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pm_engine")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("download", "validate", "train", "eda-report"):
        p = sub.add_parser(name)
        p.add_argument("--subsets", nargs="+", default=["FD001"], choices=list(SUBSETS) + ["all"])
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level)
    settings.paths.ensure()
    subsets = tuple(SUBSETS) if "all" in args.subsets else tuple(args.subsets)

    if args.cmd == "download":
        from pm_engine.data.download import download_cmapss

        result = download_cmapss(settings.paths.raw_dir, subsets)
        print(json.dumps({k: v for k, v in result.items() if k != "source"}, indent=2))
        return 1 if result["failed"] else 0

    if args.cmd == "validate":
        from pm_engine.data.loader import load_subset

        ok = True
        for s in subsets:
            data = load_subset(settings.paths.raw_dir, s, strict=False)
            for kind, r in data.reports.items():
                d = r.to_dict()
                ok &= d["is_valid"]
                print(f"{s} {kind}: valid={d['is_valid']} rows={d['n_rows']} units={d['n_units']} "
                      f"errors={d['n_errors']} warnings={d['n_warnings']}")
                for issue in d["issues"]:
                    print(f"   [{issue['severity']}] {issue['check']}: {issue['message']}")
        return 0 if ok else 1

    if args.cmd == "train":
        from pm_engine.pipeline.train import run_training

        for s in subsets:
            meta = run_training(s, settings)
            m = meta["metrics"]
            print(f"\n=== {s} (champion: {m['champion']}) ===")
            for split in ("validation", "test"):
                for model in ("lightgbm", "lstm"):
                    r = m[split][model]
                    print(f"{split:10s} {model:8s} RMSE={r['rmse']:.2f} MAE={r['mae']:.2f} "
                          f"R2={r['r2']:.3f} NASA={r['nasa_score']:.1f}")
        return 0

    if args.cmd == "eda-report":
        from pm_engine.eda.analysis import export_png_report

        for s in subsets:
            path = settings.paths.subset_artifacts(s) / "eda.json"
            if not path.exists():
                print(f"{s}: train first (eda.json missing)", file=sys.stderr)
                return 1
            files = export_png_report(json.loads(path.read_text()), path.parent / "eda_png")
            print("\n".join(str(f) for f in files))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
