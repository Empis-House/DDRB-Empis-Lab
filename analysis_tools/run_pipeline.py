#!/usr/bin/env python
"""CLI:  python run_pipeline.py --db experiments.sqlite3 [--config my.yaml] [--out outputs/run1]"""
import argparse
import logging
from datetime import datetime
from pathlib import Path

from mario_analysis.config import load_config
from mario_analysis.pipeline import run


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", help="path to the SQLite database (overrides config)")
    ap.add_argument("--config", help="YAML file overriding the defaults")
    ap.add_argument("--out", help="output directory (default: outputs/<timestamp>)")
    ap.add_argument("--group-by", choices=["agent_family", "agent_name"], help="what to compare")
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING if a.quiet else logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S")
    over = {k: v for k, v in {"db_path": a.db, "group_col": a.group_by}.items() if v}
    cfg = load_config(a.config, over)
    out = Path(a.out or Path(cfg["output_dir"]) / datetime.now().strftime("%Y%m%d-%H%M%S"))
    R = run(cfg, out)
    f = R["findings"]
    print(f"\nDone -> {out/'report.md'}")
    if len(f):
        print(f["severity"].value_counts().to_string())


if __name__ == "__main__":
    main()
