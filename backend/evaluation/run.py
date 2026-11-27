"""Run: cd backend && python -m evaluation.run"""
from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import (DEFAULT_CATALOG, DEFAULT_EVENTS, DEFAULT_PROFILES, DEFAULT_REPORT,
                       DEFAULT_TEST_END, DEFAULT_TRAIN_END, DEFAULT_VALID_END,
                       build_report, write_report)


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline chronological evaluation (synthetic fixture by default)")
    parser.add_argument("--profiles", type=Path, default=DEFAULT_PROFILES)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--train-end", default=DEFAULT_TRAIN_END)
    parser.add_argument("--valid-end", default=DEFAULT_VALID_END)
    parser.add_argument("--test-end", default=DEFAULT_TEST_END)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    result = build_report(profiles_path=args.profiles, events_path=args.events, catalog_path=args.catalog,
                          train_end=args.train_end, valid_end=args.valid_end, test_end=args.test_end, k=args.k)
    target = write_report(result, args.output)
    print(f"Evaluation written to {target}")
    print(f"Dataset status: {result['status']} (not real platform outcomes)")
    for name, window in result["windows"].items():
        print(f"{name}: {window['evaluated_learners']} evaluable learners")
        for method, metrics in window["methods"].items():
            print(f"  {method:25s} NDCG@{args.k}={metrics['ndcg_at_k']} "+
                  f"Recall@{args.k}={metrics['recall_at_k']} "+
                  f"Coverage={metrics['catalog_coverage']}")


if __name__ == "__main__":
    main()
