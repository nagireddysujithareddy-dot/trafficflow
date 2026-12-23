"""Command line interface.

python main.py all                  run the full pipeline
python main.py simulate --days 90   create simulated data
python main.py import-csv FILE      use real sensor data instead
python main.py train | analyse | charts
python main.py predict --at "2026-03-31 17:00"
"""

import argparse
import sys
from datetime import datetime

import pandas as pd

from trafficflow.charts import save_all
from trafficflow.exceptions import TrafficFlowError
from trafficflow.service import TrafficFlowSystem
from trafficflow.sql_store import QUERIES
from trafficflow.utils import step


def cmd_simulate(system, args):
    with step(f"Simulating {args.days} days of traffic"):
        count = system.simulate(days=args.days, seed=args.seed)
    print(f"   {count} readings stored in SQL; weather and incidents stored in NoSQL")


def cmd_import(system, args):
    print(f"Imported {system.import_csv(args.file)} readings from {args.file}")


def cmd_train(system, args):
    with step("Training and comparing models"):
        run = system.train()
    columns = ["model", "accuracy", "macro_f1", "congestion_recall", "change_accuracy"]
    print(pd.DataFrame(run["test_results"])[columns].round(3).to_string(index=False))
    typed = run["manual_model_result"]
    print(f"Typed-input model: accuracy {typed['accuracy']:.3f}, macro F1 {typed['macro_f1']:.3f}")
    print(f"Selected on validation data: {run['best_model']}")


def cmd_predict(system, args):
    print(system.predict_next_hour(args.at).to_string(index=False))
    alerts = system.sql.alerts()
    print("\nAlerts:" if len(alerts) else "\nNo congestion alerts.")
    if len(alerts):
        print(alerts.to_string(index=False))


def cmd_analyse(system, args):
    for name in QUERIES:
        print(f"\n[SQL] {name}\n{system.sql.analyse(name).to_string(index=False)}")
    print("\n[NoSQL] Incidents by type:", system.documents.count_by("incidents", "type"))
    query = {"type": "accident", "details.vehicles": {"$gte": 3}}
    print(f"[NoSQL] Accidents with 3+ vehicles: {len(system.documents.find('incidents', query))}")


def cmd_charts(system, args):
    for path in save_all(system):
        print("saved", path)


def cmd_all(system, args):
    args.at = None
    for command in (cmd_simulate, cmd_train, cmd_predict, cmd_analyse, cmd_charts):
        if command is cmd_predict:
            # Demonstrate on the latest evening rush hour, not at midnight.
            args.at = max((t for t in system.forecast_hours()
                           if t.hour == 17 and t.weekday() < 5), default=None)
        command(system, args)


def build_parser():
    parser = argparse.ArgumentParser(description="TrafficFlow congestion prediction")
    commands = parser.add_subparsers(required=True)
    for name, func in (("all", cmd_all), ("simulate", cmd_simulate), ("train", cmd_train),
                       ("predict", cmd_predict), ("analyse", cmd_analyse),
                       ("charts", cmd_charts)):
        sub = commands.add_parser(name)
        sub.set_defaults(func=func)
        if name in ("all", "simulate"):
            sub.add_argument("--days", type=int, default=90)
            sub.add_argument("--seed", type=int, default=42)
        if name == "predict":
            sub.add_argument("--at", type=datetime.fromisoformat, default=None,
                             help="forecast from this hour, e.g. \"2026-03-31 17:00\"")
    sub = commands.add_parser("import-csv")
    sub.add_argument("file")
    sub.set_defaults(func=cmd_import)
    return parser


def main():
    args = build_parser().parse_args()
    try:
        with TrafficFlowSystem() as system:
            args.func(system, args)
    except (TrafficFlowError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
