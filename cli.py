"""Local reviewer console. Scope is supplied by the trusted local operator."""

import argparse
import json
from pathlib import Path
import sqlite3

from index_store import Encoder, rebuild
from workflow import Assistant, LocalWriter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=Path(".handbook.sqlite"))
    parser.add_argument("--models", type=Path, default=Path(".models"))
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("index")
    ask = actions.add_parser("ask")
    ask.add_argument("scope", choices=["atlas", "birch"])
    ask.add_argument("question")
    review = actions.add_parser("resolve")
    review.add_argument("scope")
    review.add_argument("ticket")
    review.add_argument("source")
    args = parser.parse_args()
    base = Path(__file__).parent
    with sqlite3.connect(args.db) as db:
        if args.action == "index":
            print(
                "Approved current sections indexed:",
                rebuild(db, base / "corpus", Encoder(args.models)),
            )
        elif args.action == "ask":
            state = Assistant(db, Encoder(args.models), LocalWriter(args.models)).ask(
                args.scope, args.question
            )
            print(
                json.dumps(
                    {
                        **state["result"],
                        "tokens": state["usage"],
                        "trace": state["trace"],
                    },
                    indent=2,
                )
            )
        else:
            Assistant(db, None, None).resolve(args.scope, args.ticket, args.source)
            print("Selection recorded. Repeat the original question.")


if __name__ == "__main__":
    main()
