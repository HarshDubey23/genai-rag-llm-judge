"""python -m rag.cli ingest corpus/        python -m rag.cli query "..." --k 5 --doc-type pdf"""
import argparse
import json
import logging

from dotenv import load_dotenv

load_dotenv()

from rag import core  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
p = argparse.ArgumentParser()
sub = p.add_subparsers(dest="cmd", required=True)
i = sub.add_parser("ingest")
i.add_argument("path")
q = sub.add_parser("query")
q.add_argument("question")
q.add_argument("--k", type=int, default=None)
q.add_argument("--doc-type", choices=["pdf", "html", "md"])
q.add_argument("--source")
a = p.parse_args()
if a.cmd == "ingest":
    print(json.dumps(core.ingest_path(a.path), indent=2))
else:
    print(json.dumps(core.answer(a.question, k=a.k, doc_type=a.doc_type, source=a.source), indent=2, ensure_ascii=False))
