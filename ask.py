"""Ask the Labour Code assistant a question from the terminal.

Usage:
    python ask.py "Kiek dienų kasmetinių atostogų priklauso?"          one question
    python ask.py --mode hybrid "..."                                    other retrieval mode
    python ask.py --show-chunks "..."                                    also print the retrieved excerpts
    python ask.py                                                         interactive (empty line quits)
"""

import argparse
import ast
import json
import re
from pathlib import Path

import dkfunc

HERE = Path(__file__).resolve().parent


def load_config():
    notebook = json.loads((HERE / "project.ipynb").read_text(encoding="utf-8"))
    setup = next(c for c in notebook["cells"] if c.get("id") == "setup_config")
    return ast.literal_eval(re.search(r"(?ms)^CONFIG = (\{.*?^\})", "".join(setup["source"])).group(1))


def show(index, question, mode, show_chunks):
    r = dkfunc.answer(index, question, mode=mode)
    print(f"\n{r['answer']}\n")
    print(f"mode={r['mode']}  citations={r['citations']}  "
          f"unsupported={r['unsupported_citations']}  {r['latency_total_s']} s")
    print("retrieved:", ", ".join(f"#{h['rank']} DK {'/'.join(map(str, h['articles']))} str." for h in r["retrieved"]))
    if show_chunks:
        by_id = {c["chunk_id"]: c for c in index.chunks}
        for h in r["retrieved"]:
            print(f"\n--- #{h['rank']} {h['chunk_id']} ({h['score']:.3f}) ---\n{by_id[h['chunk_id']]['text']}")
    print()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("question", nargs="*")
    p.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default=None)
    p.add_argument("--show-chunks", action="store_true")
    args = p.parse_args()

    config = load_config()
    with open(HERE / "data/processed/chunks.jsonl", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]
    index = dkfunc.build_index(chunks, config, cache_dir=HERE / "data/processed")

    if args.question:
        show(index, " ".join(args.question), args.mode, args.show_chunks)
        return
    print(f"Darbo kodekso asistentas ({args.mode or config['retrieval_mode']}). Tuščia eilutė - pabaiga.")
    while (q := input("Klausimas: ").strip()):
        show(index, q, args.mode, args.show_chunks)


if __name__ == "__main__":
    main()
