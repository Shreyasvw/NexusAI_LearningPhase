"""Try a query from the terminal:  python search_cli.py "Who was Sergey Roldugin?" -k 5"""
import argparse

from rag_core import Retriever

ap = argparse.ArgumentParser()
ap.add_argument("query")
ap.add_argument("-k", type=int, default=5)
ap.add_argument("--index-dir", default="index")
a = ap.parse_args()

for r in Retriever(a.index_dir).search(a.query, a.k):
    print(f"#{r['rank']}  score={r['score']:.3f}  [{r['chunk_id']}] {r['title']}")
    print(f"     {r['text'][:220].replace(chr(10), ' ')}...\n")
