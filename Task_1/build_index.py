""" python build_index.py                                   
  python build_index.py --chunks chunks1.json --index-dir index_400
"""
import argparse

from rag_core import DEFAULT_MODEL, build_index

ap = argparse.ArgumentParser()
ap.add_argument("--chunks", default="chunks.json")
ap.add_argument("--index-dir", default="index")
ap.add_argument("--model", default=DEFAULT_MODEL)
ap.add_argument("--no-title", action="store_true", help="don't prepend the doc title before embedding")
a = ap.parse_args()

n, dim = build_index(a.chunks, a.index_dir, a.model, with_title=not a.no_title)
print(f"indexed {n} chunks, {dim}-dim vectors -> {a.index_dir}/")
