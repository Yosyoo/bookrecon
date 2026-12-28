"""Find prior book and exemplar exposure without reading text into reconstruction."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from bookrecon.util import file_hash


def audit(books: Path, runs: Path) -> dict:
    if not books.is_dir() or not runs.is_dir():
        raise ValueError("Both the PDF directory and run archive must exist")
    by_hash = defaultdict(list)
    programs = sorted(runs.rglob("book.program.json"))
    for program in programs:
        obj = json.loads(program.read_text(encoding="utf-8"))
        pages = sorted({p["page_number"] for p in obj["content"]["pages"]})
        census = program.parent / "hierarchy_typst" / "whole_book_census.json"
        exemplars = None
        if census.exists():
            exemplars = json.loads(census.read_text(encoding="utf-8")).get("exemplar_pages")
        by_hash[obj["source_sha256"]].append({
            "run": str(program.parent.relative_to(runs)),
            "pages": pages,
            "census_exemplars": exemplars,
            "same_run_overlap": sorted(set(pages).intersection(exemplars)) if exemplars is not None else None,
        })

    results = []
    for path in sorted(books.rglob("*")):
        if not path.is_file() or path.suffix.lower() != ".pdf":
            continue
        digest = file_hash(path)
        matches = by_hash.get(digest, [])
        results.append({
            "source": str(path.relative_to(books)),
            "sha256": digest,
            "history": "processed" if matches else "unknown",
            "target_pages": sorted({n for m in matches for n in m["pages"]}),
            "runs": matches,
        })
    return {
        "programs": len(programs),
        "matched_pdfs": sum(bool(b["runs"]) for b in results),
        "books": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("data/books"))
    parser.add_argument("--runs", type=Path, default=Path("results/runs"))
    args = parser.parse_args()
    print(json.dumps(audit(args.books, args.runs), indent=2, ensure_ascii=False))
