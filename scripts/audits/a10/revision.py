"""Continue a live run on frozen decisions, recording both sides of every edit."""

import shutil
import sys
from pathlib import Path

from bookrecon.ir.region_graph import RegionGraph

from ..a92.scan import read, write
from ..a93.region import boxes
from ..a93.render import trial
from ..a93.report import inspect
from .agent import prepare
from .fit import solve


def snapshot(source, root):
    prepare(root, source)
    for i in range(len(read(root / "split.json"))):
        d = root / str(i)
        prior = source / str(i)
        shutil.copyfile(prior / "type-evidence.json", d / "type-evidence.json")
        choice = read(prior / "status.json")["selected"]
        if not choice or not choice.startswith("H") or not choice[1:].isdigit():
            raise ValueError("missing live decision")
        dest = d / "H01"
        shutil.copytree(prior / choice, dest)
        if read(dest / "report.json")["pages"] > 1:
            graph = RegionGraph.model_validate_json((dest / "graph.json").read_text())
            plan, trace = solve(d, graph, boxes(d))
            dest = d / "H02"
            dest.mkdir()
            write(dest / "proposal.json", plan)
            write(dest / "search.json", trace)
            write(dest / "graph.json", graph.model_dump())
            write(dest / "report.json", trial(dest, graph=graph))
            write(dest / "checks.json", inspect(dest))
        write(d / "baseline.json", {"origin": choice, "selected": dest.name})


if __name__ == "__main__":
    snapshot(Path(sys.argv[1]), Path(sys.argv[2]))
