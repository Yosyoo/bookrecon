"""Within-run D ablation. Same live structure, independently screened project fonts."""

import hashlib
import sys
from pathlib import Path

from bookrecon.cli import _load_config
from bookrecon.vlm_client import record_model_calls, verified_vision

from ..a92.scan import read, write
from . import arms, joint, revision


def run(source, library, out, cfg):
    protocol = read(source / "protocol.json")
    manifest = read(library / "manifest.json")
    if {face["file"]: face["sha256"] for face in manifest} != protocol["fonts"]:
        raise ValueError("font scope mismatch")
    for file, digest in protocol["fonts"].items():
        if (
            Path(file).name != file
            or hashlib.sha256((Path("fonts") / file).read_bytes()).hexdigest() != digest
        ):
            raise ValueError("font changed")
    for i, _ in enumerate(read(source / "A/split.json")):
        d = source / "A" / str(i)
        if not read(d / "status.json")["completed"]:
            raise ValueError("missing structure")
        for name in ("scan.png", "ocr.json", "theme.json"):
            if (
                hashlib.sha256((d / name).read_bytes()).hexdigest()
                != protocol["inputs"][str(Path(str(i)) / name)]
            ):
                raise ValueError("source evidence changed")
        if read(library / str(i) / "scope.json") != {
            n: hashlib.sha256((d / n).read_bytes()).hexdigest()
            for n in ("scan.png", "ocr.json", "theme.json")
        }:
            raise ValueError("specimen scope mismatch")
    out.mkdir(parents=True)
    write(
        out / "protocol.json",
        {
            **protocol,
            "study": "project library and blind font starts",
            "arms": ["D"],
            "shared_with": str(source / "A"),
        },
    )
    try:
        with record_model_calls(out / "probe") as calls:
            result = verified_vision(cfg)
        write(out / "probe/ledger.json", calls)
        if not result["vision_verified"] or cfg.model != protocol["model"]:
            raise RuntimeError("matched live vision required")
        revision.snapshot(source / "A", out / "D")
        try:
            joint.run(out / "D", library, ballot_cfg=cfg)
        finally:
            arms.audit(out / "D", cfg, "D")
    finally:
        arms.account(out)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]), cfg=_load_config(Path("configs/vision-probe.yaml")).vlm)
