"""A10.6 / A10.7 matched live study: optical structure feedback, multi-paragraph joint inversion,
debiased Pareto visual arbitration, secondary role fitting, and joint formula overhang clearance.
"""

import hashlib
import json
import shutil
from pathlib import Path

from bookrecon.cli import _load_config
from bookrecon.vlm_client import record_model_calls, verified_vision

from ..a92.scan import read, write
from . import (
    agent,
    arms,
    assemble,
    compare,
    joint,
    library,
    paste,
    review,
    revision,
    roles,
    tiles,
    type_evidence,
)


def _clone_selected(src_arm, dst_arm, *, keep_trial="H20"):
    """Clone a completed arm's samples into a fresh ablation directory for downstream secondary-role fitting."""
    dst_arm.mkdir(parents=True)
    split = read(src_arm / "split.json")
    write(dst_arm / "split.json", split)
    for i in range(len(split)):
        s = src_arm / str(i)
        d = dst_arm / str(i)
        d.mkdir()
        for name in (
            "scan.png",
            "ocr.json",
            "assets.json",
            "regions.json",
            "theme.json",
            "note.json",
            "type-evidence.json",
            "baseline.json",
        ):
            if (s / name).is_file():
                shutil.copyfile(s / name, d / name)
        for k in read(d / "assets.json"):
            shutil.copyfile(s / (k + ".png"), d / (k + ".png"))
        shutil.copytree(s / keep_trial, d / keep_trial)


def _audit_role_arm(root, cfg, tag="H25"):
    records = []
    for i, _ in enumerate(read(root / "split.json")):
        d = root / str(i)
        valid = (d / tag / "checks.json").is_file()
        arms.preserve(
            d / "status.json",
            {"completed": valid, "selected": tag if valid else None, "accepted": False},
        )
        report = review.review(d, cfg)
        write(d / "review.json", report)
        if report["selected"] and not (d / "edit.json").exists():
            try:
                edit = arms.inspect_edit(d, d / report["selected"])
            except Exception as exc:  # noqa: BLE001
                edit = {"failure": str(exc)[:300]}
            write(d / "edit.json", edit)
        records.append(report)
    if all(r.get("digest") for r in records):
        assemble.assemble(root)


def _verified_library(lib_dir, protocol, source_arm, sample_count):
    """Verify an existing 43-font specimen library matches current protocol fonts & inputs."""
    manifest = read(lib_dir / "manifest.json")
    if {face["file"]: face["sha256"] for face in manifest} != protocol["fonts"]:
        raise ValueError("library font scope mismatch")
    for i in range(sample_count):
        d = source_arm / str(i)
        expected = {
            n: hashlib.sha256((d / n).read_bytes()).hexdigest()
            for n in ("scan.png", "ocr.json", "theme.json")
        }
        if read(lib_dir / str(i) / "scope.json") != expected:
            raise ValueError(f"library specimen scope mismatch on sample {i}")
    return lib_dir


def run(seed, root, budget=12, *, joint_budget=96, existing_library=None):
    if not 4 <= budget <= 12:
        raise ValueError("expected 4 to 12 live turns")
    root.mkdir(parents=True)
    samples = read(seed / "split.json")
    planned_arms = ["A", "B", "D", "DR", "DB", "DBR"]
    cfg = _load_config(Path("configs/vision-probe.yaml")).vlm
    protocol = {
        "budget": budget,
        "joint_budget": joint_budget,
        "arms": ["A", "B"],
        "planned_arms": planned_arms,
        "study": "a106-a107 optical feedback, debiased pareto arbitration, and role inversion",
        "fonts": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path("fonts").iterdir())
            if p.suffix.lower() in (".otf", ".ttf", ".ttc") and p.is_file()
        },
        "model": cfg.model,
        "sources": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ("scripts/audits/a10", "scripts/audits/a93", "src/bookrecon")
            for p in sorted(Path(folder).rglob("*"))
            if p.suffix in {".py", ".typ"} and p.is_file()
        },
        "inputs": {
            str(p.relative_to(seed)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(seed.rglob("*"))
            if p.is_file()
        },
        "accepted": False,
    }
    write(root / "protocol.json", protocol)
    try:
        with record_model_calls(root / "probe") as calls:
            probe_res = verified_vision(cfg)
        write(root / "probe/ledger.json", calls)
        write(root / "probe/result.json", probe_res)
        if not probe_res["vision_verified"]:
            raise RuntimeError("verified live vision required")

        # 1. Fresh live Arm A and Arm B in rotated order.
        for arm in ("A", "B"):
            agent.prepare(root / arm, seed)
        for i in range(len(samples)):
            for j in range(2):
                arm = ("A", "B")[(i + j) % 2]
                d = root / arm / str(i)
                agent.run(d, cfg, budget, arm)
                write(d / "type-evidence.json", type_evidence.observe(d))
        for arm in ("A", "B"):
            arms.audit(root / arm, cfg, arm)

        # 2. Reuse verified 43-font project specimen library if provided, else measure fresh.
        if existing_library is not None:
            lib_dir = _verified_library(existing_library, protocol, root / "A", len(samples))
        else:
            lib_dir = root / "library"
            library.run(root / "A", lib_dir)

        # 3. Run A10.6 + A10.7 joint body inversion + blind Pareto arbitration on A -> D and B -> DB.
        active_arms = ["A", "B"]
        for src_arm, dst_arm, role_arm in (("A", "D", "DR"), ("B", "DB", "DBR")):
            if not all(
                read(root / src_arm / str(i) / "status.json")["completed"]
                for i in range(len(samples))
            ):
                print(f"Skipping {dst_arm}/{role_arm}: {src_arm} incomplete", flush=True)
                continue
            active_arms.append(dst_arm)
            revision.snapshot(root / src_arm, root / dst_arm)
            try:
                joint.run(root / dst_arm, lib_dir, ballot_cfg=cfg, budget=joint_budget)
            finally:
                arms.audit(root / dst_arm, cfg, "D")

            # 4. Run secondary role fitting (running, heading, caption, aside, accent) -> H25.
            if all(
                (root / dst_arm / str(i) / "H20/checks.json").is_file()
                for i in range(len(samples))
            ):
                active_arms.append(role_arm)
                _clone_selected(root / dst_arm, root / role_arm, keep_trial="H20")
                roles.run(root / role_arm, lib_dir, parent="H20", tag="H25")
                _audit_role_arm(root / role_arm, cfg, tag="H25")

        # Update protocol arms list to actual executed arms (preserving planned_arms & failures).
        protocol["arms"] = active_arms
        (root / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

        # 5. Counterfactual paste, cross-arm comparison, and high-res tile verification on positives.
        completed_arms = [root / a for a in active_arms if (root / a / "split.json").is_file()]
        for folder in completed_arms:
            paste.run(folder)
        report = compare.compare([root])
        write(root / "comparison.json", report)
        for tag, item in report["arms"].items():
            print(tag, dict(item["total"]), item["usage"]["calls"], item["usage"]["total_tokens"], flush=True)

        positives = [
            folder
            for folder in completed_arms
            if any(
                read(p).get("consistent_positive")
                for p in sorted(folder.glob("[0-9]*/review.json"))
            )
        ]
        if positives:
            tiles.run(positives, root / "tiles", cfg)
    finally:
        arms.account(root)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("budget", type=int, nargs="?", default=12)
    parser.add_argument("joint_budget", type=int, nargs="?", default=96)
    parser.add_argument("--library", type=Path, default=None)
    ns = parser.parse_args()
    run(ns.seed, ns.out, ns.budget, joint_budget=ns.joint_budget, existing_library=ns.library)
