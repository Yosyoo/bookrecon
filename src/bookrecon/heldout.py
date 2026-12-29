"""Two real hierarchy runs with an isolated calibration window and an immutable theme."""

from __future__ import annotations

import json
from pathlib import Path

import pypdfium2 as pdfium

from .config import VLMConfig
from .util import file_hash, parse_pages, write_json
from .v2_pipeline import run_v2_book_pipeline
from .vlm_client import record_model_calls, reuse_probe, vision_probe


def _scope(folder: Path, held: list[int]) -> dict:
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    census = read("whole_book_census.json")
    measurements = read("measurement_scope.json")
    if census["excluded_pages"] != held or measurements["excluded"] != held:
        raise ValueError("Calibration scope differs from requested split")
    sampled = {
        **measurements["sampled"],
        "census": census["sampled_pages"],
        "exemplars": census["exemplar_pages"],
        "discovery": [f["page_number"] for f in read("discovery.json")["features"]],
    }
    if any(set(held).intersection(pages) for pages in sampled.values()):
        raise ValueError("Detected target leakage into book-level sampling")
    return sampled


def run_heldout(pdf: Path, output: Path, calibration: str, targets: str, rounds: int, cfg: VLMConfig) -> dict:
    with pdfium.PdfDocument(str(pdf)) as doc:
        train, held = parse_pages(calibration, len(doc)), parse_pages(targets, len(doc))
    if set(train).intersection(held):
        raise ValueError("Calibration and target pages must be disjoint")
    output.mkdir(parents=True, exist_ok=False)
    record = {
        "source_sha256": file_hash(pdf), "model": cfg.model, "rounds": rounds,
        "calibration_pages": train, "target_pages": held, "status": "started",
        "scope": "same_book_frozen_theme", "phases": {},
    }
    path = output / "heldout.json"
    write_json(path, record)
    try:
        with record_model_calls(output / "probe"):
            record["probe"] = vision_probe(cfg)
        if not record["probe"]["vision_verified"]:
            record["status"] = "vision_unverified"
            return record
        frozen = None
        for phase, pages in (("calibration", train), ("target", held)):
            folder = output / phase
            current = record["phases"][phase] = {"pages": pages}
            write_json(path, record)
            with reuse_probe(cfg, record["probe"]), record_model_calls(folder / "vlm") as calls:
                current["vlm_client_calls"] = calls
                run_v2_book_pipeline(
                    pdf, folder, decode_pages=pages, measure_excluded=held, vlm_config=cfg,
                    refine_max_rounds=rounds, figure_policy="strict-vector",
                    book_spec_cache=output / "theme", frozen_manifest=frozen,
                )
            current["sampled"] = _scope(folder, held)
            report = json.loads((folder / "hierarchy_typst/hierarchy_report.json").read_text())
            current["quality"] = json.loads((folder / "quality.json").read_text())
            current["theme_sha256"] = file_hash(folder / "book_theme.typ")
            current["manifest"] = report.get("theme_manifest_sha256")
            current["cache_hit"] = report["spec_cache_hit"]
            current["visual_verified"] = [t["page_number"] for t in report["page_telemetry"]
                                          if t.get("visual_verified") and not t.get("compiled_via_fallback")]
            if [t["page_number"] for t in report["page_telemetry"]] != pages:
                raise ValueError("Page telemetry does not match requested pages")
            if not any(c["images"] and c["status"]["outcome"] == "received" for c in calls):
                record["status"] = "no_image_response"
                return record
            if phase == "calibration":
                frozen = current["manifest"]
                if not frozen or current["cache_hit"]:
                    record["status"] = "calibration_not_frozen"
                    return record
            elif (not current["cache_hit"] or current["manifest"] != frozen
                  or current["theme_sha256"] != record["phases"]["calibration"]["theme_sha256"]):
                raise ValueError("Target phase did not reuse the frozen theme")
        record["accepted"] = current["quality"].get("accepted") is True
        record["status"] = "completed"
        return record
    except Exception as exc:
        record.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        statuses = [record["probe"]] if "probe" in record else []
        statuses.extend(call["status"] for phase in record["phases"].values()
                        for call in phase.get("vlm_client_calls", []))
        record["usage"] = {
            "calls": len(statuses),
            "attempts": sum(s.get("attempts", 0) for s in statuses),
            "responses_with_usage": sum("total_tokens" in s.get("usage", {}) for s in statuses),
            "reported_tokens": sum(s.get("usage", {}).get("total_tokens", 0) for s in statuses),
        }
        write_json(path, record)
