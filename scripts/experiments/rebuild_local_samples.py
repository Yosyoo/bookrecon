"""Rebuild the existing two-page probe locally, without remote service calls."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader, PdfWriter

from bookrecon.config import ReconstructionConfig
from bookrecon.evaluate import evaluate
from bookrecon.models import BookSpec, Operation, Proposal
from bookrecon.proposals import apply_proposal
from bookrecon.renderer import render
from bookrecon.report import write_report
from bookrecon.upright import rebuild_upright
from bookrecon.util import write_json


def main():
    cfg = ReconstructionConfig.load("configs/vision-probe.yaml")
    root = Path("results/geometry/upright-rebuild")
    results, writer = [], PdfWriter()
    for name in ["math", "social"]:
        source = BookSpec.load(Path("results/validation/probe-hybrid") / name / "book.json")
        geometry = Path("results/audits/upright-audit") / f"{name}-raster-upright.geometry.json"
        directory = root / name
        book, artifact, evaluation = rebuild_upright(
            source, cfg, directory, geometry_file=geometry if geometry.is_file() else None
        )
        if name == "math":
            line = next(line for line in book.pages[0].lines if line.role == "page_number")
            proposal = Proposal(
                base_revision=book.revision,
                task_kind="manual",
                operations=[
                    Operation(
                        kind="use_source_crop",
                        target_id=line.id,
                        values={
                            "reason": "Source audit: retain exact page-number ornament, including italic digit and middle-height side dots; dot identity and individual placement are not verified. Only this footer is replaced."
                        },
                        evidence=line.evidence,
                    )
                ],
            )
            write_json(
                directory / "footer-retention.proposal.json", proposal.model_dump(mode="json")
            )
            book, _ = apply_proposal(book, proposal)
            book.metadata["upright_rebuild"]["footer_source_retention"] = {
                "target_id": line.id,
                "reason": "Original numeral and both decorative dots preserved; no character deleted or invisible text added.",
            }
            artifact = render(book, directory / "reviewed", dpi=cfg.render_dpi)
            evaluation = evaluate(
                book, artifact, cfg.geometry_tolerance_bp, cfg.minimum_text_fraction
            )
            book.metadata["status"] = evaluation.status
            book.save(directory / "book.json")
            artifact.save(directory / "artifact.json")
            write_json(directory / "evaluation.json", evaluation.model_dump(mode="json"))
            write_report(book, artifact, evaluation, directory / "report")
        assert book.content_fingerprint() == source.content_fingerprint()
        writer.append(PdfReader(artifact.pdf_path))
        results.append(
            {
                "book": name,
                "pdf": artifact.pdf_path,
                "report": str((directory / "report/index.html").resolve()),
                "status": evaluation.status,
                "content_and_line_membership_unchanged": True,
                "new_remote_calls": 0,
                "upright": evaluation.pages[book.pages[0].id].get("upright"),
                "text_fraction": evaluation.summary["text_fraction"],
                "raster_page_fraction": evaluation.summary["raster_page_fraction"],
            }
        )
    writer.add_metadata(
        {
            "/Title": "扫描书籍版式修正 - 待复核",
            "/Subject": "Horizontal rules and measured formula anchors corrected; local-only reconstruction",
        }
    )
    with (root / "reconstructed.pdf").open("wb") as stream:
        writer.write(stream)
    write_json(
        root / "summary.json",
        {
            "results": results,
            "combined_pdf": str((root / "reconstructed.pdf").resolve()),
            "new_remote_calls": 0,
            "additional_service_cost": 0,
            "content_and_line_membership_unchanged": True,
        },
    )
    print(
        "Rebuilt two local pages; no remote OCR or VLM calls. See results/geometry/upright-rebuild/summary.json"
    )


if __name__ == "__main__":
    main()
