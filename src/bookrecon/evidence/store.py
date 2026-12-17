"""Persistent book-level evidence & design cache with strict reuse policies (V17.0)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from ..util import file_hash, write_json
from .models import BookProjectManifest, ExperimentMode, FailureRecord, PageEvidence

CacheArtifactKind = Literal[
    "physical_measurements",
    "page_features",
    "page_evidence",
    "clustering",
    "verified_book_design",
    "historical_vlm_plan",
    "manual_structure",
]

# Reuse policy aligned with cross-book evaluation discipline:
# - Objective measurements & clustering are freely reusable for the same source SHA-256 + module version.
# - Verified book design is reusable only with explicit version tracking.
# - Historical VLM plans and manual annotations are NEVER reusable in automatic reconstruction runs.
_AUTO_RUN_REUSABLE: frozenset[CacheArtifactKind] = frozenset(
    {
        "physical_measurements",
        "page_features",
        "page_evidence",
        "clustering",
        "verified_book_design",
    }
)


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class BookEvidenceStore:
    """Book-level project directory storing reusable Stage 0 evidence, discovery, design, IR, and failures."""

    def __init__(
        self,
        project_dir: str | Path,
        *,
        source_pdf: str | Path | None = None,
        source_sha256: str | None = None,
        total_pages: int = 0,
        experiment_mode: ExperimentMode = "real_e2e",
    ) -> None:
        self.root = Path(project_dir).resolve()
        self.evidence_dir = self.root / "evidence"
        self.page_features_dir = self.evidence_dir / "page_features"
        self.pages_evidence_dir = self.evidence_dir / "pages"
        self.design_dir = self.root / "design"
        self.templates_dir = self.design_dir / "templates"
        self.semantic_ir_dir = self.root / "page_ir"
        self.layout_candidates_dir = self.root / "layout_candidates"
        self.eval_dir = self.root / "evaluation"
        self.manifest_path = self.root / "manifest.json"

        for d in (
            self.evidence_dir,
            self.page_features_dir,
            self.pages_evidence_dir,
            self.design_dir,
            self.templates_dir,
            self.semantic_ir_dir,
            self.layout_candidates_dir,
            self.eval_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

        self.manifest = self._load_or_init_manifest(
            source_pdf=source_pdf,
            source_sha256=source_sha256,
            total_pages=total_pages,
            experiment_mode=experiment_mode,
        )

    def _load_or_init_manifest(
        self,
        *,
        source_pdf: str | Path | None,
        source_sha256: str | None,
        total_pages: int,
        experiment_mode: ExperimentMode,
    ) -> BookProjectManifest:
        if source_sha256 is None and source_pdf is not None and Path(source_pdf).is_file():
            source_sha256 = file_hash(Path(source_pdf))
        if self.manifest_path.is_file():
            existing = BookProjectManifest.model_validate_json(
                self.manifest_path.read_text(encoding="utf-8")
            )
            if source_sha256 and existing.source_sha256 != source_sha256:
                raise ValueError(
                    f"Evidence store source_sha256 mismatch: store={existing.source_sha256[:12]} "
                    f"vs requested={source_sha256[:12]}"
                )
            return existing
        now = _utc_now()
        manifest = BookProjectManifest(
            source_pdf=str(source_pdf or ""),
            source_sha256=source_sha256 or "",
            total_pages=total_pages,
            experiment_mode=experiment_mode,
            created_at_utc=now,
            updated_at_utc=now,
        )
        self._save_manifest(manifest)
        return manifest

    def _save_manifest(self, manifest: BookProjectManifest | None = None) -> None:
        m = manifest or self.manifest
        m.updated_at_utc = _utc_now()
        self.manifest = m
        self.manifest_path.write_text(m.model_dump_json(indent=2), encoding="utf-8")

    @staticmethod
    def is_reusable(
        kind: CacheArtifactKind,
        *,
        experiment_mode: ExperimentMode = "real_e2e",
    ) -> bool:
        """Enforce strict isolation between objective evidence and non-reusable historical/manual artifacts."""
        if kind in _AUTO_RUN_REUSABLE:
            return True
        if kind == "historical_vlm_plan":
            return experiment_mode == "historical_replay"
        if kind == "manual_structure":
            return experiment_mode == "manual_structure_replay"
        return False

    def is_module_fresh(self, module_name: str, expected_version: str) -> bool:
        return self.manifest.module_versions.get(module_name) == expected_version

    def mark_module_version(self, module_name: str, version: str) -> None:
        self.manifest.module_versions[module_name] = version
        self._save_manifest()

    def invalidate_module(self, module_name: str) -> list[str]:
        """Invalidate cached artifacts owned by `module_name` and remove its version stamp."""
        removed: list[str] = []
        mapping: dict[str, list[Path]] = {
            "physical_measurements": [self.evidence_dir / "physical_measurements.json"],
            "page_features": list(self.page_features_dir.glob("*.json")),
            "page_evidence": list(self.pages_evidence_dir.glob("*.json")),
            "clustering": [self.evidence_dir / "clustering.json"],
            "verified_book_design": [
                self.design_dir / "book_design.json",
                *self.templates_dir.glob("*.json"),
            ],
        }
        for path in mapping.get(module_name, []):
            if path.is_file():
                path.unlink()
                removed.append(str(path.relative_to(self.root)))
        self.manifest.module_versions.pop(module_name, None)
        self._save_manifest()
        return removed

    def save_page_evidence(self, page: PageEvidence, *, module_version: str = "1.0") -> Path:
        path = self.pages_evidence_dir / f"p{page.page_number:04d}.json"
        path.write_text(page.model_dump_json(indent=2), encoding="utf-8")
        self.mark_module_version("page_evidence", module_version)
        return path

    def load_page_evidence(
        self,
        page_number: int,
        *,
        expected_version: str = "1.0",
        experiment_mode: ExperimentMode = "real_e2e",
    ) -> PageEvidence | None:
        if not self.is_reusable("page_evidence", experiment_mode=experiment_mode):
            return None
        if not self.is_module_fresh("page_evidence", expected_version):
            return None
        path = self.pages_evidence_dir / f"p{page_number:04d}.json"
        if not path.is_file():
            return None
        return PageEvidence.model_validate_json(path.read_text(encoding="utf-8"))

    def save_json_artifact(
        self,
        kind: CacheArtifactKind,
        payload: dict[str, Any],
        *,
        module_version: str = "1.0",
        subkey: str | None = None,
    ) -> Path:
        path = self._artifact_path(kind, subkey=subkey)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, payload)
        self.mark_module_version(kind, module_version)
        return path

    def load_json_artifact(
        self,
        kind: CacheArtifactKind,
        *,
        expected_version: str = "1.0",
        experiment_mode: ExperimentMode = "real_e2e",
        subkey: str | None = None,
    ) -> dict[str, Any] | None:
        if not self.is_reusable(kind, experiment_mode=experiment_mode):
            return None
        if not self.is_module_fresh(kind, expected_version):
            return None
        path = self._artifact_path(kind, subkey=subkey)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def save_failures(self, records: list[FailureRecord]) -> Path:
        path = self.eval_dir / "failures.json"
        summary = {
            "total": len(records),
            "blocking": sum(1 for r in records if r.blocking),
            "diagnostic_fallbacks": sum(1 for r in records if r.is_diagnostic_fallback),
            "by_category": {},
            "records": [r.model_dump() for r in records],
        }
        counts: dict[str, int] = {}
        for rec in records:
            counts[rec.category] = counts.get(rec.category, 0) + 1
        summary["by_category"] = counts
        write_json(path, summary)
        return path

    def save_page_ir(self, page_number: int, payload: dict[str, Any]) -> Path:
        path = self.semantic_ir_dir / f"p{page_number:04d}.json"
        write_json(path, payload)
        return path

    def append_trace_line(self, filename: str, record: dict[str, Any]) -> Path:
        path = self.root / filename
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return path

    def save_run_artifact(self, filename: str, payload: dict[str, Any]) -> Path:
        path = self.root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, payload)
        return path

    def _artifact_path(self, kind: CacheArtifactKind, *, subkey: str | None = None) -> Path:
        if kind == "physical_measurements":
            return self.evidence_dir / "physical_measurements.json"
        if kind == "page_features":
            name = f"{subkey}.json" if subkey else "all_pages.json"
            return self.page_features_dir / name
        if kind == "clustering":
            return self.evidence_dir / "clustering.json"
        if kind == "verified_book_design":
            return self.design_dir / "book_design.json"
        if kind == "historical_vlm_plan":
            return self.root / "pages" / "historical_plans" / f"{subkey or 'plan'}.json"
        if kind == "manual_structure":
            return self.root / "pages" / "manual_structure" / f"{subkey or 'manual'}.json"
        return self.pages_evidence_dir / f"{subkey or 'page'}.json"
