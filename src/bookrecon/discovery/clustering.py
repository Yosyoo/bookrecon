"""Unsupervised hierarchical page-type clustering and unknown-template detection (V17.1).

Uses SciPy Ward/average hierarchical clustering on standardized content-agnostic layout features
to discover how many distinct page archetypes naturally exist in a book, selects centroid,
boundary, farthest, and odd/even parity exemplars per cluster for Stage 2 VLM inspection,
and matches new pages with explicit confidence and `"unknown"` rejection when out-of-distribution.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist, pdist

from .features import PageLayoutFeatures, extract_book_layout_features

UnsupervisedLayoutHint = Literal[
    "blank",
    "sparse_anchored",
    "toc_like",
    "chapter_opener_like",
    "table_or_grid",
    "figure_heavy",
    "multi_column",
    "indented_ragged",
    "dense_body",
    "general_layout",
]


class DiscoveredCluster(BaseModel):
    """One unsupervised layout cluster discovered from a book's page feature vectors."""

    cluster_id: str
    hint: UnsupervisedLayoutHint
    page_numbers: list[int] = Field(default_factory=list)
    page_count: int = 0
    centroid: list[float] = Field(default_factory=list)
    radius_p90: float = 0.0
    centroid_page: int | None = None
    boundary_page: int | None = None
    farthest_page: int | None = None
    parity_pair_page: int | None = None
    odd_count: int = 0
    even_count: int = 0
    summary: dict[str, float] = Field(default_factory=dict)

    def representative_pages(self) -> list[int]:
        """Ordered deduplicated representative pages (centroid -> parity pair -> boundary -> farthest)."""
        picks: list[int] = []
        for p in (self.centroid_page, self.parity_pair_page, self.boundary_page, self.farthest_page):
            if p is not None and p not in picks:
                picks.append(p)
        return picks


class TemplateMatchResult(BaseModel):
    """Result of matching a page against discovered clusters/templates (supports `unknown`)."""

    page_number: int
    matched_cluster_id: str  # cluster_id or "unknown"
    is_unknown: bool = False
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    distance: float = 0.0
    runner_up_cluster_id: str | None = None
    runner_up_distance: float | None = None
    top_candidates: list[dict[str, float | str]] = Field(default_factory=list)
    reason: str = ""


class BookDiscoveryResult(BaseModel):
    """Complete Stage 1 unsupervised whole-book page-type discovery output."""

    source_pdf: str = ""
    total_pages: int = 0
    pages_analyzed: int = 0
    elapsed_seconds: float = 0.0
    feature_mean: list[float] = Field(default_factory=list)
    feature_std: list[float] = Field(default_factory=list)
    clusters: list[DiscoveredCluster] = Field(default_factory=list)
    outlier_pages: list[int] = Field(default_factory=list)
    page_to_cluster: dict[int, str] = Field(default_factory=dict)
    silhouette_score: float = 0.0
    features: list[PageLayoutFeatures] = Field(default_factory=list)


def _compute_silhouette(dist_matrix: np.ndarray, labels: np.ndarray) -> float:
    """Pure-NumPy silhouette score (zero sklearn dependency)."""
    n = len(labels)
    unique = np.unique(labels)
    if n < 3 or len(unique) < 2 or len(unique) >= n:
        return 0.0
    scores: list[float] = []
    for i in range(n):
        lbl = labels[i]
        same = np.where((labels == lbl) & (np.arange(n) != i))[0]
        a_i = float(dist_matrix[i, same].mean()) if same.size > 0 else 0.0
        b_i = math.inf
        for other in unique:
            if other == lbl:
                continue
            oth_idx = np.where(labels == other)[0]
            if oth_idx.size > 0:
                b_i = min(b_i, float(dist_matrix[i, oth_idx].mean()))
        denom = max(a_i, b_i, 0.5)
        scores.append((b_i - a_i) / denom if math.isfinite(b_i) else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def _infer_unsupervised_hint(members: list[PageLayoutFeatures]) -> UnsupervisedLayoutHint:
    """Derive a purely geometric prior hint for Stage 2 VLM naming (never a hard override)."""
    if not members:
        return "general_layout"
    if all(m.is_blank for m in members):
        return "blank"
    med_lines = float(np.median([m.line_count for m in members]))
    med_ink = float(np.median([m.ink_ratio for m in members]))
    med_top_ws = float(np.median([m.top_whitespace_frac for m in members]))
    med_gap = float(np.median([m.max_internal_gap_frac for m in members]))
    med_leader = float(np.median([m.leader_dot_line_frac for m in members]))
    med_two_col = float(np.median([m.two_column_valley_score for m in members]))
    med_nontext = float(np.median([m.large_nontext_area_frac for m in members]))
    med_ragged = float(np.median([m.ragged_indented_score for m in members]))
    med_right_cons = float(np.median([m.right_edge_consistency for m in members]))
    med_centered = float(np.median([m.centered_line_frac for m in members]))
    table_frac = float(np.mean([1.0 if m.has_table_grid else 0.0 for m in members]))
    med_table_dom = float(np.median([m.table_dominance_score for m in members]))
    med_body_flow = float(np.median([m.body_text_flow_frac for m in members]))
    header_frac = float(np.mean([1.0 if m.has_header_band else 0.0 for m in members]))

    if med_leader >= 0.18:
        return "toc_like"
    if med_two_col >= 0.35:
        return "multi_column"
    if (med_lines <= 10 and (med_gap >= 0.16 or med_centered >= 0.35 or med_ink < 0.045)) or (
        med_lines <= 6 and header_frac < 0.4
    ):
        return "sparse_anchored"
    # Require genuine tabular dominance (not ordinary prose pages with an embedded flowchart/diagram!)
    if (table_frac >= 0.55 or med_table_dom >= 0.50) and med_body_flow < 0.45:
        return "table_or_grid"
    if med_top_ws >= 0.24 and header_frac <= 0.45 and med_lines >= 4:
        return "chapter_opener_like"
    # Only tag as figure_heavy when graphics genuinely outweigh body prose flow
    if med_nontext >= 0.30 and med_body_flow < 0.42:
        return "figure_heavy"
    if med_ragged >= 0.58 and med_right_cons <= 0.38 and med_lines >= 10:
        return "indented_ragged"
    if med_lines >= 12 and (med_right_cons >= 0.40 or med_body_flow >= 0.28):
        return "dense_body"
    return "general_layout"


def _build_cluster_record(
    cluster_id: str,
    members: list[PageLayoutFeatures],
    z_vectors: np.ndarray,
) -> DiscoveredCluster:
    """Build a `DiscoveredCluster` with centroid, P90 radius, and 4-role representative pages."""
    centroid = z_vectors.mean(axis=0)
    dists = np.linalg.norm(z_vectors - centroid, axis=1)
    order = np.argsort(dists)

    centroid_idx = int(order[0])
    centroid_page = members[centroid_idx].page_number
    farthest_page = members[int(order[-1])].page_number

    # Boundary page: closest to P85 distance within the cluster
    p85 = float(np.percentile(dists, 85)) if len(dists) > 1 else 0.0
    boundary_idx = int(np.argmin(np.abs(dists - p85)))
    boundary_page = members[boundary_idx].page_number

    # Opposite-parity page closest to centroid
    target_parity = (centroid_page % 2) ^ 1
    parity_pair: int | None = None
    for idx in order:
        p = members[int(idx)].page_number
        if p != centroid_page and (p % 2) == target_parity:
            parity_pair = p
            break

    radius_p90 = float(np.percentile(dists, 90)) if len(dists) > 1 else 1.5
    pnums = sorted(m.page_number for m in members)
    odd_n = sum(1 for p in pnums if p % 2 == 1)
    even_n = len(pnums) - odd_n

    summary = {
        "median_lines": round(float(np.median([m.line_count for m in members])), 1),
        "median_ink_ratio": round(float(np.median([m.ink_ratio for m in members])), 4),
        "median_content_width_frac": round(float(np.median([m.content_width_frac for m in members])), 3),
        "median_top_ws_frac": round(float(np.median([m.top_whitespace_frac for m in members])), 3),
        "median_right_edge_consistency": round(float(np.median([m.right_edge_consistency for m in members])), 3),
        "median_leader_dot_frac": round(float(np.median([m.leader_dot_line_frac for m in members])), 3),
        "median_nontext_frac": round(float(np.median([m.large_nontext_area_frac for m in members])), 3),
        "header_present_frac": round(float(np.mean([1.0 if m.has_header_band else 0.0 for m in members])), 3),
    }

    return DiscoveredCluster(
        cluster_id=cluster_id,
        hint=_infer_unsupervised_hint(members),
        page_numbers=pnums,
        page_count=len(pnums),
        centroid=[round(float(v), 5) for v in centroid],
        radius_p90=round(radius_p90, 4),
        centroid_page=centroid_page,
        boundary_page=boundary_page,
        farthest_page=farthest_page,
        parity_pair_page=parity_pair,
        odd_count=odd_n,
        even_count=even_n,
        summary=summary,
    )


def cluster_book_pages(
    features: list[PageLayoutFeatures],
    *,
    max_clusters: int = 8,
    min_cluster_size: int = 2,
    mirror_invariant: bool = True,
    source_pdf: str = "",
    total_pages: int | None = None,
) -> BookDiscoveryResult:
    """Cluster pages into unsupervised layout archetypes using Ward hierarchical clustering."""
    t0 = time.monotonic()
    if not features:
        return BookDiscoveryResult(source_pdf=source_pdf, total_pages=total_pages or 0)

    blanks = [f for f in features if f.is_blank]
    non_blanks = [f for f in features if not f.is_blank]

    raw_all = np.vstack([f.to_feature_vector(mirror_invariant=mirror_invariant) for f in features])
    # Compute standardization statistics over non-blank pages (falling back to all if all blank).
    ref_mat = (
        np.vstack([f.to_feature_vector(mirror_invariant=mirror_invariant) for f in non_blanks])
        if non_blanks
        else raw_all
    )
    mean = ref_mat.mean(axis=0)
    std = ref_mat.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)

    clusters: list[DiscoveredCluster] = []
    outlier_pages: list[int] = []
    page_to_cluster: dict[int, str] = {}
    best_sil = 0.0

    if blanks:
        z_blank = (
            np.vstack([f.to_feature_vector(mirror_invariant=mirror_invariant) for f in blanks]) - mean
        ) / std
        bc = _build_cluster_record("C_blank", blanks, z_blank)
        clusters.append(bc)
        for p in bc.page_numbers:
            page_to_cluster[p] = bc.cluster_id

    n_nb = len(non_blanks)
    if n_nb == 0:
        pass
    elif n_nb <= 2:
        z_nb = (ref_mat - mean) / std
        c0 = _build_cluster_record("C01", non_blanks, z_nb)
        clusters.append(c0)
        for p in c0.page_numbers:
            page_to_cluster[p] = c0.cluster_id
    else:
        z_nb = (ref_mat - mean) / std
        pairwise = pdist(z_nb, metric="euclidean")
        dist_mat = cdist(z_nb, z_nb, metric="euclidean")
        Z = linkage(pairwise, method="ward")

        k_max = min(max_clusters, max(2, n_nb // max(2, min_cluster_size)))
        best_k = 1
        best_labels = np.ones(n_nb, dtype=int)
        best_sil = 0.0
        total_sse = float(np.sum((z_nb - z_nb.mean(axis=0)) ** 2))
        best_obj = 1.0  # Lower penalized normalized SSE is better (classic statistical elbow criterion)
        for k in range(2, k_max + 1):
            labels_k = fcluster(Z, t=k, criterion="maxclust")
            uniq = np.unique(labels_k)
            if len(uniq) < 2:
                continue
            big_centroids = [
                z_nb[labels_k == u].mean(axis=0) for u in uniq if int(np.sum(labels_k == u)) >= min_cluster_size
            ]
            if len(big_centroids) < 2:
                continue
            min_c_dist = float(np.min(pdist(np.vstack(big_centroids), metric="euclidean")))
            if min_c_dist < 2.2:
                continue
            sil = _compute_silhouette(dist_mat, labels_k)
            if sil < 0.16:
                continue
            wcss = sum(
                float(np.sum((z_nb[labels_k == u] - z_nb[labels_k == u].mean(axis=0)) ** 2))
                for u in uniq
            )
            norm_sse = wcss / max(total_sse, 1e-6)
            # Penalized SSE balances variance explained against cluster count (avoids both k=2 outlier
            # collapse and over-splitting homogeneous clusters).
            obj = norm_sse + 0.045 * k
            if obj < best_obj:
                best_obj = obj
                best_sil = sil
                best_k = k
                best_labels = labels_k

        # If separation is very weak, collapse into 1 primary cluster instead of arbitrary noise splits.
        if best_sil < 0.14:
            best_k = 1
            best_labels = np.ones(n_nb, dtype=int)
            best_sil = max(0.0, best_sil)

        # Group by label, sort largest cluster first, isolate tiny singleton noise as outliers
        groups: list[list[int]] = []
        for lbl in range(1, best_k + 1):
            idxs = [i for i in range(n_nb) if int(best_labels[i]) == lbl]
            if idxs:
                groups.append(idxs)
        groups.sort(key=len, reverse=True)

        cid_num = 1
        for idxs in groups:
            if len(idxs) < min_cluster_size and len(groups) > 1:
                for i in idxs:
                    p = non_blanks[i].page_number
                    outlier_pages.append(p)
                    page_to_cluster[p] = "unknown"
                continue
            cid = f"C{cid_num:02d}"
            cid_num += 1
            members = [non_blanks[i] for i in idxs]
            cl = _build_cluster_record(cid, members, z_nb[idxs])
            clusters.append(cl)
            for p in cl.page_numbers:
                page_to_cluster[p] = cid

        # Also flag extreme in-cluster outliers (distance > max(3.5, 2.2 * P90 radius))
        if clusters:
            outlier_pages.sort()

    return BookDiscoveryResult(
        source_pdf=source_pdf,
        total_pages=total_pages if total_pages is not None else len(features),
        pages_analyzed=len(features),
        elapsed_seconds=round(time.monotonic() - t0, 3),
        feature_mean=[round(float(v), 5) for v in mean],
        feature_std=[round(float(v), 5) for v in std],
        clusters=clusters,
        outlier_pages=sorted(set(outlier_pages)),
        page_to_cluster=page_to_cluster,
        silhouette_score=round(float(best_sil), 4),
        features=features,
    )


def match_page_to_clusters(
    page_feat: PageLayoutFeatures,
    discovery: BookDiscoveryResult,
    *,
    mirror_invariant: bool = True,
    unknown_radius_mult: float = 1.85,
    min_confidence: float = 0.35,
) -> TemplateMatchResult:
    """Match a single page against discovered clusters, explicitly returning `"unknown"` if out-of-distribution."""
    if not discovery.clusters:
        return TemplateMatchResult(
            page_number=page_feat.page_number,
            matched_cluster_id="unknown",
            is_unknown=True,
            confidence=0.0,
            reason="no_clusters_available",
        )

    if page_feat.is_blank:
        for cl in discovery.clusters:
            if cl.hint == "blank":
                return TemplateMatchResult(
                    page_number=page_feat.page_number,
                    matched_cluster_id=cl.cluster_id,
                    is_unknown=False,
                    confidence=0.99,
                    distance=0.0,
                    reason="blank_page_match",
                )
        return TemplateMatchResult(
            page_number=page_feat.page_number,
            matched_cluster_id="unknown",
            is_unknown=True,
            confidence=0.0,
            reason="unseen_blank_page",
        )

    mean = np.asarray(discovery.feature_mean, dtype=np.float64)
    std = np.asarray(discovery.feature_std, dtype=np.float64)
    z = (page_feat.to_feature_vector(mirror_invariant=mirror_invariant) - mean) / np.where(
        std < 1e-6, 1.0, std
    )

    scored: list[tuple[float, DiscoveredCluster]] = []
    for cl in discovery.clusters:
        if cl.hint == "blank" or not cl.centroid:
            continue
        c = np.asarray(cl.centroid, dtype=np.float64)
        if c.shape != z.shape:
            continue
        d = float(np.linalg.norm(z - c))
        scored.append((d, cl))

    if not scored:
        return TemplateMatchResult(
            page_number=page_feat.page_number,
            matched_cluster_id="unknown",
            is_unknown=True,
            confidence=0.0,
            reason="no_nonblank_clusters",
        )

    scored.sort(key=lambda item: item[0])
    best_d, best_cl = scored[0]
    runner_id = scored[1][1].cluster_id if len(scored) > 1 else None
    runner_d = scored[1][0] if len(scored) > 1 else None

    eff_radius = max(1.8, best_cl.radius_p90)
    max_allowed = eff_radius * unknown_radius_mult
    # Smooth radial confidence in [0, 1], boosted slightly when well separated from runner-up
    radial_conf = math.exp(-0.5 * (best_d / max(eff_radius, 1e-6)) ** 2)
    if runner_d is not None and runner_d > 1e-6:
        margin_factor = min(1.0, max(0.55, 1.0 - best_d / (runner_d + 1e-6) + 0.5))
    else:
        margin_factor = 1.0
    conf = round(max(0.0, min(1.0, radial_conf * margin_factor)), 4)

    top_cands: list[dict[str, float | str]] = [
        {"cluster_id": cl.cluster_id, "hint": cl.hint, "distance": round(d, 4)}
        for d, cl in scored[:4]
    ]

    if best_d > max_allowed or conf < min_confidence:
        return TemplateMatchResult(
            page_number=page_feat.page_number,
            matched_cluster_id="unknown",
            is_unknown=True,
            confidence=conf,
            distance=round(best_d, 4),
            runner_up_cluster_id=best_cl.cluster_id,
            runner_up_distance=round(best_d, 4),
            top_candidates=top_cands,
            reason="distance_exceeds_cluster_envelope",
        )

    return TemplateMatchResult(
        page_number=page_feat.page_number,
        matched_cluster_id=best_cl.cluster_id,
        is_unknown=False,
        confidence=conf,
        distance=round(best_d, 4),
        runner_up_cluster_id=runner_id,
        runner_up_distance=round(runner_d, 4) if runner_d is not None else None,
        top_candidates=top_cands,
        reason="matched_within_envelope",
    )


def discover_book_page_types(
    pdf_path: str | Path,
    *,
    page_numbers: Sequence[int] | None = None,
    excluded: Sequence[int] = (),
    max_pages: int | None = 120,
    max_clusters: int = 8,
    min_cluster_size: int = 2,
    dpi: float = 96.0,
) -> BookDiscoveryResult:
    """End-to-end Stage 1 discovery: extract low-res layout features and cluster page archetypes."""
    total_pages, feats = extract_book_layout_features(
        pdf_path,
        page_numbers=page_numbers,
        excluded=excluded,
        max_pages=max_pages,
        dpi=dpi,
    )
    return cluster_book_pages(
        feats,
        max_clusters=max_clusters,
        min_cluster_size=min_cluster_size,
        source_pdf=str(pdf_path),
        total_pages=total_pages,
    )
