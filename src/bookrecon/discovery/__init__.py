"""Stage 1: Whole-book layout feature extraction, unsupervised page clustering, and template matching (V17.1)."""

from .clustering import (
    BookDiscoveryResult,
    DiscoveredCluster,
    TemplateMatchResult,
    cluster_book_pages,
    discover_book_page_types,
    match_page_to_clusters,
)
from .features import (
    PageLayoutFeatures,
    extract_book_layout_features,
    extract_page_layout_features,
)

__all__ = [
    "BookDiscoveryResult",
    "DiscoveredCluster",
    "PageLayoutFeatures",
    "TemplateMatchResult",
    "cluster_book_pages",
    "discover_book_page_types",
    "extract_book_layout_features",
    "extract_page_layout_features",
    "match_page_to_clusters",
]
