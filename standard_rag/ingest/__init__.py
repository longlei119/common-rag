"""ingest 子包。"""

from standard_rag.ingest.clean import clean_text, strip_boilerplate, strip_repeated_headers
from standard_rag.ingest.dedup import Deduplicator, DedupResult, exact_hash, hamming_distance, simhash
from standard_rag.ingest.incremental import IncrementalManager
from standard_rag.ingest.pipeline import IngestPipeline, IngestResult

__all__ = [
    "IngestPipeline",
    "IngestResult",
    "clean_text",
    "strip_boilerplate",
    "strip_repeated_headers",
    "Deduplicator",
    "DedupResult",
    "exact_hash",
    "simhash",
    "hamming_distance",
    "IncrementalManager",
]
