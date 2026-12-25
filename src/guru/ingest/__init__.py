"""Stage 1: ingest and normalize. One adapter per source shape, one output shape."""
from guru.ingest.base import ADAPTERS, ingest_sources  # noqa: F401
from guru.ingest import fixtures, dharmicdata  # noqa: F401  (registers adapters)
