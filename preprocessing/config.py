"""Canonical token budgets shared across the text RAG pipeline."""

# Preserve the current baseline values. Chunking, corpus embedding, query
# encoding, and chunk diagnostics must read these values from this module.
CHUNK_SIZE_TOKENS = 1900
OVERLAP_TOKENS = 100
MAX_SEQ_LENGTH = 2000
