"""Canonical token budgets shared across the text RAG pipeline."""

# Preserve the current baseline values. Chunking, corpus embedding, query
# encoding, and chunk diagnostics must read these values from this module.
CHUNK_SIZE_TOKENS = 1900
OVERLAP_TOKENS = 100

# Experimental tag-aware recursive GROBID / smaller-window chunking budgets.
EXPERIMENT_CHUNK_SIZE_TOKENS = CHUNK_SIZE_TOKENS // 3
EXPERIMENT_OVERLAP_TOKENS = 75
MIN_CHUNK_TOKENS = 120

MAX_SEQ_LENGTH = 2000
