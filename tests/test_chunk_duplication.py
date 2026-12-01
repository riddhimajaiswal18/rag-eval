from __future__ import annotations

import json
import unittest

from preprocessing import chunking


class ChunkingOutputTests(unittest.TestCase):
    def test_chunk_ids_are_unique_across_chunk_files(self):
        files = sorted(chunking.CHUNKS_DIR.glob("*_chunks.json"))
        if not files:
            self.skipTest(f"No generated chunk files found in {chunking.CHUNKS_DIR}")

        chunk_ids = []
        for path in files:
            document = json.loads(path.read_text(encoding="utf-8"))
            chunk_ids.extend(chunk["chunk_id"] for chunk in document.get("chunks", []))

        self.assertEqual(
            len(chunk_ids),
            len(set(chunk_ids)),
            "Chunk IDs must be unique across all generated chunk files.",
        )


if __name__ == "__main__":
    unittest.main()
