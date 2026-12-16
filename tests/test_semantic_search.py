"""Colab integration tests for NumPy semantic product search.

The four query checks use the pinned Sentence Transformer model and uploaded
catalog artifacts. Run with: python -m unittest -v test_semantic_search.py
"""

from __future__ import annotations

import unittest
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

try:
    from semantic_search import (
        EMBEDDING_DIMENSION,
        MODEL_NAME,
        MODEL_REVISION,
        SemanticProductSearch,
        semantic_search,
    )
except ModuleNotFoundError:
    # Support running from the project root as well as from the Colab folder.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "search"))
    from semantic_search import (
    EMBEDDING_DIMENSION,
    MODEL_NAME,
    MODEL_REVISION,
    SemanticProductSearch,
    semantic_search,
    )


class FixedEncoder:
    """Small deterministic encoder for validation-only unit tests."""

    def __init__(self, vector: np.ndarray):
        self.vector = vector

    def encode(self, texts: list[str], **_: Any) -> np.ndarray:
        return self.vector.reshape(1, -1)


def tiny_mapping(rows: int = 2) -> pd.DataFrame:
    """Create aligned sample mapping rows for validation tests."""
    return pd.DataFrame(
        {
            "faiss_row": np.arange(rows),
            "StockCode": [f"SKU-{i}" for i in range(rows)],
            "Description": [f"Sample product {i}" for i in range(rows)],
            "DescriptionAliases": ["" for _ in range(rows)],
        }
    )


class SemanticSearchValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        vectors = np.zeros((2, EMBEDDING_DIMENSION), dtype=np.float32)
        vectors[0, 0] = 1.0
        vectors[1, 1] = 1.0
        self.vectors = vectors
        self.mapping = tiny_mapping()
        self.searcher = SemanticProductSearch(
            vectors,
            self.mapping,
            model=FixedEncoder(vectors[0]),
        )

    def test_empty_query_is_rejected(self) -> None:
        for query in ("", "   "):
            with self.subTest(query=query), self.assertRaises(ValueError):
                self.searcher.semantic_search(query)

    def test_non_string_query_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.searcher.semantic_search(None)  # type: ignore[arg-type]

    def test_invalid_top_k_is_rejected(self) -> None:
        for top_k in (0, -1):
            with self.subTest(top_k=top_k), self.assertRaises(ValueError):
                self.searcher.semantic_search("sample", top_k=top_k)
        for top_k in (1.5, True, "5"):
            with self.subTest(top_k=top_k), self.assertRaises(TypeError):
                self.searcher.semantic_search("sample", top_k=top_k)  # type: ignore[arg-type]

    def test_top_k_larger_than_catalog_returns_available_rows(self) -> None:
        results = self.searcher.semantic_search("sample", top_k=10)
        self.assertEqual(len(results), 2)

    def test_embedding_dimension_is_validated(self) -> None:
        with self.assertRaisesRegex(ValueError, "384 columns"):
            SemanticProductSearch(
                np.ones((2, 12), dtype=np.float32),
                self.mapping,
                model=FixedEncoder(np.ones(12, dtype=np.float32)),
            )

    def test_mapping_row_alignment_is_validated(self) -> None:
        misaligned = self.mapping.copy()
        misaligned.loc[1, "faiss_row"] = 0
        with self.assertRaisesRegex(ValueError, "sequential"):
            SemanticProductSearch(self.vectors, misaligned, model=FixedEncoder(self.vectors[0]))

    def test_mapping_row_count_is_validated(self) -> None:
        with self.assertRaisesRegex(ValueError, "row count"):
            SemanticProductSearch(
                self.vectors,
                tiny_mapping(rows=1),
                model=FixedEncoder(self.vectors[0]),
            )

    def test_query_vector_dimension_is_validated(self) -> None:
        bad_searcher = SemanticProductSearch(
            self.vectors,
            self.mapping,
            model=FixedEncoder(np.ones(17, dtype=np.float32)),
        )
        with self.assertRaisesRegex(ValueError, "Query embedding"):
            bad_searcher.semantic_search("sample")


class ColabSemanticQueryTests(unittest.TestCase):
    """Integration checks using the real uploaded vectors and pinned model."""

    @classmethod
    def setUpClass(cls) -> None:
        # Colab uploads artifacts into its working directory. In the project,
        # the canonical copies live under models/semantic_search/.
        project_root = Path(__file__).resolve().parents[1]

        def resolve_artifact(filename: str) -> Path:
            uploaded_file = Path(filename)
            if uploaded_file.is_file():
                return uploaded_file
            project_file = project_root / "models" / "semantic_search" / filename
            return project_file

        embeddings_path = resolve_artifact("product_embeddings.npy")
        mapping_path = resolve_artifact("product_mapping.csv")
        if not embeddings_path.is_file() or not mapping_path.is_file():
            raise FileNotFoundError(
                "Upload product_embeddings.npy and product_mapping.csv before running tests."
            )
        cls.searcher = SemanticProductSearch.from_files(
            embeddings_path,
            mapping_path,
            model_name=MODEL_NAME,
            model_revision=MODEL_REVISION,
        )

    def test_successful_semantic_queries_return_ranked_products(self) -> None:
        queries = (
            (
                "Christmas decorations",
                ["22573", "21803", "35953", "22075", "22130"],
            ),
            (
                "Gifts for children",
                ["23007", "85227", "22144", "23010", "22399"],
            ),
            (
                "Handmade crafts",
                ["23843", "22144", "22562", "85177", "85178"],
            ),
            (
                "Home decoration items",
                ["22284", "22573", "85213", "35953", "85212"],
            ),
        )
        for query, expected_stock_codes in queries:
            with self.subTest(query=query):
                results = semantic_search(query, top_k=5, searcher=self.searcher)
                self.assertEqual(
                    list(results.columns),
                    ["StockCode", "Description", "Similarity", "DescriptionAliases"],
                )
                self.assertGreater(len(results), 0)
                self.assertLessEqual(len(results), 5)
                self.assertEqual(
                    results["StockCode"].astype(str).tolist(), expected_stock_codes
                )
                self.assertTrue(results["StockCode"].notna().all())
                self.assertTrue(np.isfinite(results["Similarity"]).all())
                self.assertTrue(results["Similarity"].is_monotonic_decreasing)
                print(f"\nQuery: {query}")
                print(results.to_string(index=False))


if __name__ == "__main__":
    unittest.main(verbosity=2)
