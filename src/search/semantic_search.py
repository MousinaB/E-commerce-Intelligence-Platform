"""NumPy-based semantic product search over precomputed product embeddings.

The local FAISS artifact is intentionally not used. Query vectors are generated
with the same pinned Sentence Transformer model used to create the catalog
embeddings, while ranking is an exact NumPy matrix multiplication.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EMBEDDING_DIMENSION = 384
RESULT_COLUMNS = ["StockCode", "Description", "Similarity", "DescriptionAliases"]
MAPPING_COLUMNS = ["faiss_row", "StockCode", "Description", "DescriptionAliases"]


class SemanticProductSearch:
    """Search a product catalog using normalized semantic embeddings.

    Args:
        embeddings: Matrix with one normalized 384-dimensional row per product.
        product_mapping: DataFrame whose ``faiss_row`` values align exactly with
            the embedding row order. The FAISS index itself is never loaded.
        model: Optional encoder-like object, useful for testing. If omitted, the
            pinned Sentence Transformer is loaded lazily at construction time.
    """

    def __init__(
        self,
        embeddings: np.ndarray,
        product_mapping: pd.DataFrame,
        model: Any | None = None,
        *,
        model_name: str = MODEL_NAME,
        model_revision: str = MODEL_REVISION,
        device: str = "cpu",
    ) -> None:
        self.embeddings = self._validate_embeddings(embeddings)
        self.product_mapping = self._validate_mapping(product_mapping)
        if len(self.product_mapping) != len(self.embeddings):
            raise ValueError(
                "Product mapping row count must equal the number of embedding rows."
            )

        expected_rows = np.arange(len(self.product_mapping), dtype=np.int64)
        actual_rows = pd.to_numeric(
            self.product_mapping["faiss_row"], errors="coerce"
        ).to_numpy()
        if not np.array_equal(actual_rows, expected_rows):
            raise ValueError(
                "Product mapping faiss_row values must be sequential and align "
                "with embedding row order (0 through N-1)."
            )
        if self.product_mapping["StockCode"].duplicated().any():
            raise ValueError("Product mapping must contain one row per StockCode.")

        self.model_name = model_name
        self.model_revision = model_revision
        self.device = device
        self._model = model
        if self._model is None:
            self._model = self._load_model(model_name, model_revision, device)
        # This array is shared through st.cache_resource in the dashboard.
        self.embeddings.setflags(write=False)

    @classmethod
    def from_files(
        cls,
        embeddings_path: str | Path = "product_embeddings.npy",
        mapping_path: str | Path = "product_mapping.csv",
        *,
        model_name: str = MODEL_NAME,
        model_revision: str = MODEL_REVISION,
        device: str = "cpu",
    ) -> "SemanticProductSearch":
        """Load the NumPy vectors and mapping CSV, then initialize the encoder.

        The FAISS index path is deliberately not accepted or accessed.
        """
        embeddings_file = Path(embeddings_path)
        mapping_file = Path(mapping_path)
        if not embeddings_file.is_file():
            raise FileNotFoundError(f"Embedding file not found: {embeddings_file}")
        if not mapping_file.is_file():
            raise FileNotFoundError(f"Product mapping file not found: {mapping_file}")

        embeddings = np.load(embeddings_file, allow_pickle=False)
        mapping = pd.read_csv(
            mapping_file,
            dtype={
                "StockCode": "string",
                "Description": "string",
                "DescriptionAliases": "string",
            },
        )
        return cls(
            embeddings,
            mapping,
            model_name=model_name,
            model_revision=model_revision,
            device=device,
        )

    @staticmethod
    def _load_model(model_name: str, revision: str, device: str = "cpu") -> Any:
        """Load Sentence Transformers only when a search object is created."""
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Sentence Transformers is required to generate query embeddings. "
                "Install the dashboard deployment requirements."
            ) from exc

        try:
            return SentenceTransformer(model_name, revision=revision, device=device)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load model {model_name!r} at revision {revision!r}."
            ) from exc

    @staticmethod
    def _validate_embeddings(embeddings: np.ndarray) -> np.ndarray:
        """Validate catalog vector shape, values, dtype, and normalization."""
        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != EMBEDDING_DIMENSION:
            raise ValueError(
                "Product embeddings must be a 2D matrix with exactly "
                f"{EMBEDDING_DIMENSION} columns; received shape {matrix.shape}."
            )
        if matrix.shape[0] == 0:
            raise ValueError("Product embeddings cannot be empty.")
        if not np.isfinite(matrix).all():
            raise ValueError("Product embeddings contain non-finite values.")
        norms = np.linalg.norm(matrix, axis=1)
        if np.any(norms == 0) or not np.allclose(norms, 1.0, atol=1e-3):
            raise ValueError("Product embeddings must be normalized unit vectors.")
        # Own the validated buffer so marking it read-only does not affect a
        # caller's input array. The catalog is small enough for this one-time copy.
        return np.array(matrix, dtype=np.float32, order="C", copy=True)

    @staticmethod
    def _validate_mapping(product_mapping: pd.DataFrame) -> pd.DataFrame:
        """Validate and copy the mapping used to translate vector rows."""
        if not isinstance(product_mapping, pd.DataFrame):
            raise TypeError("product_mapping must be a pandas DataFrame.")
        missing = set(MAPPING_COLUMNS).difference(product_mapping.columns)
        if missing:
            raise ValueError(f"Product mapping is missing columns: {sorted(missing)}")
        mapping = product_mapping[MAPPING_COLUMNS].copy().reset_index(drop=True)
        if mapping["StockCode"].isna().any():
            raise ValueError("Product mapping contains missing StockCode values.")
        for column in ("Description", "DescriptionAliases"):
            mapping[column] = mapping[column].fillna("").astype(str)
        if mapping["faiss_row"].isna().any():
            raise ValueError("Product mapping contains missing faiss_row values.")
        return mapping

    def _encode_query(self, query: str) -> np.ndarray:
        """Encode a single query and return a validated normalized float32 vector."""
        encoded = self._model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vector = np.asarray(encoded, dtype=np.float32)
        if vector.ndim == 2 and vector.shape[0] == 1:
            vector = vector[0]
        if vector.ndim != 1 or vector.shape[0] != self.embeddings.shape[1]:
            raise ValueError(
                "Query embedding must have exactly "
                f"{self.embeddings.shape[1]} dimensions; received shape {vector.shape}."
            )
        if not np.isfinite(vector).all():
            raise ValueError("Query embedding contains non-finite values.")
        norm = float(np.linalg.norm(vector))
        if norm == 0:
            raise ValueError("Query embedding has zero length and cannot be normalized.")
        vector = vector / norm
        if not np.isclose(np.linalg.norm(vector), 1.0, atol=1e-5):
            raise ValueError("Query embedding could not be normalized.")
        return np.ascontiguousarray(vector, dtype=np.float32)

    def semantic_search(self, query: str, top_k: int = 5) -> pd.DataFrame:
        """Return the best matching products for a natural-language query.

        Args:
            query: Non-empty natural-language search text.
            top_k: Positive integer number of matches to return. Values greater
                than the catalog size return the full catalog.

        Returns:
            DataFrame with ``StockCode``, ``Description``, ``Similarity``, and
            ``DescriptionAliases`` columns, ranked by cosine similarity.

        Raises:
            ValueError: For blank queries, invalid ``top_k``, or invalid vectors.
            TypeError: If query is not text or ``top_k`` is not an integer.
        """
        if not isinstance(query, str):
            raise TypeError("query must be a string.")
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("query must not be empty or whitespace only.")
        if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)):
            raise TypeError("top_k must be a positive integer.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        query_vector = self._encode_query(cleaned_query)
        # Catalog and query vectors are normalized, so dot product is cosine similarity.
        similarities = self.embeddings @ query_vector
        result_count = min(int(top_k), len(self.product_mapping))
        best_rows = np.argsort(-similarities, kind="stable")[:result_count]

        results = self.product_mapping.iloc[best_rows][
            ["StockCode", "Description", "DescriptionAliases"]
        ].copy()
        results.insert(2, "Similarity", similarities[best_rows])
        return results[RESULT_COLUMNS].reset_index(drop=True)


def semantic_search(
    query: str,
    top_k: int = 5,
    *,
    searcher: SemanticProductSearch,
) -> pd.DataFrame:
    """Functional wrapper around :meth:`SemanticProductSearch.semantic_search`."""
    if not isinstance(searcher, SemanticProductSearch):
        raise TypeError("searcher must be a SemanticProductSearch instance.")
    return searcher.semantic_search(query, top_k=top_k)
