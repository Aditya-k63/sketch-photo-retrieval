"""Vector stores for the photo gallery.

Both backends expose the same interface:

    search(query_embedding, top_k) -> list[SearchHit]

- InMemoryPhotoIndex : brute-force numpy cosine search (local demo, ~1k gallery)
- PgVectorPhotoStore : Postgres + pgvector with an HNSW cosine index (docker-compose)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np


@dataclass(frozen=True)
class SearchHit:
    identity: str
    similarity: float
    style: int | None = None


class PhotoIndex(Protocol):
    def search(
        self, query_embedding: np.ndarray, top_k: int = 5
    ) -> list[SearchHit]: ...


class InMemoryPhotoIndex:
    """Cosine similarity over L2-normalised embeddings held in RAM."""

    def __init__(
        self,
        photo_embeddings: np.ndarray,
        identities: Sequence[str],
        styles: Sequence[int] | None = None,
    ) -> None:
        emb = np.asarray(photo_embeddings, dtype=np.float32)
        self.embeddings = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        self.identities = np.asarray(identities).astype(str)
        self.styles = None if styles is None else np.asarray(styles).astype(int)

    @classmethod
    def from_npz(cls, npz_path: str | Path) -> "InMemoryPhotoIndex":
        # allow_pickle=True: our own artifact stores `identities` as an object array
        data = np.load(npz_path, allow_pickle=True)
        styles = data["style"] if "style" in data.files else None
        return cls(data["photo_embs"], data["identities"], styles)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[SearchHit]:
        q = np.asarray(query_embedding, dtype=np.float32)
        q = q / np.linalg.norm(q)
        sims = self.embeddings @ q
        top = np.argsort(-sims)[:top_k]
        return [
            SearchHit(
                identity=str(self.identities[i]),
                similarity=float(sims[i]),
                style=None if self.styles is None else int(self.styles[i]),
            )
            for i in top
        ]


def ensure_pgvector_seeded(dsn: str, npz_path: str | Path) -> None:
    """Create schema + HNSW index and seed the table from the embeddings npz if empty."""
    import psycopg
    from pgvector import Vector
    from pgvector.psycopg import register_vector

    data = np.load(npz_path, allow_pickle=True)
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS photo_embeddings (
                identity TEXT PRIMARY KEY,
                style INTEGER,
                embedding vector(512) NOT NULL
            )
            """
        )
        count = conn.execute("SELECT count(*) FROM photo_embeddings").fetchone()[0]
        if count == 0:
            rows = [
                (
                    str(identity),
                    int(style),
                    Vector(np.asarray(emb, dtype=np.float32).tolist()),
                )
                for identity, style, emb in zip(
                    data["identities"], data["style"], data["photo_embs"]
                )
            ]
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO photo_embeddings (identity, style, embedding) "
                    "VALUES (%s, %s, %s)",
                    rows,
                )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS photo_embeddings_hnsw "
                "ON photo_embeddings USING hnsw (embedding vector_cosine_ops)"
            )


class PgVectorPhotoStore:
    """pgvector backend: cosine distance operator <=> on a vector(512) column."""

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[SearchHit]:
        import psycopg
        from pgvector import Vector
        from pgvector.psycopg import register_vector

        q = Vector(np.asarray(query_embedding, dtype=np.float32).tolist())
        with psycopg.connect(self.dsn) as conn:
            register_vector(conn)
            rows = conn.execute(
                """
                SELECT identity, style, 1 - (embedding <=> %s) AS similarity
                FROM photo_embeddings
                ORDER BY embedding <=> %s
                LIMIT %s
                """,
                (q, q, top_k),
            ).fetchall()
        return [
            SearchHit(identity=row[0], style=row[1], similarity=float(row[2]))
            for row in rows
        ]
