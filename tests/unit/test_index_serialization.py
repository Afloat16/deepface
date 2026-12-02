"""Concurrent index builds must keep independent galleries separate."""

from concurrent.futures import ThreadPoolExecutor
import tempfile
import threading

import numpy as np
import pytest

from deepface.modules import datastore
from deepface.modules.database.sqlite import SqliteClient

faiss = pytest.importorskip("faiss")


def _gallery(path, offset):
    vectors = np.ones((2, 128), dtype=np.float32)
    vectors[:, 0] = offset
    vectors[1, 1] = 2.0
    client = SqliteClient(connection_details=str(path))
    try:
        client.insert_embeddings(
            [
                {
                    "img_name": f"face-{i}.jpg",
                    "face": np.full((2, 2, 3), i / 2),
                    "embedding": vector.tolist(),
                    "model_name": "Facenet",
                    "detector_backend": "opencv",
                    "aligned": True,
                    "l2_normalized": False,
                }
                for i, vector in enumerate(vectors)
            ]
        )
    finally:
        client.close()
    return vectors


def _build(path):
    datastore.build_index(
        model_name="Facenet", database_type="sqlite", connection_details=str(path)
    )


def test_concurrent_galleries_persist_their_own_index(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    paths = [tmp_path / "first.db", tmp_path / "second.db"]
    vectors = [_gallery(path, offset) for path, offset in zip(paths, [0.0, 10.0])]
    written = threading.Barrier(2)
    write_index = faiss.write_index

    def overlapping_writes(*args):
        write_index(*args)
        # Both builds finish serialization before either saves its database row.
        written.wait(timeout=10)

    monkeypatch.setattr(faiss, "write_index", overlapping_writes)
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(_build, paths))

    for path, expected in zip(paths, vectors):
        client = SqliteClient(connection_details=str(path))
        try:
            raw = client.get_embeddings_index("Facenet", "opencv", True, False)
        finally:
            client.close()
        index = faiss.deserialize_index(np.frombuffer(raw, dtype=np.uint8))
        distances, ids = index.search(expected, 1)
        np.testing.assert_array_equal(ids[:, 0], [1, 2])
        np.testing.assert_array_equal(distances[:, 0], [0.0, 0.0])
    assert not list(tmp_path.rglob("*.faiss"))


def test_failed_database_upload_leaves_no_index_file(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    path = tmp_path / "gallery.db"
    _gallery(path, 0.0)

    def fail_upload(*args, **kwargs):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(SqliteClient, "upsert_embeddings_index", fail_upload)
    with pytest.raises(RuntimeError, match="database unavailable"):
        _build(path)
    assert not list(tmp_path.rglob("*.faiss"))
