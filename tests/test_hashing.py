from src.catalog.catalog import DataCatalog
from src.core.hashing import sha256_bytes
from src.persistence.artifacts import ArtifactStore


def test_sha256_is_consistent_across_components():
    payload = b"DataLens production test"

    expected = sha256_bytes(payload)

    assert DataCatalog.hash_bytes(payload) == expected
    assert ArtifactStore.hash_bytes(payload) == expected


def test_sha256_is_deterministic():
    payload = b"same dataset"

    assert sha256_bytes(payload) == sha256_bytes(payload)


def test_different_bytes_have_different_hashes():
    assert sha256_bytes(b"dataset-a") != sha256_bytes(b"dataset-b")
