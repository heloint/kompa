"""
Pytest configuration and shared fixtures for kompa tests.
"""

import os
import tempfile

import pytest


@pytest.fixture
def temp_fasta_file():
    """Create a temporary FASTA file for testing."""
    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".fasta") as f:
        temp_file = f.name

    yield temp_file

    # Cleanup
    if os.path.exists(temp_file):
        os.unlink(temp_file)


@pytest.fixture
def temp_cache_file():
    """Create a temporary cache file for testing."""
    with tempfile.NamedTemporaryFile(mode="wb", delete=False, suffix=".cache") as f:
        temp_file = f.name

    yield temp_file

    # Cleanup
    if os.path.exists(temp_file):
        os.unlink(temp_file)


@pytest.fixture
def sample_query_fasta(temp_fasta_file):
    """Create a sample query FASTA file with test data."""
    with open(temp_fasta_file, "w") as f:
        f.write(">query1\n")
        f.write("ATCGATCGATCG\n")
        f.write(">query2\n")
        f.write("GCTAGCTAGCTA\n")

    return temp_fasta_file


@pytest.fixture
def sample_reference_fasta(temp_fasta_file):
    """Create a sample reference FASTA file with test data."""
    with open(temp_fasta_file, "w") as f:
        f.write(">ref1\n")
        f.write("ATCGATCGATCG\n")
        f.write(">ref2\n")
        f.write("GCTAGCTAGCTA\n")
        f.write(">ref3\n")
        f.write("TTAATTAATTAA\n")

    return temp_fasta_file


@pytest.fixture
def dna_sequences():
    """Provide common DNA sequences for testing."""
    return {
        "simple": b"ATCG",
        "repetitive": b"ATCGATCGATCG",
        "long": b"ATCGATCGATCG" * 100,
        "mixed": b"ATCGGCTATAGCTAGCTGATCGATCG",
    }
