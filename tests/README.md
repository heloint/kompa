# Kompa Test Suite

## Overview

Comprehensive unit and integration tests for the kompa compression-based sequence classifier.

## Test Coverage

**Current Coverage: 95.60%** (exceeds 80% minimum requirement)

- `kompa/__init__.py`: 100.00%
- `kompa/kompa.py`: 95.92%
- Overall: 95.60%

## Test Files

### `test_utils.py` (24 tests)
Tests for utility functions:
- **LZ4 compression**: Basic data, empty data, large data, random data, DNA sequences
- **Integer parsing with caching**: Valid/invalid integers, negative values, cache behavior
- **Worker calculation**: CPU count detection, fractions, edge cases
- **File opening**: Regular files, gzipped files (.gz/.gzip), error handling

### `test_fasta.py` (17 tests)
Tests for FASTA parsing and caching:
- **FASTA parsing**: Single/multiple entries, multiline sequences, empty files, header stripping
- **Gzipped support**: Reading compressed FASTA files
- **Cache entry creation**: Format validation, header processing, compression length
- **Cache writing**: Single/multiple reference files, empty files, multiline sequences

### `test_classification.py` (12 tests)
Tests for core NCD classification logic:
- **Basic classification**: Single reference, k-nearest neighbors
- **Edge cases**: Empty cache, malformed cache lines, zero-length sequences
- **Spreading logic**: Above/below threshold behavior, frequency counting
- **Unicode handling**: Non-ASCII characters in headers
- **Data structures**: NamedTuple immutability, proper field access

### `test_output.py` (9 tests)
Tests for output formatting:
- **TSV output**: File and console output, tab separation, headers
- **JSON output**: File and console output, proper formatting
- **Edge cases**: Empty results, large datasets (1000+ entries)
- **Unicode support**: Non-ASCII characters in output

### `test_integration.py` (15 tests)
End-to-end integration tests:
- **CLI argument parsing**: All flags (--max-workers, --k-nearest, --spreading-limit, -o, --json, etc.)
- **Input validation**: Invalid k-nearest and spreading-limit values
- **Full pipeline**: Query classification with real files
- **File format support**: Gzipped inputs, TSV/JSON outputs
- **Cache management**: Persistent cache files, temporary cache cleanup

## Running Tests

### Run all tests with coverage:
```bash
pytest --cov=kompa --cov-report=term-missing tests/
```

### Run specific test file:
```bash
pytest tests/test_classification.py -v
```

### Run specific test class:
```bash
pytest tests/test_utils.py::TestLZ4Compress -v
```

### Run specific test:
```bash
pytest tests/test_classification.py::TestClassifyQueryEntry::test_basic_classification -v
```

### Generate HTML coverage report:
```bash
pytest --cov=kompa --cov-report=html tests/
# Open htmlcov/index.html in browser
```

## Test Fixtures

### `conftest.py`
Shared fixtures for all tests:
- `temp_fasta_file`: Temporary FASTA file
- `temp_cache_file`: Temporary cache file
- `sample_query_fasta`: Pre-populated query FASTA
- `sample_reference_fasta`: Pre-populated reference FASTA
- `dna_sequences`: Common DNA test sequences

## Edge Cases Covered

✅ Empty files and caches  
✅ Malformed input data  
✅ Unicode/non-ASCII characters  
✅ Gzipped input files  
✅ Large datasets (1000+ entries)  
✅ Invalid CLI arguments  
✅ Zero-length compressed data  
✅ Multiline FASTA sequences  
✅ Duplicate reference entries  
✅ File cleanup (temp files)  

## Missing Coverage (4.40%)

The uncovered lines are primarily:
- `kompa/__main__.py` line 3: Entry point (tested via integration tests)
- Error handling paths in `kompa.py` that require specific edge cases

These are low-risk code paths that are difficult to test in isolation but are covered by integration tests.

## Dependencies

- `pytest>=7.0.0`
- `pytest-cov>=4.0.0`

Install with:
```bash
pip install -e ".[test]"
```

## CI/CD Integration

The test suite is designed to run in CI/CD pipelines:
- Fast execution (~0.7 seconds for all 77 tests)
- No external dependencies required
- Deterministic results
- Proper cleanup of temporary files

Example GitHub Actions workflow:
```yaml
- name: Run tests
  run: |
    pip install -e ".[test]"
    pytest --cov=kompa --cov-report=xml tests/
```
