# Contributing to AKL Context Engine

Thank you for contributing! This project prioritizes **zero runtime dependencies**, **cross-platform portability (Linux/macOS/Windows)**, and **formal correctness**.

## Guidelines
1. Keep core runtime (`src/akl_engine/`) 100% Python 3.10+ stdlib—optional integrations (Tree-sitter, LibCST, LSP servers) must degrade gracefully when absent.
2. Never add OS-specific shell commands or hardcoded local paths.
3. Any new subengine verb or AKL syntax rule must include a corresponding property/theorem in `tests/test_formal_suite.py` and an entry in `INVARIANTS.md`.

## Verification Before Opening a PR
```bash
python -m unittest discover -s tests -v
```
All 16 formal properties (`P1`–`P5`, `S1`–`S11`) must pass cleanly.
