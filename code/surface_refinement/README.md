# Surface refinement and evaluation

This package contains the unified 18-scene surface reconstruction, independent geometric metrics, paper-table rendering and structural checks. All data paths are explicit CLI arguments so the code can be run from a new checkout.

Compile the exact FPS helper with C++17 and then run `complete.py`, `evaluate_suite.py` and `check_details.py` with the frozen input, previous-result, anchor, release and reference directories from the experiment archive.
