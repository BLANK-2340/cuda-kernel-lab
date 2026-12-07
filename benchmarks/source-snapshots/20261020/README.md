# Historical CPU benchmark source context

These five original task-owned files are copied byte-for-byte from the pre-fix
repository tree 20c662c836372ac2257776551d16a99d9ea1680b, commit
ce9974174983087641d3f814eab139d451f9101f. Their bytes match ALL four input
SHA-256 values plus the collector SHA-256 recorded in the unchanged
`benchmarks/cpu-suite-20261020.json` report. No timing, timestamp, executable
hash, source hash or process result in that artifact has been rewritten.

The independent suite validator's explicit default SOURCE_ROOT is this folder.
It still rejects missing/altered snapshot files and recomputes all report
aggregates. It does NOT validate current headers as the historical measured
code, authenticate an old executable/host, or claim any new performance result.
The maintained headers and tests are built separately from `include/`.

The old zero-output debug-loop issue remains in this archival context by design.
Do not substitute these headers for current development or interpret the report
as measurements of the corrected code. No CUDA/device measurement is included.
