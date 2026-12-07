# Empty-output CPU fix and evidence preservation

## December 7, 2026 continuation

Read current files, local WIP, instructions, recent remote commits and open PRs
(none). Remote main still ce9974174983087641d3f814eab139d451f9101f. Resolved
the evidence-blocking design without modifying the October artifact or any
measurement/hash recorded inside it: five original source files now live under
benchmarks/source-snapshots/20261020, byte-for-byte matching all input/collector
hashes. The canonical historical validator explicitly defaults to this context,
not maintained headers. Existing schema, numerical, process and aggregate checks
remain. Six artifact-test groups include explicit context separation and failure
after altering each of the five archived sources. No authenticity claim.

Update only the manifest's validator hash and the receipt's manifest/verifier
hashes plus debug inventory. New unoptimized matmul/preallocated runs have ten
second limits in the clean verifier; CTest has matching limits. Current headers
retain all validation before the empty-output return, including alias rejection.
No original root README, CUDA source, historical artifact bytes or timings changed.
Snapshot code is archival, not a substitute for corrected maintained headers.

Before publishing: all CPU tests, independent artifact/manifest/receipt validators,
debug/release/sanitizers, full clean committed archive and final diff must pass.
Local CMake availability must be reported separately from CI. No new persisted
benchmark study or GPU validation is claimed. Actual publication/CI acceptance
will be recorded in automation continuity. After this bounded fix, rotate away
from auxiliary evidence expansion and maintain another real project milestone.

## Historical December 5 local-only checkpoint

Base remote main ce9974174983087641d3f814eab139d451f9101f, tree
20c662c836372ac2257776551d16a99d9ea1680b. No open PRs. Read current
instructions, source, tests, recent commits and continuity before this extension.
Root README and all pre-delegation files remain unchanged.

Valid Mx0 times 0x0 matrices have zero input/output storage even for
M=SIZE_MAX. Both allocating and preallocated APIs nevertheless traverse all M
outer-loop iterations. Independent strict GCC14.2 -O0 repros timed out after one
second (exit124) for each API. The same -O2 repros return output_size=0, so this
is an observed debug-build edge case, not an all-build hang or timing benchmark.

Pending implementation returns immediately for zero output size AFTER existing
dimension/storage checks, and AFTER preallocated alias rejection. Added maximum
dimension regression calls to the two existing test executables. No finite-input
algorithm, CUDA source, recorded measurement or tolerance changed.

Targeted strict debug/release tests and sanitizer checks must pass. This is NOT
ready to publish: the historical CPU artifact validator binds the original
header hashes to current files. Do not rewrite its old hashes to imply old
measurements used this fix, and do not silently weaken its provenance checks.
Preserve the historical source/evidence context explicitly or produce a separate
truthfully measured current artifact with an honest migration before publication.
Record actual tests and local branch/commit in automation continuity. No public
commit or PR is claimed here, and no CUDA compile/device validation is implied.

Actual local checks: both modified test executables pass strict GCC14.2 -O0
under five-second process limits; all five existing C++ executables pass strict
-O2 -DNDEBUG; both modified executables pass ASAN+UBSAN with leak detection
disabled. LeakSanitizer is unavailable under the known process-inspection
restriction. Final diff/check passed. The unchanged artifact validator FAILS as
expected with source hash mismatch for preallocated.hpp. This required evidence
check prevents publication; no CI or clean-archive full pass is claimed.

November remains 4/5 bounded complete with Dec1 deadline missed. Actual free
CUDA compile, numerical device checks, sanitizers and measurements are pending.
December conformal showcase was accepted Dec1; stale-output fix verified Dec4.
No extra December repository. Next finish this evidence-preserving migration,
then full clean-archive checks and one publication only when all checks pass.
