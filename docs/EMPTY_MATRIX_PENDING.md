# Empty-output CPU fix and evidence preservation

## December 29, 2026: matrix reference cancellation

Read current main b4d91a56ca58512b11f78db200225ca001be202b, exact tree
b9ce24ef20759c54871ecaea3f4bede779ef4322, current task-owned source/docs,
recent commits and open PRs (none). Today's earlier anomaly UI check published
nothing; actual accessible authorized repository count at start is 0/2.

Separate failing-before-fix regressions reproduced loss of a representable unit
dot-product residual in BOTH allocating and preallocated matrix APIs. Their
loops still used ordinary double sums, unlike the already repaired reduction.
Apply the same attributed Neumaier-style compensation per output dot product,
without changing shape/alias guards or caller-owned allocation behavior.
Tests cover 24 permutations with signed normal/subnormal residuals, multiple
columns/rows, special values, inputs unchanged and zero allocations. This
repairs a CPU oracle, not CUDA code. No all-input accuracy guarantee or speedup.

Original root README, CUDA source, reduction implementation, historical October
artifact/source snapshot and other saved evidence are preserved byte-for-byte.
Current CPU benchmark semantics change, but no fresh measured study is claimed.
Require all strict/debug tests, complete clean-archive showcase verifier,
artifact validators, ASan/UBSan (leaks disabled), final diff and exact published
tree verification; observe CI separately. CMake is unavailable locally.

December monthly scope is complete. November remains 4/5 after the missed Dec1
deadline: real compatible free CUDA compile/device numerical validation,
memcheck/racecheck/synccheck and only then timings remain pending. No toolkit or
device surfaced here. January project remains planning only until Jan1, with
independent registration scorer/oracle, study and public demo next. Do not
repeat completed audits or add auxiliary work to force a publication quota.

## December 17, 2026 continuation: reduction cancellation

Started from public main `c1ac176ffa82549426bc5713975de9cbe6193418` with no
open PRs. The prior empty-output fix and archival provenance checks were
already in place. Leave those paths, the original README, CUDA source, and
recorded evidence untouched.

The CPU reference lost the unit residual in `[FLT_MAX, 1, -FLT_MAX]`.
The new regression failed against the old header. Preserve per-addition
rounding corrections in the maintained CPU reference, not the archival
source snapshot. The optimized and unoptimized strict reduction builds pass
19 existing dyadic sizes, 24 exact cancellation permutations (including
signed subnormal residuals), grouped cancellation, input preservation,
repeatability and existing/expanded non-finite checks. This is not exact
summation for all floats or evidence of GPU correctness or performance.

The clean committed showcase verifier and fresh remote-head checks are
publication gates. CUDA compilation, device checks and GPU measurements remain
pending compatible free hardware. No new benchmark evidence was recorded.
Next, verify this publication's CI and rotate to an outstanding requirement
instead of repeating the reduction audit.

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
