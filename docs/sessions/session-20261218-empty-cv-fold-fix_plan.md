# Session 2026-12-18 — Plan: handle empty test folds in `.svm_mc_cross_validate` (group-aware path)

## Metadata

- **Date:** 2026-12-18
- **Repo / branch:** `e1071mc`, `nightly` (base `1c4542e`, version `1.7-19-20261212`)
- **Origin:** package follow-up item 3 from
  `git_nmt_commandline/docs/sessions/session-20261217-phase2_execution_summary.md`
  ("Package follow-ups (RBioFS / e1071mc)"), first recorded as D-12 in
  `git_nmt_commandline/docs/sessions/session-20261217-phase2_silent_correctness_fix_plan.md`
  §"Batch 2e execution".
- **Status:** IMPLEMENTED 2026-12-18 (uncommitted, pending user
  approval). See the execution addendum in §10.

## 1. Problem statement

`.svm_mc_cross_validate()` (R/svm_multicore.R:189) crashes when the
group-aware fold assignment leaves a **test fold empty**. The crash fires
whenever `sampleIds` is supplied (repeated-measures CV) and the unique-group
count is of the same order as `cross` — concretely, whenever the per-class
round-robin (`.svm_mc_group_folds_stratified`) misses a fold in *every* class,
or the regression random assignment (`n_groups < k`) leaves a fold empty.
Observed crash rate for the GC3-shaped design (15 groups, 3 classes × 5,
`cross = 8`): **34/100 trials** (matches the ~35% recorded in D-12).

## 2. Root cause (verified 2026-12-18, reproduced)

Three-link failure chain, all confirmed by direct reproduction on the
installed 1.7-19 build:

1. **Empty test fold.** `.svm_mc_assign_folds()` (R/e1071mc_cv_fold.R:54-125)
   assigns whole groups to folds. In classification the per-class
   round-robin samples `n_g %% k` folds at random per class
   (`.svm_mc_group_folds_stratified`, R/e1071mc_cv_fold.R:151-165); with
   5 groups/class and k=8, each class covers 5 of 8 folds at random, so
   P(a given fold is empty) ≈ 1 − (1 − C(7,5)/C(8,5))^3 ≈ 0.35 per trial.
   The regression branch has the same exposure when `n_groups < k`
   (`sample.int(k, n_groups, replace = TRUE)`, R/e1071mc_cv_fold.R:112).
   The existing `n_groups < k` warning (R/e1071mc_cv_fold.R:63-66) already
   says "Some folds will be empty in certain iterations" — but nothing
   downstream survives an empty fold. (The 2026-12-10 greedy coverage repair,
   commit `d0394d5`, fixed only the *regression greedy* path and only for
   `n_groups >= k`.)

2. **`predict.svm` dies on 0-row newdata.** `one.fold`
   (R/svm_multicore.R:244-272) computes `te <- which(fold.id == f)`
   (length 0), trains fine on `tr`, then calls
   `predict(m, xs[te, , drop = FALSE])`. Inside `predict.svm`
   (R/svm.R:413-416), `newdata` has no rownames, so
   `rowns <- 1:nrow(newdata)` evaluates `1:0` → `c(1L, 0L)` (length **2**),
   and line 500 `names(ret2) <- rowns` assigns 2 names to a length-0
   vector → `Error: 'names' attribute [2] must be the same length as the
   vector [0]`. (Verified: a standalone `predict.svm` call on a 0-row,
   5-column newdata throws exactly this.) This `1:nrow()` vs `seq_len()`
   slip is a latent upstream-e1071 bug independent of the CV path.

3. **Corrupted mclapply result.** With `n_cores > 1` the error happens
   inside an `mclapply` worker (R/svm_multicore.R:274-276). `mclapply`
   collects the failed worker's value as an atomic try-error object, and
   the aggregation `vapply(res, function (r) r$acc, numeric(1))`
   (R/svm_multicore.R:299) then throws the misleading downstream error
   `$ operator is invalid for atomic vectors` — the exact two-stage error
   pair recorded in D-12.

Even if link 2 were fixed, the per-fold statistics are undefined on an
empty fold: classification `acc = 100 * ok / length(te)` is `0/0 = NaN`
and regression `err / length(te)` likewise. The fix must therefore live
in `.svm_mc_cross_validate`, not only in `predict.svm`.

### Reproduction (used throughout this session)

```r
set.seed(42)
group_rows <- rep(1:15, each = 4)                    # 15 groups x 4 rows
x <- matrix(rnorm(60 * 5), ncol = 5)
cls <- rep(c("A", "B", "C"), each = 5)               # 5 groups per class
y <- factor(cls[group_rows])
sids <- as.character(group_rows)

fails <- 0
for (trial in 1:100) {
  r <- tryCatch({ suppressWarnings(e1071mc::svm_mc(
        x, y, cross = 8, n_cores = 2, sampleIds = sids, fitted = FALSE)); NULL },
      error = function(e) conditionMessage(e))
  if (!is.null(r)) fails <- fails + 1
}
cat(fails, "/100 failed\n")   # pre-fix on 1.7-19: 34/100; post-fix: 0/100
```

The raw (serial, `n_cores = 1`, `.svm_mc_cross_validate` called directly)
error is `'names' attribute [2] must be the same length as the vector [0]`;
the parallel error pair is as in link 3.

## 3. Scope

**In scope (required):**

- **S1** — Guard `.svm_mc_cross_validate` against empty test folds: detect
  them in the parent before dispatch, skip training/prediction for those
  folds, warn once, report the per-fold value as `NA`, keep the per-fold
  results vector aligned with fold ids (length `cross`), and leave the
  aggregate `total1`/`total2` mathematically unchanged (every non-empty
  fold's rows are still evaluated exactly once; `sum(ntest) == n`).
- **S2** — Commit a regression test script `tests/svm_mc_cv.R` (plain R,
  mirroring `tests/clustering.R`; the package has no testthat) covering the
  crash scenario, NA placement, aggregate honesty, serial/parallel parity,
  the regression `n_groups < k` case, and bit-identity of unaffected paths.
  (The 2026-08-23 session note already recommended committing SVM CV tests;
  the `d0394d5` fix shipped without one.)
- **S3** — Version/changelog per repo convention, following commit `d0394d5`
  as the template: `DESCRIPTION` Version bump, `inst/NEWS.Rd` entry,
  README version-log row. Nightly convention: `A.A-AA-YYYYMMDD` with
  YYYYMMDD = date of the version-setting commit → **`1.7-20-20261218`**
  (adjust date if the commit lands later; refresh the suffix then).
- **S4** — Doc touch-ups: `man/svm_mc.Rd` (`sampleIds` / `cross` sections:
  empty folds become `NA` + warning) and `man/tune.control.Rd` only if the
  same wording applies (tune() itself is out of scope, see below).

**Optional (user decision; default = defer, do NOT implement without approval):**

- **O1** — `predict.svm` 0-row hardening: `rowns <- 1:nrow(newdata)` →
  `seq_len(nrow(newdata))` (R/svm.R:416). One line; fixes a genuine latent
  upstream bug for *all* 0-row predict calls. Not required once S1 lands
  (this path no longer calls predict on 0 rows). If taken, it deserves its
  own commit and its own red/green evidence.
- **O2** — Classification coverage repair in `.svm_mc_group_folds_stratified`
  (mirror of the greedy repair in `d0394d5`): when `n_groups >= k`, move the
  least disruptive group from the most loaded fold into each empty fold.
  Only fires when a fold is actually empty → bit-identical when covered.
  Reduces NA-fold frequency (statistical quality: more folds contribute) but
  is not needed for safety once S1 lands. Any move changes a fold's class
  mix, so it needs the same 5000-draw adversarial validation the greedy
  repair got (session-20261210 record).

**Out of scope (record as separate follow-ups, do not touch):**

- **X1** — `tune()` / `tune_mc()` empty-fold behaviour: with an empty fold,
  `train.ind[[i]] <- perm.ind[-integer(0)]` keeps *all* rows for training and
  the validation slice `train.x[-train.ind[[i]], ]` is also all rows → the
  model is evaluated on its own training data (silent optimistic bias, not a
  crash). Different fix (skip/reassign in tune), different consumer
  contract. Record in NEWS-adjacent notes / NMT follow-ups, fix separately.
- **X2** — RBioFS-side consumer audit: after the package upgrade, verify
  `rbioClass_svm` / `group_aware_svm_cv` average `accuracies` (and per-fold
  AUC inputs) with `na.rm = TRUE`, and that GC3 stays green with `k` restored
  if desired. Lives in git_nmt_commandline, not here.

## 4. Fix design (S1)

Single site: `.svm_mc_cross_validate`, R/svm_multicore.R. Replace the
dispatch block (lines 274-278) and keep aggregation untouched:

```r
    # Group-aware / stratified assignment can leave a test fold empty
    # (per-class round-robin when a class has fewer groups than `cross`;
    # random group assignment when there are fewer groups than folds).
    # Detect them in the parent (deterministic warning, identical on the
    # serial and parallel paths), skip training/prediction for those folds,
    # and report NA per fold so the results vector stays aligned with fold
    # ids.  Every row still belongs to exactly one non-empty fold, so the
    # aggregates below are unchanged (sum of per-fold ntest == n).
    fold.tab <- tabulate(fold.id, nbins = cross)
    active   <- which(fold.tab > 0L)
    empty.f  <- which(fold.tab == 0L)
    if (length(empty.f) > 0L)
        warning("cross-validation fold(s) ",
                paste(empty.f, collapse = ", "),
                " are empty under the current fold assignment; reported as",
                " NA and excluded from the aggregate.", call. = FALSE)

    if (n_cores > 1L)
        res.active <- mclapply(active, one.fold,
                               mc.cores = n_cores, mc.set.seed = TRUE)
    else
        res.active <- lapply(active, one.fold)

    res <- vector("list", cross)
    res[active] <- res.active
```

Design notes / invariants to preserve:

- `res` has length `cross` with `NA`-valued entries at empty folds:
  `final.model$accuracies` (classification) and `final.model$MSE`
  (regression) keep fold-id alignment. Consumers that use `na.rm = TRUE`
  (the NMT repo already does, per Phase 2 batch 2d) aggregate correctly;
  consumers that don't will see `NA` — a loud, honest failure instead of a
  crash, which is the intended contract change (document in `man/svm_mc.Rd`).
- `one.fold` itself is NOT changed: with empty folds skipped, `te` is never
  empty inside it. (Do not add a second guard there; one mechanism, one
  place.)
- `total1` / `total2` math is untouched: rows of "empty" folds don't exist,
  all n rows are covered by non-empty folds; `total1 = 100 * total.correct / n`
  and the regression sums stay exact.
- Serial/parallel parity: `mclapply` is seeded per worker
  (`mc.set.seed = TRUE`); fold models are deterministic given data, and
  skipping empty folds does not perturb the RNG stream consumed by any
  non-empty fold's training. Parity test is in S2.
- `active` is never empty (k ≥ 2 and every row has a fold id ⇒ at least one
  non-empty fold), so `mclapply`/`lapply` always see ≥ 1 element.
- The pre-existing `cross > n` stop and the `n_groups < k` warning in
  `.svm_mc_assign_folds` are kept as-is (the former guards a real error;
  the latter now accurately describes benign behaviour).

## 5. Test plan (S2)

New file `tests/svm_mc_cv.R`, plain-R script runnable via
`Rscript tests/svm_mc_cv.R` after `R CMD INSTALL .` (same contract as
`tests/clustering.R`). It must exit non-zero on any failure and print a
per-check PASS/FAIL line. Checks:

1. **Crash scenario red→green.** The §2 reproduction (fixed seeds, 15
   groups × 3 classes × 4 rows, k=8, `n_cores = 2`): pre-fix fails ≥ 1/40
   trials (record the rate on the pre-fix tree); post-fix 0 failures over
   40 trials, and a warning matching `fold.*empty` is issued when a fold is
   empty (`tryCatch(..., warning = ...)`).
2. **NA placement + aggregate honesty.** For a seeded trial that produces an
   empty fold: `length(m$accuracies) == cross`; `NA` exactly at the empty
   fold ids (recompute via `.svm_mc_assign_folds` with the same seed);
   `sum(!is.na(...))`-weighted recomputation of `tot.accuracy` from a manual
   per-fold loop equals `m$tot.accuracy`; same for one regression case
   (`eps-regression`, `n_groups < k`, e.g. 5 groups, k=8: no error, NA per
   empty fold, `tot.MSE` equals the manual non-empty-fold computation with
   the `crossprod(scaled:scale)` factor).
3. **Bit-identity of unaffected paths.** On the pre-fix tree, capture
   `accuracies`/`tot.accuracy`/`MSE`/`tot.MSE` (fixed seeds) for: (a) no
   `sampleIds`, `stratify = FALSE` (legacy contiguous); (b) `stratify = TRUE`
   on balanced y; (c) group-aware with 30 groups × k=8 (the GC3-repaired
   regime, 0/1000 empty folds); (d) group-aware classification 2 classes
   where no fold goes empty. Save as RDS; post-fix run must be
   `identical()` on all four. Protocol: `git worktree add` of the pre-fix
   commit, install to a temp lib (or stash round-trip, as Phase 2 did), run
   the capture script, compare.
4. **Serial/parallel parity.** Same seed, same data incl. an empty-fold
   scenario: `svm_mc(..., n_cores = 1)` and `n_cores = 2` give identical
   `accuracies` (NA positions included) — note `n_cores = 1` skips the CV
   branch in `svm_mc.default`, so compare `.svm_mc_cross_validate` called
   directly with `n_cores = 1` vs the `n_cores = 2` path (as repro3 did).
5. **Smoke.** Existing `tests/clustering.R` still passes (untouched area,
   regression guard only).

Red-baseline recording: run checks 1-3 on the pre-fix worktree first and
paste the observed failure/rate into this session doc's execution addendum
(the Phase 2 stash-round-trip pattern).

## 6. Versioning / changelog / docs (S3, S4)

Follow `d0394d5` exactly:

- `DESCRIPTION`: `Version: 1.7-19-20261212` → `1.7-20-20261218` (nightly
  convention `A.A-AA-YYYYMMDD`, date = version-setting commit date).
- `inst/NEWS.Rd`: new top section `Changes in version 1.7-20`, BUG FIX
  entry: group-aware CV (`sampleIds`) could leave a test fold empty when the
  unique-group count is of the same order as `cross` (per-class round-robin,
  or regression random assignment with fewer groups than folds);
  `.svm_mc_cross_validate()` now detects empty folds in the parent, warns,
  skips them and reports `NA` per fold (aggregate accuracy/MSE unchanged);
  previously this crashed with `'names' attribute [2] must be the same
  length as the vector [0]` from `predict.svm` (0-row newdata) and surfaced
  as `$ operator is invalid for atomic vectors` under `mclapply`. Found via
  the git_nmt_commandline Phase 2 canary GC3 / D-12.
- `README.md`: version-log table row above the 1.7-19 row, same content
  condensed; mark "Current version" accordingly (the 1.7-19 row loses that
  marker).
- `man/svm_mc.Rd`: in the `sampleIds` / `cross` item(s) and/or Details,
  document the empty-fold contract (warning + `NA` in `accuracies`/`MSE`;
  use `na.rm = TRUE` when averaging).
- Commit message template:

  ```
  1.7-20: handle empty CV folds in .svm_mc_cross_validate (group-aware path)

  With sampleIds, the group-aware fold assignment can leave a test fold
  empty (per-class round-robin when a class has fewer groups than cross;
  random regression assignment when groups < cross). one.fold then called
  predict.svm on a 0-row newdata, which throws "'names' attribute [2]
  must be the same length as the vector [0]" (rowns <- 1:nrow(newdata)
  gives c(1, 0)); under mclapply this surfaced as
  "$ operator is invalid for atomic vectors". Empty folds are now detected
  in the parent before dispatch, warned about once, skipped, and reported
  as NA per fold; aggregates are unchanged. Adds tests/svm_mc_cv.R.
  ```

## 7. Acceptance gates

1. §2 reproduction: 0 failures / 40 trials post-fix (pre-fix rate recorded,
   expected ≈ 35%).
2. `tests/svm_mc_cv.R` all checks PASS; `tests/clustering.R` PASS.
3. Bit-identity: checks 3(a)-(d) `identical()` to the pre-fix worktree
   baselines.
4. `R CMD INSTALL .` clean (no new dependencies, no NAMESPACE change —
   everything stays internal).
5. Version convention honoured: `DESCRIPTION` suffix = commit date; README
   "Current version" moved to the new row; NEWS.Rd top section matches.
6. Session addendum appended to this doc: red baselines, gate results,
   deviations (D-numbering continues from this repo's own records; the
   NMT D-series is not reused here).

## 8. Downstream notes (record, act in git_nmt_commandline)

- After this lands and RBioFS's vendored/installed e1071mc is upgraded:
  re-run the NMT canary suite. GC3 may then be restored toward its original
  15-groups × k=8 design (D-12 chose 30 groups as a data-only repair); that
  is a separate, user-approved change.
- Audit `rbioClass_svm` / `group_aware_svm_cv` for `na.rm = TRUE` on
  `accuracies` averaging (X2).
- Update follow-up item 3 in
  `git_nmt_commandline/docs/sessions/session-20261217-phase2_execution_summary.md`
  to RESOLVED with the new version tag once the fix is released.

## 9. Implementation prompt (self-contained)

> **Task:** Fix the empty-test-fold crash in `.svm_mc_cross_validate` in the
> e1071mc R package (repo `/Users/jingzhang/Documents/git_repo/e1071mc`,
> branch `nightly`), per the plan in
> `docs/sessions/session-20261218-empty-cv-fold-fix_plan.md`. Implement
> steps S1-S4 only. Do NOT implement optional steps O1/O2 or out-of-scope
> X1/X2. Do not commit until the user approves.
>
> **Context you must read first:**
> - The plan doc above (root cause §2, design §4, tests §5, changelog §6,
>   gates §7). Do not re-derive; verify, then implement.
> - `R/svm_multicore.R` lines 189-304 (`.svm_mc_cross_validate`, `one.fold`,
>   dispatch, aggregation) and `R/e1071mc_cv_fold.R` (fold assignment).
> - Precedent commit `d0394d5` (1.7-19 greedy coverage repair): same
>   problem family, same changelog/version conventions.
>
> **Root cause (already verified, reproduced at 34/100 trials):** the
> group-aware assignment can leave a test fold empty; `one.fold` then calls
> `predict.svm` on a 0-row matrix, which dies at `names(ret2) <- rowns`
> because `rowns <- 1:nrow(newdata)` evaluates `1:0` → `c(1, 0)`; under
> `mclapply` the failure corrupts the results list and aggregation throws
> `$ operator is invalid for atomic vectors`.
>
> **Required changes:**
> 1. In `.svm_mc_cross_validate` (R/svm_multicore.R), replace the dispatch
>    block (`if (n_cores > 1L) res <- mclapply(seq_len(cross), ...)` /
>    `else res <- lapply(...)`) with the parent-side empty-fold detection +
>    skip + one warning + NA splice shown in plan §4 verbatim in structure:
>    `tabulate(fold.id, nbins = cross)` → `active` / `empty.f`, warning
>    listing empty fold ids, dispatch over `active` only, splice into
>    `res <- vector("list", cross)`. Leave `one.fold` and all aggregation
>    code untouched. Keep the file's existing indentation/style.
> 2. Create `tests/svm_mc_cv.R` implementing checks 1-5 of plan §5 as a
>    plain-R script (PASS/FAIL per check, non-zero exit on failure,
>    `library(e1071mc)`; use `e1071mc:::` for internals). For check 3,
>    first create a pre-fix baseline with
>    `git worktree add /tmp/e1071mc-prefix HEAD`, `R CMD INSTALL` it into a
>    temp lib, and capture the RDS fixtures; store fixtures under
>    `tests/` only if small and stable, otherwise recompute inline from
>    fixed seeds (prefer inline: same seed ⇒ same folds ⇒ same numbers on
>    both trees, and unaffected paths are RNG-free or parent-seeded).
> 3. Changelog/version per plan §6: `DESCRIPTION` →
>    `Version: 1.7-20-YYYYMMDD` (YYYYMMDD = today at commit time),
>    `inst/NEWS.Rd` top section, README version-log row + move the
>    "Current version" marker, `man/svm_mc.Rd` empty-fold contract note.
>
> **Verification (all must pass before proposing completion):**
> - Pre-fix red: run the §2 reproduction script and `tests/svm_mc_cv.R`
>   check 1 against the pre-fix worktree install; record the observed
>   failure rate (expect ~35%) in the session addendum.
> - Post-fix green: reproduction 0/40; `Rscript tests/svm_mc_cv.R` all
>   PASS; `Rscript tests/clustering.R` PASS; bit-identity checks
>   `identical()`.
> - Append an execution addendum (red baselines, gate results, any
>   deviations) to
>   `docs/sessions/session-20261218-empty-cv-fold-fix_plan.md`.
>
> **Constraints:** minimal diff (one dispatch block + new test file +
> changelog/docs); no changes to `predict.svm`, `.svm_mc_assign_folds`,
> `one.fold`, or the aggregation math; no new dependencies; no NAMESPACE
> changes; do not push; do not touch git_nmt_commandline.
## 10. Execution addendum (2026-12-18)

### 10.1 Plan verification

All code references in the plan were verified against the tree at
`1c4542e` before implementation and found accurate: dispatch block
(`R/svm_multicore.R:274-278`), `one.fold` (244-272), `predict.svm`
`rowns <- 1:nrow(newdata)` + `names(ret2) <- rowns` (`R/svm.R`),
`.svm_mc_group_folds_stratified` / random regression assignment
(`R/e1071mc_cv_fold.R`), and the `d0394d5` changelog/version precedent.

### 10.2 Deviations

- **D-1 (plan bug, fixed during implementation).** The §4 snippet
  `res <- vector("list", cross); res[active] <- res.active` leaves `NULL`
  in the empty-fold slots, and the aggregation the plan explicitly keeps
  untouched (`vapply(res, function (r) r$acc, numeric(1))`) then fails
  with `values must be length 1, but FUN(X[[2]]) result is length 0`
  (verified empirically). Implementation therefore fills empty slots
  with aggregate-compatible NA placeholders matching `one.fold`'s return
  shape: classification `list(acc = NA_real_, correct = 0L, ntest = 0L)`,
  regression `list(mse = NA_real_, ntest = 0L, sumv = 0, sumy = 0,
  sumvv = 0, sumyy = 0, sumvy = 0, total_error = 0)`. Zero-valued sums
  leave `total1`/`total2` mathematically unchanged; `acc`/`mse` yield the
  intended per-fold `NA`.
- **D-2 (test-harness lesson, encoded in `tests/svm_mc_cv.R`).** R's
  `suppressWarnings()` muffles at the innermost frame
  (`tryInvokeRestart("muffleWarning")`), so a `withCallingHandlers`
  warning handler wrapped *outside* it never fires. Check 1 nests the
  handler inside `suppressWarnings`.
- **O1/O2/X1/X2** remain untouched, as specified. In particular the
  latent `predict.svm` `1:nrow()` bug (O1) is still present.

### 10.3 Red baselines (pre-fix, worktree of `1c4542e`, isolated lib)

- Parallel (`n_cores = 2`, §2 reproduction, 100 trials): **34/100
  failed**, every failure `"$ operator is invalid for atomic vectors"`.
- Serial (`.svm_mc_cross_validate` directly, `n_cores = 1`, 100 trials):
  **34/100 failed**, first error
  `'names' attribute [2] must be the same length as the vector [0]`.

### 10.4 Gate results (post-fix)

1. §2 reproduction: **0/100** parallel and **0/100** serial failures;
   `tests/svm_mc_cv.R` check 1: 0/40 with the empty-fold warning
   observed (10/40 trials hit an empty fold at seed 42).
2. `Rscript tests/svm_mc_cv.R`: **17/17 PASS** (crash scenario, NA
   placement + aggregate honesty for classification and regression,
   serial/parallel parity). `Rscript tests/clustering.R`: PASS
   (exit 0).
3. Bit-identity: scenarios 3(a)-(d) plus an `svm_mc()` end-to-end
   capture are `identical()` to pre-fix-worktree baselines (compared via
   `E1071MC_BASELINE_DIR`; fixtures not shipped, baselines live in the
   session temp dir).
4. `R CMD INSTALL .` clean; no new dependencies; NAMESPACE unchanged.
5. Version `1.7-20-20261218` in DESCRIPTION; NEWS.Rd top section
   `Changes in version 1.7-20`; README version-log row added with the
   "Current version" marker moved off 1.7-19; `man/svm_mc.Rd`
   `sampleIds` item documents the empty-fold contract.
6. E2E contract demo (seed 1, fold 3 empty): `accuracies` has `NA`
   exactly at fold 3, `tot.accuracy = 40` equals the exact
   non-empty-fold aggregate (2400/60), warning text
   `"cross-validation fold(s) 3 are empty ..."`, reruns identical.

### 10.5 Environment notes (no repo changes for these)

- R's Makeconf pins Homebrew clang 23.1.7
  (`CC/CXX = $(LLVM_LOC)/bin/clang* -fopenmp`), which fails to compile
  `svm.cpp` against the current macOS SDK (`FP_NAN` undeclared in
  `<math.h>` via libc++ headers). Apple clang (`/usr/bin/clang++`)
  compiles the same source cleanly. Worked around for the verification
  installs with a throwaway `R_USER` holding a `.R/Makevars` that sets
  `CC`/`CXX` to the Apple toolchain. The repo's tracked `src/Makevars`
  (contrary to AGENTS.md's earlier claim that none exists) only sets
  `PKG_C*FLAGS` and was left untouched. A permanent fix would be
  updating R's Makeconf or the SDK; out of scope here.
- **`inst/doc` restored (user request, mid-session).** Commit `59ce655`
  moved the built vignette outputs from `inst/doc/` to `docs/`, after
  which every fresh `R CMD INSTALL` failed at "installing vignettes"
  (`cannot open file .../doc/index.html`). The five files
  (`svmdoc.R/.Rnw/.pdf`, `svminternals.Rnw/.pdf`) were moved back to
  `inst/doc/` with `git mv`; `docs/sessions/` behaviour is unchanged;
  the AGENTS.md vignette bullet was updated. `R CMD INSTALL --no-docs .`
  now succeeds with `vignettes/` in place and no workarounds.

### 10.6 State

Changes are staged in the working tree, **not committed** (per plan
§9: commit only after user approval). Files: `R/svm_multicore.R`
(S1), `tests/svm_mc_cv.R` (S2, new), `DESCRIPTION` / `inst/NEWS.Rd` /
`README.md` / `man/svm_mc.Rd` (S3/S4), `AGENTS.md` + `inst/doc/*`
(vignette-install fix). Suggested commit message: the §6 template,
extended with a note on the D-1 placeholder and the `inst/doc`
restoration (or split into two commits: fix + packaging).
