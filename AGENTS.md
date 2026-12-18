# AGENTS.md

## What this repo is

The **`e1071`** R package (see `DESCRIPTION`, `Package: e1071`, v1.7-19) — CRAN package for latent class analysis, fuzzy clustering, SVMs, and misc stats. The compiled C/C++ core is a port of libsvm plus custom clustering/shortest-path routines, all linked through `src/init.c`.

There is **no `README.md`** in the repo; start from `DESCRIPTION`, `NAMESPACE`, and `inst/NEWS.Rd`.

## Build / test (standard R package)

No custom build, lint, or typecheck config exists in this repo. Use the standard R toolchain:

- Install from source: `R CMD INSTALL .`
- Full check: `R CMD build . && R CMD check e1071_1.7-19.tar.gz`
- Run the test script: it is **not testthat** — `tests/clustering.R` is a plain script, run with `Rscript tests/clustering.R`. It needs the package installed first.
- No `src/Makevars` / `Makevars.win` exists; the C/C++ builds with R's default flags.

## Architecture / where things live

- `R/` — R layer. `svm.R` is the stock e1071 SVM (`.C("R_svmtrain", ...)` via `init.c`), plus `predict.svm`, `write.svm`, `coef.svm`, and S3 methods (`print`/`summary`/`plot`/`coef.svm`). `tune.R` is hyperparameter tuning. Other files are unrelated clustering/stats functions (`cmeans`, `bclust`, `lca`, `gknn`, `naiveBayes`, `ica`, `stft`, ...).
- `src/` — compiled code, linked through `src/init.c`:
   - `Rsvm.c` + `svm.cpp`/`svm.h` — stock libsvm (C++). `svm.cpp` is the ported libsvm; the C entry glue (`R_svmtrain`, `R_svmpredict`, `R_svmwrite`) is in `Rsvm.c`.
   - `cmeans.c`, `cshell.c`, `floyd.c` — clustering / shortest-path.
   - `init.c` registers the C routines via `CEntries[]`: `cmeans`, `cshell`, `e1071_floyd`, `svmpredict`, `svmtrain`, `svmwrite`, `ufcl`. Any new C entry point must be added here (and to the matching `R/.R` call to `.C(...)`).
- `man/` — generated `.Rd` help; `inst/NEWS.Rd` — changelog; `vignettes/` — knitr/Rnw vignette sources; `inst/doc/` — built vignette outputs (`*.pdf`, `.R`; required for `R CMD INSTALL` to succeed, do not remove).

## Conventions / gotchas

- Package identity is `e1071` (DESCRIPTION), not the directory name `e1071-multicore`.
- `.gitignore` ignores `prompts.md` (and build artifacts) but **no longer ignores `AGENTS.md` or session notes** — `AGENTS.md` and `docs/sessions/*.md` are tracked and committed. `prompts.md` remains a near-empty scratch file.
- Documentation lives in `docs/`. Session notes and summaries go in `docs/sessions/`, named `session-YYYYMMDD-topics.md` (`YYYYMMDD` = session date, topics = underscore-separated main topics, e.g. `session-20260823-tune_mc_multicore.md`).
- Branches: `master`, `nightly` (current), `beta`.
   - `master` — development; the mainline.
   - `nightly` — nightly builds; tracks `origin/nightly`.
   - `beta` — beta releases; tracks `origin/beta`. Branched from `master` (was created from `master` tip `d2fe15e`); cut beta releases from here.
   - The old `parallel` branch was deleted (local and `origin`); its content was already merged into `master`.
- Versioning convention: `master` and `beta` use `A.A-AA` (no date suffix); `nightly` uses `A.A-AA-YYYYMMDD`, where `YYYYMMDD` is the date of the commit that sets/bumps the version (e.g. `1.7-19-20261212`). Refresh the date suffix whenever nightly's version is bumped. Current versions: `master` `1.7-19`, `beta` `1.7-19`, `nightly` `1.7-19-20261212`.
- `svm.default`/`predict.svm` support sparse input via `SparseM` (`matrix.csr`); `SparseM`/`Matrix` are `Suggests`, loaded on demand.
- Kernel names are passed as strings (`"radial"`, `"linear"`, `"polynomial"`, `"sigmoid"`) and mapped to int codes in `svm.R`; kernel/type int codes in the C code follow `svm.h`/`Rsvm.c`, not the README.
