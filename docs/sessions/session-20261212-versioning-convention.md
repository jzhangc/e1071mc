# Session 2026-12-12: Versioning convention and version bumps

## What changed

- Introduced a versioning convention (documented in `AGENTS.md`):
  - `master` and `beta`: `A.A-AA`, no date suffix.
  - `nightly`: `A.A-AA-YYYYMMDD`, where `YYYYMMDD` is the date of the
    commit that sets/bumps the version.
- Version bumps:
  - `master`: `1.7-18` -> `1.7-19`
  - `beta`: `1.7-18` -> `1.7-19`
  - `nightly`: `1.7-19` -> `1.7-19-20261212`
- `AGENTS.md` updated with the convention, the current per-branch
  versions, and refreshed stale `v1.7-17` references.

## Verification

- A test package with `Version: 1.7-19-20261211` builds and passes
  `R CMD check` on R 4.6.1, confirming the two-dash nightly format is
  accepted by the R toolchain.
- Post-push check: `git show <branch>:DESCRIPTION | grep Version` on
  each of the three branches.