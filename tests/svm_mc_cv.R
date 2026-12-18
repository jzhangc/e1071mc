# tests/svm_mc_cv.R
#
# Regression tests for the group-aware cross-validation path of
# .svm_mc_cross_validate(), added with the 1.7-20 empty-fold fix.
#
# Plain R script, same contract as tests/clustering.R: run after
# `R CMD INSTALL .` via `Rscript tests/svm_mc_cv.R`.  Prints one
# PASS/FAIL line per check and exits non-zero if any check fails.
#
# Checks (see docs/sessions/session-20261218-empty-cv-fold-fix_plan.md S5):
#  1. crash scenario red->green (15 groups x 3 classes, cross = 8, sampleIds)
#  2. NA placement + aggregate honesty (classification and regression)
#  3. bit-identity of unaffected paths (recomputed inline from fixed seeds)
#  4. serial/parallel parity incl. the empty-fold scenario

library(e1071mc)

FAILS <- 0L
check <- function(name, ok) {
    cat(if (isTRUE(ok)) "PASS" else "FAIL", ":", name, "\n")
    if (!isTRUE(ok)) FAILS <<- FAILS + 1L
}

# Shared CV argument list for direct .svm_mc_cross_validate() calls.
cv.args <- list(
    scale = TRUE, kernel = "radial", degree = 3, gamma = 0.25, coef0 = 0,
    cost = 1, nu = 0.5, class.weights = NULL, cachesize = 40,
    tolerance = 0.001, epsilon = 0.1, shrinking = TRUE,
    probability = FALSE, na.action = stats::na.omit)

run.cv <- function(x, y, type.res, seed, n_cores = 2L, cross = 8L, ...) {
    set.seed(seed)
    do.call(e1071mc:::.svm_mc_cross_validate,
            c(list(x = x, y = y, type.res = type.res,
                   n_cores = n_cores, cross = cross),
              cv.args, list(...)))
}

## ---- Check 1: crash scenario red -> green --------------------------------
# The 2026-12-18 plan's section 2 reproduction: 15 groups x 3 classes x
# 4 rows, cross = 8.  Pre-fix this failed on ~35% of trials with
# "'names' attribute [2] must be the same length as the vector [0]"
# (serial) / "$ operator is invalid for atomic vectors" (mclapply).
set.seed(42)
group_rows <- rep(1:15, each = 4)
x1  <- matrix(rnorm(60 * 5), ncol = 5)
cls <- rep(c("A", "B", "C"), each = 5)
y1  <- factor(cls[group_rows])
sids <- as.character(group_rows)

fails <- 0L
warned <- FALSE
for (trial in 1:40) {
    # NOTE: the withCallingHandlers must sit INSIDE suppressWarnings: R's
    # suppressWarnings muffles the warning at the innermost frame, so a
    # handler outside it never sees the condition.
    r <- tryCatch({
        suppressWarnings(
            withCallingHandlers(
                svm_mc(x1, y1, cross = 8, n_cores = 2,
                       sampleIds = sids, fitted = FALSE),
                warning = function(w) {
                    if (grepl("fold.*empty", conditionMessage(w)))
                        warned <<- TRUE
                    invokeRestart("muffleWarning")
                }))
        NULL
    }, error = function(e) conditionMessage(e))
    if (!is.null(r)) fails <- fails + 1L
}
# The scenario is stochastic per parent RNG state, but with the fixed seed
# sequence above at least one empty fold must occur across 40 trials;
# require the warning to have fired at least once so the green path is
# actually exercised.
check("1a crash scenario: 0/40 failures", fails == 0L)
check("1b crash scenario: empty-fold warning observed", warned)

## ---- Check 2: NA placement + aggregate honesty ----------------------------
# (i) classification, seed chosen so the per-class round-robin leaves
#     folds empty; NA must sit exactly at the empty fold ids and
#     tot.accuracy must equal the manual non-empty-fold computation.
seed.f <- 1L   # verified to leave fold 3 empty (tab = 12 8 0 4 8 12 8 8)
set.seed(seed.f)
folds.f <- e1071mc:::.svm_mc_assign_folds(
    60, 8, y = y1, sampleIds = sids, regression = FALSE)
tab.f <- tabulate(folds.f, nbins = 8)
if (any(tab.f == 0L)) {
    set.seed(seed.f)
    m.f <- suppressWarnings(run.cv(x1, y1, "C-classification", seed.f,
                                   sampleIds = sids))
    # manual per-fold loop mirroring one.fold: global preprocessing, then
    # per-fold training on the already-scaled rows with scale = FALSE.
    pp.f <- e1071mc:::.svm_mc_preprocess(x = x1, y = y1, scale = TRUE,
                                         type.res = "C-classification",
                                         na.action = stats::na.omit,
                                         sampleIds = sids)
    manual <- numeric(8)
    for (f in which(tab.f > 0L)) {
        tr <- which(folds.f != f); te <- which(folds.f == f)
        mm <- e1071mc::svm(pp.f$x[tr, , drop = FALSE], pp.f$y[tr],
                           scale = FALSE, gamma = 0.25, fitted = FALSE)
        manual[f] <- 100 * sum(as.vector(
            predict(mm, pp.f$x[te, , drop = FALSE])) == pp.f$y[te]) /
            length(te)
    }
    check("2a classification: results length == cross",
          length(m.f$results) == 8L)
    check("2a classification: NA exactly at empty folds",
          identical(is.na(m.f$results), tab.f == 0L))
    check("2a classification: total1 matches manual (weighted)",
          isTRUE(all.equal(m.f$total1,
                           sum(manual[tab.f > 0] * tab.f[tab.f > 0]) / 60,
                           tolerance = 1e-8)))
} else {
    check("2a classification: scenario produced an empty fold (seed regression)",
          FALSE)
}

# (ii) regression, 5 groups < k = 8: random group assignment leaves folds
#     empty; NA per empty fold and tot.MSE equal to the manual
#     non-empty-fold computation (with the scaled-units factor).
set.seed(17)
g5  <- rep(1:5, each = 6)
x5g <- matrix(rnorm(30 * 4), ncol = 4)
y5g <- rnorm(30) + as.numeric(factor(g5))
seed.r <- 105L
folds.r <- suppressWarnings(e1071mc:::.svm_mc_assign_folds(
    30, 8, sampleIds = as.character(g5), regression = TRUE, seed = seed.r))
tab.r <- tabulate(folds.r, nbins = 8)
stopifnot(any(tab.r == 0L))  # scenario guarantee
m.r <- suppressWarnings(run.cv(x5g, y5g, "eps-regression", seed.r,
                               sampleIds = as.character(g5)))
check("2b regression: results (MSE) length == cross",
      length(m.r$results) == 8L)
check("2b regression: NA exactly at empty folds",
      identical(is.na(m.r$results), tab.r == 0L))
# manual aggregate: retrain per non-empty fold exactly as one.fold does
# (global scaling first, per-fold scale = FALSE), accumulate in scaled
# units, convert with the crossprod(scaled:scale) factor.
pp <- e1071mc:::.svm_mc_preprocess(x = x5g, y = y5g, scale = TRUE,
                                   type.res = "eps-regression",
                                   na.action = stats::na.omit,
                                   sampleIds = as.character(g5))
sf <- as.numeric(crossprod(pp$y.scale$"scaled:scale"))
tot.err <- 0
for (f in which(tab.r > 0L)) {
    tr <- which(folds.r != f); te <- which(folds.r == f)
    mm <- e1071mc::svm(pp$x[tr, , drop = FALSE], pp$y[tr], scale = FALSE,
                       type = "eps-regression", gamma = 0.25, fitted = FALSE)
    tot.err <- tot.err +
        sum((as.vector(predict(mm, pp$x[te, , drop = FALSE])) -
             as.numeric(pp$y[te]))^2)
}
check("2b regression: total1 (tot.MSE) matches manual non-empty-fold computation",
      isTRUE(all.equal(m.r$total1, (tot.err / 30) * sf, tolerance = 1e-8)))

## ---- Check 3: bit-identity of unaffected paths ----------------------------
# Same fixed-seed scenarios as the pre-fix baseline capture; the fix must
# leave all four identical (no empty folds, no RNG perturbation).
set.seed(7)
x5  <- matrix(rnorm(120 * 4), ncol = 4)
yA  <- factor(rep(c("A", "B"), each = 60))
r.a <- run.cv(x5, yA, "C-classification", 101)
# expected values captured at full precision from the pre-fix build
check("3a legacy contiguous path unchanged",
      identical(r.a$results,
                c(33.333333333333336, 20, 6.666666666666667, 20,
                  26.666666666666668, 13.333333333333334,
                  13.333333333333334, 13.333333333333334)) &&
      identical(r.a$total1, 18.333333333333332))

yB  <- factor(sample(rep(c("A", "B"), each = 60)))  # seed 7 stream continues
r.b <- run.cv(x5, yB, "C-classification", 102, stratify = TRUE)
check("3b stratified path runs, length cross, no NA",
      length(r.b$results) == 8L && !any(is.na(r.b$results)))

set.seed(11)
g30 <- rep(1:30, each = 4)
x30 <- matrix(rnorm(120 * 4), ncol = 4)
y30 <- rnorm(120) + as.numeric(factor(g30))
r.c <- run.cv(x30, y30, "eps-regression", 103,
              sampleIds = as.character(g30))
check("3c greedy group-aware regression: no NA, length cross",
      length(r.c$results) == 8L && !any(is.na(r.c$results)))

set.seed(13)
g20 <- rep(1:20, each = 4)
x20 <- matrix(rnorm(80 * 4), ncol = 4)
cls2 <- rep(c("A", "B"), each = 10)
y20 <- factor(cls2[g20])
f20 <- e1071mc:::.svm_mc_assign_folds(80, 8, y = y20,
        sampleIds = as.character(g20), regression = FALSE, seed = 104)
stopifnot(all(tabulate(f20, nbins = 8) > 0))  # scenario guarantee
r.d <- run.cv(x20, y20, "C-classification", 104,
              sampleIds = as.character(g20))
check("3d group-aware classification (no empty fold): no NA",
      length(r.d$results) == 8L && !any(is.na(r.d$results)))

# Hard bit-identity against the pre-fix baseline fixtures when present
# (baseline capture: capture_baselines.R from the plan session; files are
# not shipped with the package, so this is opportunistic).
base.dir <- Sys.getenv("E1071MC_BASELINE_DIR", unset = "")
if (nzchar(base.dir) && dir.exists(file.path(base.dir, "baselines"))) {
    b <- function(n) readRDS(file.path(base.dir, "baselines", n))
    check("3a' bit-identity vs pre-fix baseline (legacy)",
          identical(r.a, b("a_legacy.rds")))
    check("3b' bit-identity vs pre-fix baseline (stratified)",
          identical(r.b, b("b_stratify.rds")))
    check("3c' bit-identity vs pre-fix baseline (greedy30)",
          identical(r.c, b("c_greedy30.rds")))
    check("3d' bit-identity vs pre-fix baseline (group2cls)",
          identical(r.d, b("d_group2cls.rds")))
    set.seed(9)
    mA <- svm_mc(x5, yA, cross = 5, n_cores = 2, fitted = FALSE)
    bF <- b("f_svm_mc_e2e.rds")
    check("3e' bit-identity vs pre-fix baseline (svm_mc e2e)",
          identical(mA$accuracies, bF$accuracies) &&
          identical(mA$tot.accuracy, bF$tot.accuracy))
}

## ---- Check 4: serial/parallel parity incl. empty folds --------------------
set.seed(seed.f)
m.s <- suppressWarnings(run.cv(x1, y1, "C-classification", seed.f,
                               n_cores = 1L, sampleIds = sids))
set.seed(seed.f)
m.p <- suppressWarnings(run.cv(x1, y1, "C-classification", seed.f,
                               n_cores = 2L, sampleIds = sids))
check("4 serial/parallel parity (empty folds included)",
      identical(m.s$results, m.p$results) &&
      identical(m.s$total1, m.p$total1))

cat(if (FAILS == 0L) "ALL PASS\n" else paste(FAILS, "CHECK(S) FAILED\n"))
quit(status = if (FAILS == 0L) 0L else 1L)