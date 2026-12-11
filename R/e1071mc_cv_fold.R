# R/e1071mc_cv_fold.R
#
# Shared cross-validation fold-assignment helper for the e1071mc fork.
#
# It returns an integer fold-id vector of length `n` (values 1..k) used by
# tune(), tune_mc() and .svm_mc_cross_validate() to split the data into `k`
# folds.  Three mutually-exclusive modes apply, in descending priority:
#
#   1. sampleIds given (repeated-measures / group-aware CV): whole groups are
#      kept together (rows sharing an id are never split across folds).
#        - classification: group-level stratified assignment -- each class's
#          groups are spread across folds so every fold keeps the overall class
#          proportions (ports RBioFS .assign_group_folds_stratified).
#        - regression: variance-minimising greedy group assignment (largest group
#          means first, each to the current least-loaded fold; ports RBioFS
#          .assign_group_folds_simple), with a coverage repair that guarantees
#          every fold is non-empty when there are at least k groups (2026-12-10
#          empty-fold fix; see .svm_mc_group_folds_greedy), falling back to a
#          random group assignment when there are fewer groups than folds.
#   2. stratify = TRUE and y is a factor (class-balanced CV): within each level
#      the members are spread across folds so every level's per-fold count is
#      within +/-1 of floor(count / k).  This prevents a single-class fold,
#      which the legacy contiguous split can produce on imbalanced data.
#   3. default (stratify = FALSE, sampleIds = NULL): the legacy contiguous
#      split, fold_id <- as.integer(cut(1:n, breaks = k)).  This branch uses NO
#      RNG, so the parent's single set.seed (perm.ind <- sample(n)) drives
#      reproducibility and the serial tune() / parallel tune_mc() paths draw
#      identical folds (serial/parallel parity).
#
# Determinism: the helper does NOT re-seed internally, except when `seed` is
# supplied (then set.seed(seed) is called once at the top).  All RNG drawn by
# the stratified / group-aware branches is consumed in the *parent*, before any
# mclapply dispatch, so the fast (n_cores <= 1) and parallel (n_cores > 1) paths
# draw identical folds and give identical best.parameters.

.svm_mc_assign_folds <- function(n, k, y = NULL, sampleIds = NULL,
                                 stratify = FALSE, regression = FALSE, seed = NULL) {

    if (!is.null(seed))
        set.seed(seed)

    k <- as.integer(k)
    n <- as.integer(n)

    # Guards (mirror tune()'s messages; also enforced at the call sites).
    if (k > n)
        stop(sQuote("cross"), " must not exceed sampling size!")
    if (k < 1L)
        stop(sQuote("cross"), " must be greater than 0!")
    if (k == 1L)
        stop(sQuote("cross"), " must be greater than 1!")

    ## ---- mode 1: group-aware (repeated-measures) ------------------------------
    if (!is.null(sampleIds)) {
        if (length(sampleIds) != n)
            stop("sampleIds must have the same length as the number of",
                 " observations (", n, ").")

        sampleIds <- as.character(sampleIds)
        groups    <- unique(sampleIds)
        n_groups  <- length(groups)

        if (n_groups < k)
            warning(paste0("Number of unique sample IDs (", n_groups,
                          ") is less than cross (", k,
                          "). Some folds will be empty in certain iterations."))

        # For classification, rows sharing an id must share one class label
        # (mirrors RBioFS rbioClass_svm.R:1485-1492).  In regression the
        # repeated responses vary by design, so no label-conflict check applies.
        # The response y must be aligned 1:1 with sampleIds for classification
        # (so the tapply below is well defined); a length mismatch is a clear
        # caller error, not a silent truncation (which would otherwise leak as
        # an NA in the group->fold index).
        if (!regression) {
            if (!is.null(y) && length(y) != n)
                stop("y must have the same length as sampleIds and the number",
                     " of observations (", n, ").")
            labels_by_group <- tapply(y, factor(sampleIds),
                                      function(l) unique(as.character(l)))
            conflicting <- names(labels_by_group)[
                vapply(labels_by_group, length, integer(1)) > 1L]
            if (length(conflicting) > 0L)
                stop("Samples with the same sample ID have more than one class",
                     " label (IDs: ", paste(conflicting, collapse = ", "),
                     "). Rows sharing an id must share one label for grouped CV.")
            # If any class has fewer groups than folds, the per-class
            # round-robin would leave that class concentrated in one fold (a
            # near single-class fold).  Warn so the caller knows stratification
            # cannot guarantee a class-balanced fold here.
            n_g_by_class <- tapply(factor(sampleIds),
                                   as.factor(y), length)
            small <- names(n_g_by_class)[n_g_by_class < k]
            if (length(small) > 0L)
                warning(paste0("Class(es) ", paste(small, collapse = ", "),
                              " have fewer sample groups (",
                              n_g_by_class[small], ") than folds (", k,
                              "); stratified group-aware CV cannot balance them."))
        }

        if (regression) {
            if (!is.null(y) && length(y) != n)
                stop("y must have the same length as sampleIds and the number",
                     " of observations (", n, ").")
            group_mean_y <- vapply(groups,
                function(g) mean(as.numeric(y[sampleIds == g])),
                numeric(1))
            names(group_mean_y) <- groups

            if (n_groups < k) {
                # fewer groups than folds: random group assignment
                group_fold <- sample.int(k, n_groups, replace = TRUE)
            } else {
                group_fold <- .svm_mc_group_folds_greedy(groups, group_mean_y, k)
            }
            names(group_fold) <- groups
        } else {
            if (is.null(y) || !is.factor(y))
                stop("sampleIds requires a factor response y for classification",
                     " group-aware CV.")
            group_fold <- .svm_mc_group_folds_stratified(sampleIds, y, groups, k)
        }
        # map group -> row, in the original row order
        return (as.integer(group_fold[sampleIds]))
    }

    ## ---- mode 2: stratified on the response (class-balanced) -----------------
    if (isTRUE(stratify) && is.factor(y)) {
        fold <- integer(n)
        for (lvl in levels(y)) {
            rows   <- which(y == lvl)
            n_rows <- length(rows)
            per    <- rep(1:k, times = floor(n_rows / k))
            if (n_rows %% k != 0L)
                per <- c(per, sample.int(k, n_rows %% k))
            fold[rows] <- sample(per)
        }
        return (fold)
    }

    ## ---- mode 3: legacy contiguous split (no RNG; exact backward compat) -----
    as.integer(cut(seq_len(n), breaks = k, labels = FALSE))
}

#
# Group-level, classification: for each class level, spread that class's groups
# across the folds round-robin (so every fold keeps the class proportion), and
# shuffle within the level.  Ports RBioFS .assign_group_folds_stratified.
# Returns an integer vector named by unique group (length == number of groups).
#
.svm_mc_group_folds_stratified <- function(sampleIds, y, groups, k) {
    fold_grp <- integer(length(groups))
    names(fold_grp) <- groups
    for (lvl in levels(y)) {
        groups_for_class <- unique(sampleIds[y == lvl])
        n_g <- length(groups_for_class)
        v <- rep(1:k, times = floor(n_g / k))
        if (n_g %% k != 0L)
            v <- c(v, sample.int(k, n_g %% k))
        sv <- sample(v)
        pos <- match(groups_for_class, groups)
        fold_grp[pos] <- sv
    }
    fold_grp
}

#
# Group-level, regression: variance-minimising greedy.  Groups are processed in
# descending order of group-mean response; each is placed in the fold whose
# running sum is currently smallest, which minimises the spread of fold means.
# Ports RBioFS .assign_group_folds_simple.
# Coverage repair (2026-12-10): with signed group means the greedy pass is not
# coverage-guaranteeing -- once a fold's running sum goes negative,
# which.min() keeps re-selecting that same fold for every remaining group, so
# folds still at sum 0 can stay UNASSIGNED (empty folds).  An empty fold then
# becomes a 0-row training set in tune() (perm.ind[-integer(0)] == integer(0)),
# svm(numeric(0)) yields tot.nSV = 0 and predict.svm() throws
# "Model is empty!".  The repair below only triggers when the greedy pass
# actually left a fold empty (observed ~0.9% of calls at 29 groups / k = 10
# with N(0,1) group means), so assignments that previously worked -- and all
# runs with at least k positive group means -- are bit-identical.
# Returns an integer vector named by group (length == number of groups).
#
.svm_mc_group_folds_greedy <- function(groups, group_mean_y, k) {
    fold_sums  <- numeric(k)
    fold_grp   <- integer(length(groups))
    names(fold_grp) <- groups
    ord <- order(group_mean_y, decreasing = TRUE)
    for (idx in ord) {
        bf <- which.min(fold_sums)
        fold_grp[idx]  <- bf
        fold_sums[bf]  <- fold_sums[bf] + group_mean_y[idx]
    }
    # coverage repair: move the least balance-impacting group (smallest |mean|)
    # from the most loaded fold into each empty fold.  Called only when
    # length(groups) >= k, so enough groups exist to fill every empty fold.
    counts <- tabulate(fold_grp, nbins = k)
    empty  <- which(counts == 0L)
    for (ef in empty) {
        src     <- which.max(counts)
        members <- which(fold_grp == src)
        take    <- members[which.min(abs(group_mean_y[members]))]
        fold_grp[take] <- ef
        counts[src]    <- counts[src] - 1L
        counts[ef]     <- counts[ef] + 1L
    }
    fold_grp
}
