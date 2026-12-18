svm_mc <-
function (x, ...)
    UseMethod ("svm_mc")

svm_mc.formula <-
function (formula, data = NULL, ..., subset, na.action = na.omit,
          scale = TRUE, n_cores = NULL)
{
    call <- match.call()
    if (!inherits(formula, "formula"))
        stop("method is only for formula objects")

    m <- match.call(expand.dots = FALSE)
    if (inherits(eval.parent(m$data), "matrix"))
        m$data <- as.data.frame(eval.parent(m$data))
    m$... <- NULL
    m$scale <- NULL
    m$n_cores <- NULL
    m[[1L]] <- quote(stats::model.frame)
    m$na.action <- na.action
    m <- eval(m, parent.frame())
    Terms <- attr(m, "terms")
    attr(Terms, "intercept") <- 0
    x <- model.matrix(Terms, m)
    y <- model.extract(m, "response")
    attr(x, "na.action") <- attr(y, "na.action") <- attr(m, "na.action")
    attr(x, "xlevels") <- .getXlevels(Terms, m)
    if (length(scale) == 1)
        scale <- rep(scale, ncol(x))
    if (any(scale)) {
        remove <- unique(c(which(labels(Terms) %in%
                                  names(attr(x, "contrasts"))),
                            which(!scale)
                              )
                            )
        scale <- !attr(x, "assign") %in% remove
      }
    class(x) <- c("svm.formula", class(x))

    ret <- svm_mc.default(x, y, scale = scale, n_cores = n_cores,
                          na.action = na.action, ...)

    ret$call <- call
    ret$call[[1]] <- as.name("svm_mc")
    ret$terms     <- Terms
    if (!is.null(attr(m, "na.action")))
        ret$na.action <- attr(m, "na.action")
    class(ret) <- c("svm.formula", class(ret))
    return (ret)
}

svm_mc.default <-
function (x,
          y              = NULL,
          scale          = TRUE,
          type           = NULL,
          kernel         = "radial",
          degree         = 3,
          gamma          = if (is.vector(x)) 1 else 1 / ncol(x),
          coef0          = 0,
          cost           = 1,
          nu             = 0.5,
          class.weights = NULL,
          cachesize      = 40,
          tolerance      = 0.001,
          epsilon        = 0.1,
          shrinking      = TRUE,
          cross          = 0,
          probability    = FALSE,
          fitted         = TRUE,
          n_cores        = NULL,
          stratify       = FALSE,
          sampleIds      = NULL,
             ...,
          subset,
          na.action = na.omit)
{
    n_cores <- .svm_mc_resolve_cores(n_cores)

    # Resolve model type / kernel the same way svm.default does, purely to
    # decide how to aggregate cross-validation results.  The actual fit and
    # CV use the original svm.default so behaviour matches the base package.

    # C-level OpenMP thread count for a single SMO train.  svm.default
    # (and predict.svm) always run single-threaded, because e1071mc_threads
    # defaults to 1: only the wrapper below temporarily raises it, then
    # restores 1, so the original suite is bit-identical to upstream.
    if (is.null(type)) type.res <-
        if (is.null(y)) "one-classification"
        else if (is.factor(y)) "C-classification"
        else "eps-regression"
    else
        type.res <- type
    type.i <- pmatch(type.res, c("C-classification",
                                   "nu-classification",
                                   "one-classification",
                                   "eps-regression",
        "nu-regression"), 99) - 1
    if (type.i > 10) stop("wrong type specification!")

    # subset / sparse / extra args have no default in svm.default; forward them
    # only when actually supplied.  missing() is evaluated here, in
    # svm_mc.default's own frame, and the captured lists are spread into each
    # training call via do.call().
    subset.args <- if (!missing(subset)) list(subset = subset) else list()
    extra.args  <- list(...)

    # Fast path: no cross-validation OR only one core.
    # Deferring to the unmodified svm.default gives an exact, drop-in result.
    if (cross <= 0L || n_cores <= 1L) {
        m <- .svm_mc_run_train(function() do.call(svm.default, c(list(
             x = x, y = y, scale = scale, type = type,
             kernel = kernel, degree = degree, gamma = gamma,
             coef0 = coef0, cost = cost, nu = nu,
             class.weights = class.weights,
             cachesize = cachesize, tolerance = tolerance,
             epsilon = epsilon, shrinking = shrinking,
             cross = cross, probability = probability,
             fitted = fitted,
             na.action = na.action),
             subset.args, extra.args)), n_cores)
        m$n_cores <- as.integer(n_cores)
        class(m) <- c("svm_multicore", class(m))
        return (m)
       }

    # Parallel path: cross > 0 and n_cores > 1.
    # 1. Train the final full-data model with the unmodified svm.default,
    # cross forced to 0 (CV handled below, in parallel).
    final.model <- .svm_mc_run_train(function() do.call(svm.default, c(list(
        x = x, y = y, scale = scale, type = type,
        kernel = kernel, degree = degree, gamma = gamma,
        coef0 = coef0, cost = cost, nu = nu,
        class.weights = class.weights,
        cachesize = cachesize, tolerance = tolerance,
        epsilon = epsilon, shrinking = shrinking,
        cross = 0L, probability = probability,
        fitted = FALSE,
        na.action = na.action),
        subset.args, extra.args)), n_cores)

    final.model$n_cores <- as.integer(n_cores)

    # 2. Parallel / serial cross-validation, folds distributed across cores.
    if (cross > 0L) {
        cv <- .svm_mc_cross_validate(
            x = x, y = y,
            type.res = type.res, scale = scale,
            kernel = kernel, degree = degree, gamma = gamma, coef0 = coef0,
            cost = cost, nu = nu, class.weights = class.weights,
            cachesize = cachesize, tolerance = tolerance, epsilon = epsilon,
            shrinking = shrinking, probability = probability,
            n_cores = n_cores, cross = cross,
            subset = subset, na.action = na.action,
            stratify = stratify, sampleIds = sampleIds
            )
        if (type.i > 2) {
            final.model$MSE         <- cv$results
            final.model$tot.MSE     <- cv$total1
            final.model$scorrcoeff  <- cv$total2
           } else {
            final.model$accuracies    <- cv$results
            final.model$tot.accuracy  <- cv$total1
           }
        }

    # 3. Fitted values / residuals (mirrors svm.default with fitted = TRUE).
    if (fitted) {
        xhold <- x
        fit <- na.action(predict(final.model, xhold, decision.values = TRUE))
        final.model$fitted <- fit
        final.model$decision.values <- attr(fit, "decision.values")
        attr(fit, "decision.values") <- NULL
        if (type.i > 1)
            final.model$residuals <- na.action(y) - final.model$fitted
       }

    class(final.model) <- c("svm_multicore", "svm")
    return (final.model)
}

#
# Cross-validation: scale the training data *once* globally (exactly as
# svm.default does), then train each fold with the unmodified svm.default on
# its in-fold rows (scale = FALSE, since data is already scaled) and score the
# held-out fold.  The folds are independent and are run in parallel via
# parallel::mclapply.
#
.svm_mc_cross_validate <-
function (x, y, type.res, scale, kernel, degree, gamma, coef0,
           cost, nu, class.weights, cachesize, tolerance, epsilon, shrinking,
           probability, n_cores, cross,
           subset, na.action, stratify = FALSE, sampleIds = NULL)
{
    # Replicate svm.default's preprocessing (subsetting, NA, global scaling)
    # so the CV runs on the same scaled data the base package would use.
    # sampleIds is forwarded so it can be filtered to the post-NA rows *inside*
    # preprocess, where the removed rows are known (na.omit's "na.action"
    # attribute on the data frame result); from xs alone the alignment cannot
    # be recovered (a column subset such as df[,-1] drops the attribute).
    pp <- .svm_mc_preprocess(x = x, y = y, scale = scale, type.res = type.res,
                             subset = subset, na.action = na.action,
                             sampleIds = sampleIds)
    xs  <- pp$x
    ys  <- pp$y
    ysc <- pp$y.scale
    sids <- pp$sampleIds
    type.i <- pmatch(type.res, c("C-classification","nu-classification",
                                 "one-classification","eps-regression",
                                 "nu-regression"), 99) - 1

    n      <- nrow(xs)
    if (cross > n)
        stop(sQuote("cross"), " cannot exceed the number of observations!")

    # Fold assignment is now stratified / group-aware (no single-class fold,
    # no split group).  The default (stratify = FALSE, sampleIds = NULL) is the
    # legacy contiguous split as.integer(cut(1:n, breaks = cross)).
    fold.id <- .svm_mc_assign_folds(n, cross, y = ys, sampleIds = sids,
                stratify = stratify, regression = type.i > 2)

    # Per-fold training arguments.  scale is FALSE because xs is already
    # globally scaled; everything else is forwarded unchanged.
    fold.args <- function (tr, te) list(
        scale         = FALSE,
        type          = type.res,
        kernel        = kernel,
        degree        = degree,
        gamma         = gamma,
        coef0         = coef0,
        cost          = cost,
        nu            = nu,
        class.weights = if (type.i < 3) class.weights else NULL,
        cachesize     = cachesize,
        tolerance     = tolerance,
        epsilon       = epsilon,
        shrinking     = shrinking,
        cross         = 0L,
        probability   = probability,
        fitted         = FALSE,
        na.action      = na.pass
      )

    one.fold <- function (f) {
        tr <- which(fold.id != f)
        te <- which(fold.id == f)

        a   <- fold.args(tr, te)
        a$x <- xs[tr, , drop = FALSE]
        a$y <- ys[tr]
        m   <- do.call(svm.default, a)
        p   <- as.vector(predict(m, xs[te, , drop = FALSE]))

        if (type.i > 2) {
            # Regression / one-class.  Both p and ys[te] are in the
            # (possibly scaled) response units, exactly as svm.default feeds the
            # C code; we therefore accumulate stats in scaled units here and
            # convert to the original scale only at aggregation (using the same
            # crossprod(y.scale$scale) factor svm.default's C path uses).
            yy   <- as.numeric(ys[te])
            err <- sum((p - yy)^2)
            list(mse = err / length(te), ntest = length(te),
                 sumv = sum(p), sumy = sum(yy),
                 sumvv = sum(p^2), sumyy = sum(yy^2),
                 sumvy = sum(p * yy), total_error = err)
           } else {
            yy <- as.vector(ys[te])
            ok <- sum(p == yy)
            list(acc = 100.0 * ok / length(te),
                 correct = ok, ntest = length(te))
          }
      }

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
    if (length(empty.f) > 0L) {
        # Aggregate-compatible NA placeholders with the same shape as
        # one.fold's return value: contribute zero to every total and NA
        # to the per-fold results vector.
        na.fold <- if (type.i > 2)
            list(mse = NA_real_, ntest = 0L, sumv = 0, sumy = 0,
                 sumvv = 0, sumyy = 0, sumvy = 0, total_error = 0)
        else
            list(acc = NA_real_, correct = 0L, ntest = 0L)
        res[empty.f] <- rep(list(na.fold), length(empty.f))
    }

    if (type.i > 2) {
        total_error <- sum(vapply(res, function (r) r$total_error, numeric(1)))
        sumv   <- sum(vapply(res, function (r) r$sumv,  numeric(1)))
        sumy   <- sum(vapply(res, function (r) r$sumy,  numeric(1)))
        sumvv <- sum(vapply(res, function (r) r$sumvv, numeric(1)))
        sumyy <- sum(vapply(res, function (r) r$sumyy, numeric(1)))
        sumvy <- sum(vapply(res, function (r) r$sumvy, numeric(1)))
         # The per-fold errors above are in (scaled) response units; convert to
         # the original scale exactly as svm.default does, via the
         # crossprod(y.scale$scale) factor (= sd^2 for a single regressor).
         sf <- if (!is.null(ysc))
                  as.numeric(crossprod(ysc$"scaled:scale"))
                  else 1
        results     <- vapply(res, function (r) r$mse, numeric(1)) * sf
        total1      <- (total_error / n) * sf
        total2      <- (n * sumvy - sumv * sumy)^2 /
                       ((n * sumvv - sumv^2) * (n * sumyy - sumy^2))
        list(results = results, total1 = total1, total2 = total2)
        } else {
        results       <- vapply(res, function (r) r$acc, numeric(1))
        total.correct <- sum(vapply(res, function (r) r$correct, integer(1)))
        total1        <- 100.0 * total.correct / n
        list(results = results, total1 = total1, total2 = NA_real_)
      }
}

#
# Global preprocessing that replicates svm.default's subsetting, NA handling and
# scaling, so that CV folds train on already-scaled data.  Returned y is in the
# same (possibly scaled) units svm.default feeds to the C code.
#
.svm_mc_preprocess <-
function (x, y = NULL, scale = TRUE, type.res, subset, na.action,
          sampleIds = NULL)
{
    x <- as.matrix(x)
    if (length(scale) == 1)
        scale <- rep(scale, ncol(x))

    if (!missing(subset)) {
        x <- x[subset, ]
        y <- y[subset]
        if (!is.null(sampleIds))
            sampleIds <- sampleIds[subset]
      }
    if (!is.null(sampleIds) && length(sampleIds) != nrow(x))
        stop("sampleIds must have the same length as the number of",
             " rows in x (", nrow(x), ").")
    if (is.null(y)) {
        # na.omit on a matrix sets no "na.action" attribute, so compute the
        # removed rows directly: na.omit / na.exclude drop exactly the rows
        # that are not complete cases.
        na.ids <- if (!is.null(sampleIds)) which(!complete.cases(x)) else NULL
        x <- na.action(x)
        if (!is.null(na.ids) && length(na.ids) > 0L)
            sampleIds <- sampleIds[-na.ids]
      } else {
        df <- na.action(data.frame(y, x, check.names = FALSE))
        # na.omit records the removed row indices in the "na.action" attribute
        # of the data frame result (x itself is a plain matrix and never
        # carries it), so read it from df after na.action has run.
        na.ids <- if (!is.null(sampleIds)) attr(df, "na.action")
        y  <- df[, 1]
        x  <- as.matrix(df[, -1, drop = FALSE], rownames.force = TRUE)
        if (!is.null(na.ids))
            sampleIds <- sampleIds[-na.ids]
      }

    y.scale <- NULL
    if (any(scale)) {
        co <- !apply(x[, scale, drop = FALSE], 2, var)
        if (any(co)) {
            warning(paste("Variable(s)",
                          paste(sQuote(colnames(x[, scale, drop = FALSE])[co]),
                                sep = "", collapse = " and "),
                      "constant. Cannot scale data.")
                    )
            scale <- rep(FALSE, ncol(x))
          } else {
            xtmp <- scale_data_frame(x[, scale])
            x[, scale] <- xtmp
            # (x.scale kept from final.model, not needed for CV here)

            # Regression / nu-svr with scaling: svm.default scales the response
            # globally; mirror that so CV runs on the same data.  The check
            # is the same as in svm.default: type index > 2 (eps/nu
            # regression) and y numeric.
            ti <- pmatch(type.res, c("C-classification","nu-classification",
                    "one-classification","eps-regression","nu-regression"),
                    99L) - 1L
            if (!is.null(y) && (is.numeric(y)) && (ti > 2)) {
                ys   <- scale(y)
                y.scale <-
                    attributes(ys)[c("scaled:center", "scaled:scale")]
                y <- as.vector(ys)
              }
          }
      }

    list(x = x, y = y, y.scale = y.scale, sampleIds = sampleIds)
}

predict.svm_multicore <-
function (object, newdata,
          decision.values = FALSE,
          probability = FALSE,
          n_cores = object$n_cores,
            ...,
          na.action = na.omit)
{
    if (missing(newdata))
        return (fitted(object))

    n_cores <- .svm_mc_resolve_cores(n_cores)

    # Single core: identical path to the original predict.svm (serial C loop).
    if (n_cores <= 1L)
        return (predict.svm(object, newdata,
                            decision.values = decision.values,
                            probability = probability,
                            na.action = na.action))

    # Multi-core: C-level OpenMP.  Raise the C thread count and call
    # predict.svm exactly once; the per-row loop in src/Rsvm.c (svmpredict)
    # then runs across the OpenMP team, and each row is independent, so the
    # result is identical to predict.svm run serially.  The thread count is
    # restored to 1 on exit so the original suite stays serial.
    .svm_mc_set_threads(n_cores)
    on.exit(.svm_mc_set_threads(1L), add = TRUE)
    return (predict.svm(object, newdata,
                        decision.values = decision.values,
                        probability = probability,
                        na.action = na.action))
}

.svm_mc_resolve_cores <- function (n_cores)
{
    if (is.null(n_cores)) {
        if (requireNamespace("parallel", quietly = TRUE))
            n_cores <- parallel::detectCores() - 1L
        else
            n_cores <- 1L
       }
    n_cores <- as.integer(n_cores)
    if (is.na(n_cores) || n_cores < 1L)
        n_cores <- 1L
    return (n_cores)
}

#
# Set (and restore) the C-level OpenMP thread count used by a *single*
# SMO training call.  The original suite (svm / predict.svm) always runs
# single-threaded because this is 1 by default; only svm_mc temporarily raises
# it around its own training, then puts it back to 1, so the original suite
# remains bit-identical to upstream.
#
.svm_mc_set_threads <- function (n)
{
    n <- as.integer(n)
    if (is.na(n) || n < 1L) n <- 1L
    .C(R_svm_mc_set_threads, as.integer(n))[1L]
}

#
# Run a single svm.default training with the C-level OpenMP SMO inner loops
# parallelised over `n_cores` threads, then restore the C thread count to 1 on
# exit (so surrounding serial C calls, e.g. the CV folds, are not oversubscribed).
#
.svm_mc_run_train <- function (fn, n_cores)
{
    .svm_mc_set_threads(n_cores)
    on.exit(.svm_mc_set_threads(1L), add = TRUE)
    fn()
}

    #
    # subset is an argument of svm.default (and svm_mc.default) with no default;
    # referencing an unbound subset errors.  In svm_mc.default the value
    #     subset.args <- if (!missing(subset)) list(subset = subset) else list()
    # is built once (the test is evaluated in svm_mc.default's frame, where
    # missing() is valid) and spread into every training call via do.call.
    #
