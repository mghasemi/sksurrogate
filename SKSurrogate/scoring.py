"""Scoring-direction helpers shared by the search and ensemble weight optimization.

Both call sites convert a metric into a quantity they *maximize* or *minimize*:
``SurrogateRandomCV`` negates a trial score into a loss and minimizes it, while
``optimize_weights`` compares candidate weight vectors and keeps the largest value.
Scikit-learn's scorers are all higher-is-better (``neg_*`` metrics are already
negated, and ``make_scorer``/``get_scorer`` objects carry a ``_sign``), so the
direction is implicit — except for a *bare* callable, which ``check_scoring`` and
``get_scorer`` both return unchanged. Such a callable silently inverts the search.
"""

from __future__ import annotations

#: Project-defined scorers whose natural units are "lower is better". The search
#: stores scikit-learn's higher-is-better form (``make_scorer`` negates these), so
#: every payload that prints the number must consult this set instead of guessing
#: from a ``neg_`` prefix — a name like ``false_positive_rate`` carries no prefix.
LOWER_IS_BETTER_SCORERS = frozenset({"false_positive_rate", "false_negative_rate"})

#: Project-defined binary confusion-rate metrics, with the direction of the
#: quantity they measure (not of the stored scorer).
CONFUSION_RATE_SCORERS = frozenset(
    {
        "false_positive_rate",
        "false_negative_rate",
        "true_positive_rate",
        "true_negative_rate",
    }
)


def _binary_confusion(y_true, y_pred):
    """``(tn, fp, fn, tp)``, with the larger label treated as the positive class.

    Arbitrary two-class labels (strings included) are supported; anything that is
    not binary raises, because a one-vs-rest rate is a different metric and
    silently reporting one class's rate would misread as a model comparison.
    """
    import numpy as np

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    classes = np.unique(np.concatenate([y_true, y_pred]))
    if len(classes) != 2:
        raise ValueError(
            "confusion-rate scorers need a binary target; got %d classes (%r)"
            % (len(classes), classes[:5].tolist())
        )
    negative, positive = classes[0], classes[1]
    tn = int(np.sum((y_true == negative) & (y_pred == negative)))
    fp = int(np.sum((y_true == negative) & (y_pred == positive)))
    fn = int(np.sum((y_true == positive) & (y_pred == negative)))
    tp = int(np.sum((y_true == positive) & (y_pred == positive)))
    return tn, fp, fn, tp


def _ratio(numerator, denominator):
    """Rate with scikit-learn's degenerate-case convention (0.0, no crash)."""
    return float(numerator) / float(denominator) if denominator else 0.0


def false_positive_rate(y_true, y_pred):
    """FP / (FP + TN): the share of negatives predicted positive."""
    tn, fp, _fn, _tp = _binary_confusion(y_true, y_pred)
    return _ratio(fp, fp + tn)


def false_negative_rate(y_true, y_pred):
    """FN / (FN + TP): the share of positives the model misses."""
    _tn, _fp, fn, tp = _binary_confusion(y_true, y_pred)
    return _ratio(fn, fn + tp)


def true_positive_rate(y_true, y_pred):
    """TP / (TP + FN): recall/sensitivity."""
    _tn, _fp, fn, tp = _binary_confusion(y_true, y_pred)
    return _ratio(tp, tp + fn)


def true_negative_rate(y_true, y_pred):
    """TN / (TN + FP): specificity."""
    tn, fp, _fn, _tp = _binary_confusion(y_true, y_pred)
    return _ratio(tn, tn + fp)


def check_scoring_direction(scoring):
    """Reject a scorer that carries no direction.

    The search normalizes every trial score to a *loss* by negating it and then
    minimizes that loss with ``scipy.optimize.minimize``. That is only sound when
    the value is higher-is-better, which scikit-learn guarantees for scorer names
    (``neg_*`` metrics are already negated) and for ``make_scorer``/``get_scorer``
    objects (they carry a ``_sign``). ``sklearn.check_scoring`` returns a *bare*
    callable unchanged, so a plain lower-is-better function such as

    .. code-block:: python

        def mae(estimator, X, y): return float(np.mean(np.abs(y - estimator.predict(X))))

    would be negated into ``-MAE`` and the search would then *maximize* the error —
    it selects the worst model while reporting a finite, plausible score. The same
    inversion hits the ensemble weight search, which keeps the largest score.

    ``None`` (the estimator's own ``score``, higher-is-better), strings and a
    scikit-learn scorer object are accepted; anything else is refused.
    """
    if scoring is None or isinstance(scoring, str):
        return scoring
    if hasattr(scoring, "_sign") and hasattr(scoring, "_score_func"):
        return scoring
    raise TypeError(
        "scoring must be a scorer name (e.g. 'accuracy', 'neg_root_mean_squared_error') "
        "or a make_scorer(...)/get_scorer(...) object, not a bare callable: a bare "
        "callable carries no direction, and the search minimizes its negation — it "
        "would maximize a loss. Wrap it explicitly: "
        "make_scorer(fn, greater_is_better=False) for an error metric, or "
        "make_scorer(fn, greater_is_better=True) for a score."
    )
