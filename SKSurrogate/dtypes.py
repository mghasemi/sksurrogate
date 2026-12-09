"""One spelling for a column's dtype, across pandas versions.

A bundle stores each column's dtype as ``str(series.dtype)`` and the serving
path compares an incoming frame against that token (:mod:`SKSurrogate.inference`),
so the token is part of the artifact contract. pandas renamed the *default* text
dtype's spelling without changing what the column holds:

===========  ==========================================
pandas       token for a text column
===========  ==========================================
2.x          ``object`` (numpy) or ``string`` (:class:`pandas.StringDtype`)
3.x          ``str`` (the new default string dtype)
===========  ==========================================

Comparing those tokens by string identity therefore rejects a perfectly
compatible frame — a bundle fitted under 2.x refuses every text column when it is
served under 3.x, and vice versa. :func:`dtypes_agree` treats the three text
spellings as one class and keeps every other dtype strict: ``int64`` vs ``Int64``
(nullable) and ``float64`` vs ``int64`` are real differences in what a member was
fitted on and must still be reported.
"""

#: Tokens that all mean "text column". Anything outside this set is compared by
#: exact string equality.
TEXT_DTYPE_TOKENS = frozenset({"object", "string", "str"})


def dtypes_agree(actual: str, expected: str) -> bool:
    """Whether an actual dtype token satisfies the one recorded in a schema.

    :param actual: ``str(frame[column].dtype)`` for the frame being served.
    :param expected: the token stored in the bundle's schema.
    :returns: ``True`` when the tokens match exactly, or when both name a text
        column (see :data:`TEXT_DTYPE_TOKENS`).
    """
    if actual == expected:
        return True
    return actual in TEXT_DTYPE_TOKENS and expected in TEXT_DTYPE_TOKENS


__all__ = ["TEXT_DTYPE_TOKENS", "dtypes_agree"]
