# Security Policy

## Supported Versions

Security fixes are applied to the **current release** only — the version published
on [PyPI](https://pypi.org/project/sksurrogate/). A fix ships as a patch release on
that release's line; older minor releases are not maintained separately and do not
receive backports. Please upgrade to the current release before reporting an issue,
and include the exact version you tested.

| Version | Supported |
| --- | --- |
| Current release on PyPI | Yes |
| Previous minor releases | No |
| Older releases | No |

sksurrogate requires Python 3.10 or newer (see `setup.py`; CI covers 3.10–3.13) and
scikit-learn 1.5 or newer.

## Reporting a Vulnerability

Please do **not** open a public issue for a suspected security vulnerability.

**Preferred — GitHub private vulnerability reporting.** Open the repository's
*Security and quality* tab and choose *Report a vulnerability*, or use the
[report form](https://github.com/mghasemi/sksurrogate/security/advisories/new)
directly. The repository has this feature enabled, so anyone can use it.

The report is hidden from the public, but it is not a note to one inbox: GitHub shows
it to the repository's maintainers and security managers, adds the reporter as a
collaborator on a draft security advisory, and offers a *temporary private fork* if
the reporter wants to prepare a fix. The advisory is published once a patched release
is available, so the details stay private in the meantime.

**Fallback — email.** If you cannot use GitHub, write to the maintainer address
published in `setup.py`: [mehdi.ghasemi@gmail.com](mailto:mehdi.ghasemi@gmail.com).

Either way, please include:

- the sksurrogate version and your Python version;
- a description of the vulnerability and its impact;
- steps or a minimal example that reproduces it, if you can share one safely;
- any suggested fix, if you have one.

## What to expect

- **Acknowledgement** within 5 business days.
- **Initial assessment** — severity and whether the report is in scope — within
  14 days.
- **Fix or a written status update** within 90 days.

Please give the maintainer that window to investigate and release a fix before
disclosing the issue publicly. If a report is accepted, the fix is released in a
new patch version and noted in the changelog; if it is declined, you will be told
why. If no acknowledgement arrives within 5 business days, resend to the same
address with `[SECURITY][resend]` in the subject: this project has a single
maintainer, so mail can be missed — it is not being deliberately ignored.
