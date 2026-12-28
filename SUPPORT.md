# Support

## Getting help

- **Documentation:** start with the [SKSurrogate documentation](https://sksurrogate.readthedocs.io/en/latest/) — quickstart, API reference, walkthroughs and the search contract — and the examples in the `examples/` directory.
- **Bug reports and feature requests:** open an issue in this repository. Blank issues are disabled, so pick a template: *Bug report* for something that misbehaves, *Feature request* for a capability you are missing, *Benchmark disagreement* for a dispute about a published comparison. Please search the existing issues first to avoid duplicates.
- **Questions about usage:** start from the [documentation](https://sksurrogate.readthedocs.io/en/latest/) and the `examples/` walkthroughs. There is no question template; if the docs do not answer it, open a *Feature request* saying what you tried to do and what was unclear — that is also how documentation gaps get tracked.
- **Security vulnerabilities:** do not open a public issue; follow [SECURITY.md](SECURITY.md) instead.
- **Contributing:** see [CONTRIBUTING.md](CONTRIBUTING.md), and please follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## What to expect

- **Bug reports and feature requests:** acknowledged within 7 days; triaged
  (accepted, needs more information, or declined with a reason) within 30 days.
  Accepted fixes ship in the next patch or minor release.
- **Security reports:** the private route and its timelines are in
  [SECURITY.md](SECURITY.md).
- **Questions and usage advice:** best effort. This is a single-maintainer project
  and answers are not guaranteed on any schedule.

These are targets for one maintainer, not a service-level agreement. There is no
backporting to older releases: see the version policy in [SECURITY.md](SECURITY.md).

## What to include in a report

To help reproduce a problem, include:

- your sksurrogate version and Python version (sksurrogate requires Python 3.10 or newer and scikit-learn 1.5 or newer);
- your operating system;
- a minimal, self-contained example that reproduces the problem;
- the full error message or traceback, if there is one.

Please do not include secrets, credentials, or private data in public issues.
