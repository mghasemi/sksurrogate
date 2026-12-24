"""Body content for the Phase-3 pages, imported by build_site.py.

Every sentence here is either (a) reproduced verbatim from an approved source —
readme.rst, docs/blog-honest-benchmark.md, CITATION.cff, or the homepage's own
sections — or (b) marked COPY_PENDING and replaced by a TODO block.
"""
import html

SEP = ' \n'
SITE_ROOT = "https://sksurrogate.com"

TODO = ('<p class="todo">Copy pending — this page is a structural shell. Nothing here '
        'is approved text, and the page is excluded from search indexing '
        '(robots: noindex) until the copy lands.</p>')


def L(rel, href):
    """Relative link that works both at the domain root and under /sksurrogate/."""
    return rel + href.lstrip("/")


def crumb(rel, label):
    return ('<div class="crumb"><a href="%s">sksurrogate</a><span>/</span>%s</div>'
            % (rel or "./", label))


# ---------------------------------------------------------------- quickstart
QUICK = '''      <pre><code>pip install sksurrogate</code></pre>'''


def quickstart(rel):
    return '''%s
      <h1>SKSurrogate in five minutes</h1>
      <p class="lede"><code>SurrogateRandomCV</code> is a drop-in for
        <code>RandomizedSearchCV</code>; ranges are written as plain tuples (integers or floats)
        and lists (categorical values).</p>
      <div class="prose">
        <h2>Install</h2>
        <pre><code>pip install sksurrogate</code></pre>
        <p>The package requires Python 3.10 or newer and ships the search layer on top of
          scikit-learn. Nothing else is needed for the tuner; the control plane runs from a
          published Docker image when you want it.</p>

        <h2>Control plane (optional)</h2>
        <pre><code>docker run --rm -p 8013:8013 -v sksurrogate-data:/data mghasemi/sksurrogate:latest</code></pre>
        <p>The published image (<a href="https://hub.docker.com/r/mghasemi/sksurrogate" target="_blank" rel="noopener">Docker Hub ↗</a>, v0.8.2) serves the UI and API on port 8013; datasets, experiments and model bundles stay in the named volume — the image ships no user data. Prefer the latest main branch? Build from a checkout: <code>docker compose --profile prod up -d</code>.</p>

        <h2>Optimize a model</h2>
        <pre><code>from sklearn.svm import SVC
from SKSurrogate import SurrogateRandomCV

search = SurrogateRandomCV(
    SVC(),
    param_distributions={"C": (1e-3, 10.0), "kernel": ["poly", "rbf"], "degree": (1, 4)},
    n_iter=30,
).fit(X, y)
search.best_params_, search.best_score_</code></pre>
        <p>The object is a <code>BaseSearchCV</code> subclass, so <code>best_params_</code>,
          <code>best_score_</code>, <code>cv_results_</code>, refitting and scoring behave as they
          do in scikit-learn — adopting it changes one import, not your codebase. Every candidate
          evaluation is recorded, so the result is an artifact you can inspect rather than a single
          returned winner.</p>

        <h2>Automatic pipeline design</h2>
        <pre><code>from SKSurrogate import AML

AML(preset="classification").fit(X, y)</code></pre>
        <p><code>AML(preset="regression")</code> covers the regression case and needs no search
          configuration. For pandas DataFrames the preset fits numeric, categorical, datetime and
          text preprocessing inside each cross-validation fold when <code>cat_cols</code> is
          omitted; array-like inputs should already be numeric. <code>fit(X, y, strategy="eoa")</code>
          selects evolutionary search.</p>

        <h2>Where to go next</h2>
        <ul>
          <li><a href="https://sksurrogate.readthedocs.io/en/stable/notebooks.html" target="_blank" rel="noopener">End-to-end example notebooks ↗</a>
            — three executable walkthroughs (classification, regression, time series), each taking one task from a raw frame to a shipped, evaluated model; run them in Jupyter from a checkout or in the <code>sksurrogate-lab</code> image.</li>
          <li><a href="https://sksurrogate.readthedocs.io/en/stable/surrogate.html" target="_blank" rel="noopener">Surrogate search guide ↗</a>
            — strategies, acquisition, and how the response surface is fitted.</li>
          <li><a href="https://sksurrogate.readthedocs.io/en/stable/dataproc.html" target="_blank" rel="noopener">Preprocessing guide ↗</a>
            — how presets build fold-local preprocessing.</li>
          <li><a href="https://sksurrogate.readthedocs.io/en/stable/controlplane.html" target="_blank" rel="noopener">Control plane ↗</a>
            — the API, the UI and the compose profile on port 8013.</li>
          <li><a href="https://sksurrogate.readthedocs.io/en/stable/model-comparison.html" target="_blank" rel="noopener">Paired model comparison ↗</a>
            — refit 2–8 stored bundles on one shared fold list; bootstrap intervals, Holm-adjusted Wilcoxon tests and calibration, labelled exploratory.</li>
          <li><a href="%s">MCP server for agents</a>
            — pip install sksurrogate[mcp]; an AI coding agent drives the same control plane (register, launch, wait, analyse, promote) with per-user key auth and a full audit trail (<a href="https://sksurrogate.readthedocs.io/en/stable/mcp-server.html" target="_blank" rel="noopener">manual ↗</a>).</li>
          <li><a href="%s">Benchmarks</a> — what the search claims, and where it does not win.</li>
          <li><a href="%s">Concepts</a> — what surrogate-based optimization is, and when it pays.</li>
        </ul>
      </div>''' % (crumb(rel, "quickstart"), L(rel, "/agents/"), L(rel, "/benchmarks/"), L(rel, "/concepts/"))


# ---------------------------------------------------------------- benchmarks
def benchmarks(rel):
    return '''%s
      <h1>Honest benchmark: surrogate search vs TPE at small budgets</h1>
      <p class="lede">Equal evaluation budgets, six public datasets, seven seeds per cell. TPE is
        top on five of six; the interesting result is which response surface you fit.</p>
      <div class="prose">
        <p>All methods optimize the <em>same</em> estimator
          (<code>StandardScaler → RandomForestClassifier(50)</code>) over the <em>same</em> shared
          discrete grid (224 configurations across 3 parameters), with stratified 5-fold CV inside
          every search and one shared held-out 80/20 outer split per dataset-seed. Budgets are
          measured in <strong>candidate-model evaluations</strong> — a hardware-independent
          currency. Seven seeds per cell; 6 datasets in all — five from OpenML (pinned by
          <code>did</code>) plus one bundled synthetic epistasis set — at B = 30 and B = 60
          evaluations.</p>

        <table>
          <thead><tr><th>Arm</th><th>What it is</th></tr></thead>
          <tbody>
            <tr><td>SRS + RBF-GP</td><td>The package's search with its v0.2 default surface (stock un-tuned <code>GaussianProcessRegressor</code>)</td></tr>
            <tr><td>SRS, no surrogate</td><td>Identical outer loop, surrogate never engages — the ablation that isolates the surrogate's contribution</td></tr>
            <tr><td>random / Optuna-TPE</td><td>Uniform sampling and TPE as the standard baselines (<code>scikit-optimize</code> is archived upstream; recorded as “not runnable” rather than silently dropped)</td></tr>
          </tbody>
        </table>

        <h2>Mean final CV accuracy, B = 30</h2>
        <table>
          <thead><tr><th>dataset</th><th class="num">SRS + RBF-GP</th><th class="num">no surrogate</th><th class="num">random</th><th class="num">Optuna-TPE</th></tr></thead>
          <tbody>
            <tr><td>arrhythmia</td><td class="num">0.7020</td><td class="num">0.6910</td><td class="num">0.6941</td><td class="num"><b>0.7036</b></td></tr>
            <tr><td>credit-g</td><td class="num">0.7423</td><td class="num">0.7391</td><td class="num">0.7405</td><td class="num"><b>0.7436</b></td></tr>
            <tr><td>galaxy3</td><td class="num">0.6473</td><td class="num">0.6448</td><td class="num">0.6484</td><td class="num"><b>0.6507</b></td></tr>
            <tr><td>ionosphere</td><td class="num"><b>0.9352</b></td><td class="num">0.9347</td><td class="num">0.9347</td><td class="num">0.9337</td></tr>
            <tr><td>optdigits</td><td class="num">0.9403</td><td class="num">0.9392</td><td class="num">0.9380</td><td class="num"><b>0.9405</b></td></tr>
            <tr><td>spambase</td><td class="num">0.9280</td><td class="num">0.9269</td><td class="num">0.9272</td><td class="num"><b>0.9286</b></td></tr>
          </tbody>
        </table>
        <p>TPE is top on five of six datasets, and the whole table spans roughly half a point — a
          RandomForest(50) over three parameters is a flat landscape where no search method
          separates. On four of six datasets, uniform random reaches its own near-best in as few as
          2 evaluations.</p>

        <h2>The caveat, in full</h2>
        <p>Seven seeds per cell; budgets of 30–60 evaluations; the fixed-pipeline suite's space is
          only three parameters wide; D-track objectives are smooth and low-dimensional
          (d ≤ 3); the wall-clock arm uses a different currency (seconds, hardware-dependent)
          and is explicitly <em>not</em> comparable to the evaluation-count tables. These are
          small-budget results, and TPE remains competitive. SKSurrogate's edge is in stability,
          surface quality and evidence — not a universal accuracy crown.</p>

        <h2>Reproduce it</h2>
        <pre><code>pip install sksurrogate
python -m benchmarks.run --dataset all --budget 30      # full five-method suite (~1–3 h laptop-scale)
python -m benchmarks.dtrack.d2_compare                  # the regime-map study</code></pre>
        <ul>
          <li>Protocol contract + errata history:
            <a href="https://github.com/mghasemi/sksurrogate/blob/master/benchmarks/DESIGN.md" target="_blank" rel="noopener">benchmarks/DESIGN.md</a></li>
          <li>Raw B=30/B=60 records (462 runs):
            <a href="https://doi.org/10.5281/zenodo.23629024" target="_blank" rel="noopener">10.5281/zenodo.23629024</a></li>
          <li>D-track raw data + report:
            <a href="https://doi.org/10.5281/zenodo.23652613" target="_blank" rel="noopener">10.5281/zenodo.23652613</a></li>
          <li>Full write-up: <a href="%s">An Honest Benchmark of My Own AutoML Package</a></li>
        </ul>
      </div>''' % (crumb(rel, "benchmarks"), L(rel, "/blog/honest-benchmark/"))


# ---------------------------------------------------------------------- cite
def cite(rel):
    return '''%s
      <h1>Cite SKSurrogate</h1>
      <p class="lede">A repository link moves; a DOI does not. Cite the versioned software archive
        for the release you actually used, and add the dataset DOIs when your claim depends on the
        benchmark numbers.</p>
      <p class="chiprow"><span class="chip">MIT licence</span>
        <span class="chip">DOI 10.5281/zenodo.24602786</span>
        <span class="chip">ORCID 0000-0002-9551-1780</span></p>
      <div class="prose">
        <p style="color:var(--faint);font-size:13px">The authoritative record is
          <a href="https://github.com/mghasemi/sksurrogate/blob/master/CITATION.cff" target="_blank" rel="noopener">CITATION.cff</a>
          at the tag you are citing — the entries below mirror it and are updated when a release is
          archived.</p>

        <h2>Software (BibLaTeX)</h2>
        <pre><code id="bib-biblatex">@software{ghasemi2026sksurrogate,
  author  = {Ghasemi, Mehdi},
  title   = {SKSurrogate: a Python toolkit for surrogate-based optimization
             of expensive functions},
  year    = {2026},
  version = {0.8.2},
  doi     = {10.5281/zenodo.24602786},
  url     = {https://github.com/mghasemi/sksurrogate},
  note    = {MIT licence}
}</code></pre>
        <p><button class="copybtn" data-copy="bib-biblatex">copy BibLaTeX</button></p>

        <h2>Software (plain BibTeX)</h2>
        <p>Does your bibliography style not know <code>@software</code>? Use <code>@misc</code> —
          the fields are the same; only the entry type and the <code>howpublished</code> line
          differ.</p>
        <pre><code id="bib-bibtex">@misc{ghasemi2026sksurrogate,
  author       = {Ghasemi, Mehdi},
  title        = {SKSurrogate: a Python toolkit for surrogate-based optimization
                  of expensive functions},
  year         = {2026},
  howpublished = {Zenodo software archive},
  version      = {0.8.2},
  doi          = {10.5281/zenodo.24602786},
  url          = {https://github.com/mghasemi/sksurrogate},
  note         = {MIT licence}
}</code></pre>
        <p><button class="copybtn" data-copy="bib-bibtex">copy BibTeX</button></p>

        <h2>Datasets behind the published benchmarks</h2>
        <table>
          <thead><tr><th>Archive</th><th>Contents</th><th>DOI</th></tr></thead>
          <tbody>
            <tr><td>Equal-budget HPO suite</td><td>Raw B=30 / B=60 records, protocol DESIGN v1.9</td><td><a href="https://doi.org/10.5281/zenodo.23629024" target="_blank" rel="noopener">10.5281/zenodo.23629024</a></td></tr>
            <tr><td>D-track regime map</td><td>Controlled synthetic study — raw data and report</td><td><a href="https://doi.org/10.5281/zenodo.23652613" target="_blank" rel="noopener">10.5281/zenodo.23652613</a></td></tr>
            <tr><td>Software archive</td><td>Source release cited above</td><td><a href="https://doi.org/10.5281/zenodo.24602786" target="_blank" rel="noopener">10.5281/zenodo.24602786</a></td></tr>
          </tbody>
        </table>

        <h2>In text</h2>
        <p>With the key above, a LaTeX citation is simply
          <code>\\cite{ghasemi2026sksurrogate}</code>, or
          <code>\\parencite{ghasemi2026sksurrogate}</code> under BibLaTeX.</p>
        <p>If your work uses the benchmark protocol rather than the search layer, cite the dataset
          archive as well — the protocol contract it implements is
          <code>benchmarks/DESIGN.md</code> in the repository.</p>

        <h2>What to cite when the release has no DOI yet</h2>
        <p>Zenodo mints DOIs per uploaded release. If you are using a version that has not been
          archived yet, cite the most recent archived version in <code>CITATION.cff</code> and say
          so in your methods section; that keeps your citation resolvable and honest about which
          build you ran. The installed version is always available from the package itself:
          <code>python -c "import sksurrogate; print(sksurrogate.__version__)"</code>.</p>
      </div>''' % crumb(rel, "cite")


# --------------------------------------------------------------------- about
def about(rel):
    return '''%s
      <h1>About SKSurrogate</h1>
      <p class="lede">Software you can audit, not just install: an open-source,
        scikit-learn-native environment for optimizing expensive objectives, where every number it
        reports is traceable to a protocol, a seed and an archived record.</p>
      <p class="chiprow"><span class="chip">MIT licence</span>
        <span class="chip">Python 3 · scikit-learn</span>
        <span class="chip">v0.8.2</span>
        <span class="chip">open development</span></p>
      <div class="prose">
        <h2>What it is</h2>
        <p>SKSurrogate implements surrogate-guided optimization for objectives that are expensive
          to evaluate: each evaluation costs minutes rather than milliseconds, so the question is
          not how many candidates you can try but how much you learn from each one. The package
          builds a response surface over the space you have sampled, then uses that surface to
          decide where to spend the next evaluation.</p>
        <p>Around that core it provides the machinery a research or production workflow needs:
          dataset registration with identity, a drop-in <code>BaseSearchCV</code> tuner, statistical
          evaluation with nested cross-validation and conformal intervals, sensitivity and
          dependence analysis, experiment design for expensive runs, a control plane that executes
          and logs searches, and a research workspace that keeps each claim attached to the
          evidence that supports it.</p>

        <h2>What it is not</h2>
        <div class="prose">
          <p><strong>Not a managed cloud service.</strong> Self-hosted and single-machine by
            design — local API or one compose profile. If you need multi-node training or GPU
            fleets, that is a different category of tool.</p>
          <p><strong>No LLM magic in the box.</strong> The shipped tooling is deterministic. Where
            the opt-in AI layer runs (your endpoint, aggregate facts only) it drafts from supplied
            evidence alone — since v0.8 every generated sentence carries an [observed] / [inferred]
            / [hypothesized] label with its citation, and causal wording is refused at validation
            time; a conversational research assistant remains roadmap.</p>
          <p><strong>Not a black-box AutoML zoo.</strong> The search space is your pipeline plus
            the ranges you declare, and every evaluation is recorded — results are auditable
            artifacts, not opaque picks from a fixed model zoo.</p>
        </div>
        <p>What is dated and gated lives on the <a href="%s">roadmap</a>.</p>

        <h2>How it is developed</h2>
        <p>Development happens in the open on
          <a href="https://github.com/mghasemi/sksurrogate" target="_blank" rel="noopener">GitHub</a>.
          The benchmark suite is part of the repository, not a marketing appendix: a frozen protocol
          contract, pre-registered hypotheses with explicit falsifiers, and raw run records archived
          with DOIs so a reader can check the advertised results without rerunning anything.</p>
        <p>That has two consequences. The changelog is public and versioned, documentation lives at a
          stable address on Read the Docs instead of being regenerated per release, and when the
          data says the package does not beat a baseline, that gets published too — see
          <a href="%s">the honest benchmark post</a>.</p>

        <h2>Who maintains it</h2>
        <p>SKSurrogate is written and maintained by <strong>Mehdi Ghasemi</strong>, a
          scientist-mathematician. Contact is by email or through the issue tracker — see
          <a href="%s">contact</a>. There is no support contract and no service-level agreement
          attached to the project; it is maintained software, not a hosted product.</p>
        <p class="mono" style="font-size:11px">
          <a href="https://github.com/mghasemi" target="_blank" rel="noopener">GitHub ↗</a> ·
          <a href="https://scholar.google.com/citations?user=1PlVtHsAAAAJ" target="_blank" rel="noopener">Google Scholar ↗</a> ·
          <a href="https://orcid.org/0000-0002-9551-1780" target="_blank" rel="noopener">ORCID ↗</a> ·
          <a href="https://mghasemi.net" target="_blank" rel="noopener">mghasemi.net ↗</a></p>

        <h2>Licence</h2>
        <p>SKSurrogate is released under the <strong>MIT licence</strong>. You may use it
          commercially, modify it and redistribute it, provided the copyright notice and permission
          notice are retained. The canonical wording is the
          <a href="https://opensource.org/license/mit" target="_blank" rel="noopener">MIT licence</a>.</p>
      </div>''' % (crumb(rel, "about"), L(rel, "/roadmap/"),
                   L(rel, "/blog/honest-benchmark/"), L(rel, "/contact/"))


# ------------------------------------------------------------------- roadmap
def roadmap(rel):
    return '''%s
      <h1>Roadmap</h1>
      <p class="lede">Dated and gated. An item says “next” or “later” — never “it does that today”
        unless it shipped.</p>
      <div class="prose">
        <h2>Shipped since this page was written</h2>
        <p>v0.8.0 (November 2026): an MCP server that exposes the control plane to agents, paired
          model comparison on one shared fold list with bootstrap intervals and Holm-adjusted tests,
          and evidence-labelled LLM drafting in which every sentence carries its label and citation
          and causal wording is refused at validation.</p>
        <h2>Next</h2>
        <p>Quantile / conformal-interval diagnostics in the UI and API — the Python split-conformal
          protocol already ships; the calibration-data contract for serving them is the next
          step. Alongside it: benchmark v2.0, a cost-axis comparison matrix, published only once its
          design is final and the full suite is re-run to protocol.</p>
        <h2>Later</h2>
        <p>A conversational research assistant beyond single-shot evidence-labelled drafts — still
          bound by the same citation-forcing contract: every sentence labelled and cited, causal
          claims refused at validation. Shipped only with its gates intact.</p>
        <h2>Not on the roadmap</h2>
        <p>A managed cloud service, a fixed model zoo, or a chat assistant inside the box. See
          <a href="%s">what SKSurrogate is not</a>.</p>
      </div>''' % (crumb(rel, "roadmap"), L(rel, "/about/"))


# ---------------------------------------------------------------------- blog
def blog(rel):
    return '''%s
      <h1>Notes and benchmarks</h1>
      <p class="lede">Write-ups of the methods the product rests on and the studies behind it: how the
        search spends a budget, the protocol, the seeds, the results that supported the hypothesis,
        and the ones that refuted it.</p>
      <ul class="postlist">
        <li>
          <a href="%s">
            <div class="date">13 December 2026 · how-to</div>
            <h2>BayesSearchCV on scikit-learn 1.10: the exact failure, and three ways out</h2>
            <p>scikit-optimize is archived, and its <code>BayesSearchCV</code> now raises
              <code>ValueError</code> at <code>fit()</code> on scikit-learn 1.10 — while the import
              still succeeds. The measured version boundary, the cause, three migrations, and the
              run where the same seed produced three different scores.</p>
          </a>
        </li>
        <li>
          <a href="%s">
            <div class="date">12 December 2026 · benchmarks</div>
            <h2>Two models, twenty folds, and the cost nobody counts</h2>
            <p>Cross-validation scores from different fold lists are not comparable. A paired
              comparison on one shared fold list — with fit time, latency and bundle size on the
              same table — shows a logistic regression beating a 200-tree forest on accuracy
              <em>and</em> on cost, and the row where the interval and the adjusted test disagree.</p>
          </a>
        </li>
        <li>
          <a href="%s">
            <div class="date">27 November 2026 · release</div>
            <h2>SKSurrogate 0.8.2: what ships, what it does not, and how to check</h2>
            <p>Reproducible search seeding, three end-to-end notebooks, and three fixes that came
              out of writing them. The honest limit table — where it loses to Optuna, FLAML and
              random search — and the commands that verify every claim without trusting the post.</p>
          </a>
        </li>
        <li>
          <a href="%s">
            <div class="date">27 November 2026 · methods</div>
            <h2>Surrogate optimization, and when the surface pays for itself</h2>
            <p>A surrogate turns an evaluation budget into a surface and spends each new evaluation
              at its minimum. The loop in four steps, the flat 25-evaluation warm-up that decides
              whether it can help you at all, and the cases where you should not fit a surface.</p>
          </a>
        </li>
        <li>
          <a href="%s">
            <div class="date">26 October 2026 · benchmarks</div>
            <h2>An Honest Benchmark of My Own AutoML Package</h2>
            <p>At equal evaluation budgets, surrogate-guided search does not beat Optuna-TPE on
              accuracy. What <em>is</em> real: the response surface matters more than the search
              mechanism, and the most useful finding was a defect in our own pipeline — ordinal
              encoding was silently masking the surrogate's advantage.</p>
          </a>
        </li>
      </ul>''' % (crumb(rel, "blog"), L(rel, "/blog/bayessearchcv-migration/"),
                  L(rel, "/blog/paired-comparison/"),
                  L(rel, "/blog/release-0-8-2/"),
                  L(rel, "/blog/surrogate-optimization/"),
                  L(rel, "/blog/honest-benchmark/"))


# ------------------------------------------------------------------- contact
def contact(rel):
    return '''%s
      <h1>Contact</h1>
      <p class="lede">One address, three destinations. SKSurrogate is maintained software, not a
        hosted service — there is no sales team and no support desk.</p>
      <div class="prose">
        <p style="font-size:17px;color:var(--ink)">Email:
          <a href="mailto:info@sksurrogate.com">info@sksurrogate.com</a></p>

        <h2>Bug reports</h2>
        <p>Use the <a href="https://github.com/mghasemi/sksurrogate/issues" target="_blank" rel="noopener">GitHub
          issue tracker</a>. A report that can be reproduced gets fixed; one that cannot gets a
          question. Please include:</p>
        <ul>
          <li>the version — <code>python -c "import sksurrogate; print(sksurrogate.__version__)"</code></li>
          <li>your Python and scikit-learn versions</li>
          <li>a minimal snippet or dataset shape that triggers the problem, and the full traceback</li>
          <li>what you expected versus what happened</li>
        </ul>

        <h2>Usage questions</h2>
        <p>The <a href="https://sksurrogate.readthedocs.io/en/stable/intro.html" target="_blank" rel="noopener">documentation</a>
          answers most installation, API and control-plane questions, and the
          <a href="%s">benchmark post</a> explains what the package does and does not claim. If
          something is genuinely unclear after that, open an issue with the <code>question</code>
          label or send email — documentation gaps are treated as bugs.</p>

        <h2>Corrections to published results</h2>
        <p>Numbers on this site come from the benchmark suite in the repository. If you find an
          arithmetic error, a mismatched table, or a claim the archived records do not support,
          email or open an issue with the dataset, budget and seed cell you are checking. Material
          corrections are recorded in the changelog rather than applied silently.</p>

        <h2>Security</h2>
        <p>Do not open a public issue for a security problem. Email
          <a href="mailto:info@sksurrogate.com?subject=%%5Bsecurity%%5D%%20sksurrogate">info@sksurrogate.com</a>
          with a subject line beginning <code>[security]</code>, including the affected version, the
          impact, and a reproduction if one exists.</p>

        <h2>What this project does not offer</h2>
        <p>No support contracts, no service-level agreements, no paid consulting, and no hosted demo
          to book. The software is MIT-licensed and self-service by design.</p>

        <h2>This website</h2>
        <p>The site is static HTML with no cookies and no advertising or cross-site trackers, and it
          serves its own fonts. Page views and Core Web Vitals are measured by Cloudflare Web
          Analytics, which is injected at the edge, sets no cookies and cannot follow you across
          sites. Pages are served by GitHub Pages, which may log requests under
          <a href="https://docs.github.com/en/site-policy/privacy-policies/github-general-privacy-statement" target="_blank" rel="noopener">GitHub's
          privacy statement</a>. Nothing else is collected.</p>
        <p>The <a href="%s">videos page</a> is the one exception, and only after you act: no third-party
          script, iframe or cookie is loaded until you press play. When you do, the player is
          YouTube's privacy-enhanced embed on <code>youtube-nocookie.com</code>, and from that point
          Google's own
          <a href="https://policies.google.com/privacy" target="_blank" rel="noopener">privacy policy</a>
          applies to that player.</p>
      </div>''' % (crumb(rel, "contact"), L(rel, "/blog/honest-benchmark/"), L(rel, "/videos/"))


# ----------------------------------------------------------------------- faq

# ---------------------------------------------------------------- concepts
def concepts_index(rel):
    return '''%s
      <h1>Concepts</h1>
      <p class="lede">Three ideas do the work in SKSurrogate. Each is defined here in the terms the
        documentation uses, with the evidence the package publishes on its own behaviour.</p>
      <div class="cards">
        <a class="card" href="%s">
          <div class="k">optimization</div>
          <h3>Surrogate-based optimization</h3>
          <p>Fit an approximate model to expensive evaluations and use it to choose the next
            point — when that saves evaluations, and when it does not.</p>
        </a>
        <a class="card" href="%s">
          <div class="k">uncertainty</div>
          <h3>Split-conformal intervals</h3>
          <p>Finite-sample marginal coverage from a calibration split, and the assumptions that
            make the guarantee fail.</p>
        </a>
        <a class="card" href="%s">
          <div class="k">evaluation</div>
          <h3>Nested cross-validation</h3>
          <p>Keep model selection separate from the estimate of generalisation, so the score you
            report is not the score you optimised.</p>
        </a>
      </div>''' % (crumb(rel, "concepts"),
                   L(rel, "/concepts/surrogate-optimization/"),
                   L(rel, "/concepts/conformal-intervals/"),
                   L(rel, "/concepts/nested-cross-validation/"))


def concept_surrogate(rel):
    return '''%s
      <h1>What is surrogate-based optimization?</h1>
      <p class="lede">Surrogate-based optimization fits an approximate model — the surrogate — to
        the evaluations of an expensive function, then uses that model to decide where to evaluate
        next. The cost of a prediction is negligible compared with the cost of an evaluation, so the
        search happens on the model and only the chosen points are paid for.</p>
      <p class="chiprow"><span class="chip">also: surrogate modelling, SBO</span>
        <span class="chip">budget: number of evaluations</span>
        <span class="chip">default surface: RBF Gaussian process</span></p>
      <div class="prose">
        <h2>The mechanism</h2>
        <p>For a function <code>f</code> that can only be evaluated a limited number of times, one iteration
          is: sample a point in the feasible set; evaluate <code>f</code> there; add the pair to the evaluation
          set <code>E</code>; fit a surrogate to <code>E</code>; minimise the surrogate to propose the next point;
          evaluate <code>f</code> at that proposal. Repeat until the budget is exhausted, then return the best
          evaluated pair. The package's own description of this loop, including the
          <code>MinEvals</code> random-evaluation phase before the surrogate engages, is in the
          <a href="https://sksurrogate.readthedocs.io/en/stable/surrogate.html" target="_blank" rel="noopener">surrogate search guide</a>.</p>
        <p>Three design choices carry most of the behaviour: how the initial and subsequent points
          are sampled, which model is fitted, and how the model is minimised. SKSurrogate ships
          three samplers — a random point in the feasible set, a cube around the last point (with
          <code>init_radius</code> 2.0 and a <code>contraction</code> of 0.9 by default), and a
          sphere around the last point — and accepts user-defined sampling classes with the same
          signature. The surrogate is any scikit-learn regressor; the default is an RBF Gaussian
          process.</p>

        <h2>When it pays, and when it does not</h2>
        <p>The case for a surrogate is economic, not algorithmic: it pays when one evaluation costs
          minutes and a model fit costs milliseconds. The package publishes what happens when that
          condition is not met. On six public datasets at a budget of 30 evaluations, the
          surrogate-guided search is <em>at parity</em> with Optuna-TPE, which is top on five of the
          six; the whole table spans about half a point of accuracy. At 60 evaluations the
          surrogate arm leads all six datasets. The honest summary is that on a flat, three-parameter
          landscape your choice among these tools will not move your accuracy much — the
          <a href="%s">benchmark page</a> has the tables.</p>
        <p>What the surrogate buys instead is evaluation efficiency. On the 1,220-pipeline space the
          search reached within 1&nbsp;%% of its own final best in a median of <strong>6
          evaluations</strong>, against 11–17 for the other arms at identical final accuracy. That
          advantage does not transfer to wall-clock time: the Gaussian-process fit grows as
          O(n³), so per-fit cost rose from 3&nbsp;ms to 174&nbsp;ms across a run and 49&nbsp;%% of
          a 120&nbsp;s budget went to search overhead (22&nbsp;%% fitting, 27&nbsp;%% acquisition).</p>

        <h2>The response surface matters more than the search</h2>
        <p>Inside the same search loop, changing only the fitted surface changes the result. An
          un-tuned RBF Gaussian process beat the legacy cubic Hilbert polynomial on all six datasets
          at both budgets, with seed-level wins of 20W/17T/5L at B=30 and 25W/13T/4L at B=60 (exact
          binomial <code>p ≈ 4×10⁻³</code> and <code>p ≈ 10⁻⁴</code>). That is why v0.2 made the
          RBF Gaussian process the default and kept <code>HilbertRegressor</code> available. A
          controlled synthetic study explains the mechanism: the polynomial regressor is exact on
          in-span objectives but truncates elsewhere, the stock Gaussian process has no noise term
          and interpolates noise, and a tree ensemble is the robust generalist.</p>

        <h2>How SKSurrogate implements it</h2>
        <p><code>SurrogateRandomCV</code> is a <code>BaseSearchCV</code> subclass, so it has the
          call shape of <code>RandomizedSearchCV</code>: pass an estimator, a
          <code>param_distributions</code> mapping of tuples (numeric ranges) and lists (categorical
          values), and <code>n_iter</code>. For pipeline design, <code>AML</code> adds an
          evolutionary search over transformers and estimators
          (<code>fit(X, y, strategy="eoa")</code>) before the local surrogate refinement. Every
          evaluation is recorded, which is what makes the result an artifact rather than a single
          returned winner.</p>

        <h2>What it does not do</h2>
        <p>The surrogate is an approximation of the observed surface, not a certificate: it can be
          confidently wrong between samples, and no coverage guarantee is claimed for the search
          itself. It does not remove the need for a held-out evaluation, and it does not make a flat
          objective steep. Compare with a single-split score using
          <a href="%s">nested cross-validation</a>, and quantify deployed uncertainty with
          <a href="%s">conformal intervals</a>.</p>
      </div>'''  % (crumb(rel, "concepts <span>/</span> surrogate optimization"),
                    L(rel, "/benchmarks/"),
                    L(rel, "/concepts/nested-cross-validation/"),
                    L(rel, "/concepts/conformal-intervals/"))


def concept_conformal(rel):
    return (r'''@CRUMB@
      <h1>What is a split-conformal prediction interval?</h1>
      <p class="lede">A split-conformal interval is a prediction interval built from the residuals
        of a model on a calibration set that was not used to fit it. It comes with a finite-sample
        <em>marginal</em> coverage guarantee — under assumptions that are stated, and that fail in
        ways worth knowing before you report a number.</p>
      <p class="chiprow"><span class="chip">guarantee: marginal</span>
        <span class="chip">requires: exchangeability</span>
        <span class="chip">calibration &ne; training</span></p>
      <div class="prose">
        <h2>The procedure</h2>
        <p>Split the labelled data into a training part and a disjoint calibration part. Fit the
          estimator on the training part only. Compute absolute residuals on the calibration part.
          Take the finite-sample corrected empirical quantile of those residuals, and report
          the predicted value &plusmn; <code>q</code> for each test point. In SKSurrogate this is
          <code>split_conformal_regression_interval(regressor, X_train, y_train, X_calibration,
          y_calibration, X_test, alpha=0.1)</code>. The estimator is cloned and fitted only on the
          training data, and the function does not accept test labels — by construction, the interval
          cannot peek at the answer it is meant to bracket.</p>

        <h2>What the guarantee covers</h2>
        <p>The marginal coverage statement assumes that calibration examples and future examples are
          exchangeable — drawn from the same distribution, in any order — and that the fitted model
          was chosen independently of the calibration set. If a hyperparameter search used the
          calibration rows, the correction is computed on data the model has already seen and the
          guarantee no longer applies. Coverage is <em>marginal</em>: it holds on average over draws,
          not per subgroup, not per region of feature space, and not under distribution shift.</p>

        <h2>Checking it in practice</h2>
        <p>A guarantee you never test is a claim, not a measurement. Given held-out labels,
          <code>prediction_interval_diagnostics(y_holdout, lower, upper, alpha=0.1)</code> reports
          nominal and empirical coverage, a Wilson score interval for the empirical coverage (which
          describes finite-sample uncertainty and is <em>not</em> the conformal guarantee), mean and
          median width, and the mean Winkler score for a central two-sided interval. An optional
          <code>groups</code> argument adds bounded per-group coverage counts and Wilson intervals;
          small groups are highly uncertain, and marginal coverage does not imply subgroup coverage.
          Unbounded intervals stay in the coverage count, while width and interval score are
          <code>None</code> if any interval is unbounded — a detail that matters when a model is
          badly miscalibrated.</p>

        <h2>A measured run</h2>
        <p>Ridge regression on scikit-learn's diabetes dataset — 442 rows, ten features, target
          standard deviation 77.0. One seeded permutation fixes a 280-row fit set, an 80-row
          calibration set and an 82-row held-out set; every row below is one call to
          <code>split_conformal_regression_interval</code> followed by
          <code>prediction_interval_diagnostics</code> on those same held-out rows.</p>
        <table>
          <thead><tr><th>&alpha;</th><th>nominal</th><th>n<sub>cal</sub></th><th>q</th>
            <th>covered</th><th>empirical</th><th>Wilson 95%</th><th>mean width</th>
            <th>Winkler</th></tr></thead>
          <tbody>
            <tr><td>0.20</td><td>80%</td><td>80</td><td>75.6</td><td>68&thinsp;/&thinsp;82</td>
              <td>82.9%</td><td>73.4&ndash;89.5%</td><td>151.2</td><td>195.8</td></tr>
            <tr><td>0.10</td><td>90%</td><td>80</td><td>85.2</td><td>69&thinsp;/&thinsp;82</td>
              <td>84.1%</td><td>74.7&ndash;90.5%</td><td>170.4</td><td>227.9</td></tr>
            <tr><td>0.05</td><td>95%</td><td>80</td><td>97.6</td><td>74&thinsp;/&thinsp;82</td>
              <td>90.2%</td><td>81.9&ndash;95.0%</td><td>195.2</td><td>247.8</td></tr>
            <tr><td>0.01</td><td>99%</td><td>80</td><td>&infin;</td><td>82&thinsp;/&thinsp;82</td>
              <td>100%</td><td>95.5&ndash;100%</td><td>unbounded</td><td>&mdash;</td></tr>
          </tbody>
        </table>
        <p>Read the first three rows as one story: empirical coverage lands inside every Wilson band,
          so the run is <em>consistent</em> with the guarantee and does not confirm it. At 82 held-out
          points the three bands overlap heavily — this sample cannot tell an 80% interval from a 95%
          one, and a narrower calibration set makes that worse, not better. What the numbers do show
          cleanly is the trade the method asks you to make: raising nominal coverage from 80% to 95%
          widens the correction from 75.6 to 97.6, and the mean interval from 151 to 195, on a target
          whose values span 25 to 346.</p>
        <p>The last row is the honest failure mode, and it is not a bug. The corrected quantile needs
          the rank &#8968;(n+1)(1&minus;&alpha;)&#8969; = &#8968;81 &times; 0.99&#8969; = 81, which exceeds the 80
          calibration points available. Rather than interpolate a number the data cannot support, the
          function returns an infinite correction: every interval is unbounded, coverage is 100% by
          construction, and width and interval score are reported as missing. Dropping the calibration
          set to 40 points reproduces the same result. "99% coverage from 80 calibration rows" is a
          request the method cannot meet, and the API says so.</p>
        <pre>import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from SKSurrogate.mltrace import (prediction_interval_diagnostics,
                                 split_conformal_regression_interval)

X, y = load_diabetes(return_X_y=True)
idx = np.random.default_rng(0).permutation(len(y))
fit, cal, test = idx[:280], idx[280:360], idx[360:]

out = split_conformal_regression_interval(
    Ridge(alpha=1.0), X[fit], y[fit], X[cal], y[cal], X[test], alpha=0.10)
diag = prediction_interval_diagnostics(y[test], out["lower"], out["upper"], alpha=0.10)
diag["empirical_coverage"], diag["mean_interval_width"]   # 0.8415, 170.37</pre>

        <h2>Conformalized quantile regression</h2>
        <p>When two conditional-quantile estimators are available — typically at
          <code>&alpha;/2</code> and <code>1&minus;&alpha;/2</code> — the conformal correction can widen or
          narrow the base interval according to the calibration residuals
          (<code>split_conformal_quantile_interval</code>). Predicted bounds are ordered before
          calibration, and the result includes an <code>empty_interval_mask</code>: a negative
          correction can produce an empty set when the corrected lower bound exceeds the upper one.
          The correction is infinite when the requested rank exceeds the calibration size, which is
          the honest answer to "you asked for 99.9&nbsp;% coverage from 40 calibration points".</p>

        <h2>Limitations to state when you report one</h2>
        <ul>
          <li>Marginal, not conditional: no per-subgroup coverage claim follows.</li>
          <li>Exchangeability, not i.i.d. forever: drift voids the guarantee.</li>
          <li>The model must not be selected on the calibration split.</li>
          <li>Interval width is a property of the data and model, not a quality score; a narrow
            interval on a bad model is still narrow.</li>
        </ul>
        <p>The API reference and the full caveats are in the
          <a href="https://sksurrogate.readthedocs.io/en/stable/mltrace.html" target="_blank" rel="noopener">tracking and evaluation guide</a>;
          the deployed model bundle and its interval diagnostics are described in the
          <a href="https://sksurrogate.readthedocs.io/en/stable/controlplane.html" target="_blank" rel="noopener">control-plane guide</a>.
          The measurement half of the workflow — what a single split can and cannot tell you — is on
          <a href="@OTHER@">nested cross-validation</a>.</p>
      </div>'''
            .replace("@CRUMB@", crumb(rel, "concepts <span>/</span> conformal intervals"))
            .replace("@OTHER@", L(rel, "/concepts/nested-cross-validation/")))


def concept_nested(rel):
    return (r'''@CRUMB@
      <h1>What is nested cross-validation?</h1>
      <p class="lede">Nested cross-validation keeps the step that <em>chooses</em> a model separate
        from the step that <em>estimates</em> its generalisation error. The inner loop selects;
        the outer loop scores the selection procedure on data the inner loop never saw. Without
        that separation, the reported score is the score you optimised, and it is optimistic by
        construction.</p>
      <p class="chiprow"><span class="chip">inner: selection</span>
        <span class="chip">outer: estimate</span>
        <span class="chip">repeated CV: interval, not a test</span></p>
      <div class="prose">
        <h2>Why a single split misleads</h2>
        <p>When the same folds are used to tune and to score, every configuration is evaluated on
          the same data and the winner's score inherits the selection. The bias grows with the number
          of candidates and shrinks with the size of the data — which is exactly the regime where
          expensive problems live. Nested CV answers a different question: not "how well does the
          chosen configuration score on these folds" but "how well does this <em>selection
          procedure</em> score on unseen folds".</p>

        <h2>What SKSurrogate's <code>nested_cv_evaluation</code> does</h2>
        <p><code>nested_cv_evaluation</code> computes inner-CV scores and outer-fold estimates for
          the estimator you supply, then evaluates it on the untouched validation partition. It
          stores fold-level predictions and metrics, mean outer scores, repeated-CV confidence
          intervals and the final validation score in task metadata. Mixed-type DataFrame features
          are preprocessed inside each training fold, and unseen categories are ignored at scoring
          time rather than being folded into the vocabulary — the leakage that quietly inflates a
          score. Group-aware splitters preserve group labels through the evaluation path.</p>
        <p>Two limits are stated plainly in the documentation and should be repeated here: the
          function <strong>does not search among estimators or tune hyperparameters</strong>, and it
          does not replace the search layer. It is the evaluation half — the part that scores what
          the search produced without re-using the search's own optimised number. Tuning happens in
          <code>SurrogateRandomCV</code> / <code>AML</code>; the evaluation asks how that result
          behaves on partitions it never touched.</p>

        <h2>A measured run</h2>
        <p>Two estimators on scikit-learn's diabetes dataset — 442 rows, ten features — with a 280-row
          training partition and the remaining 82 rows held out for the final validation score.
          Inner CV of 3, outer CV of 5, five repeats, scoring by the estimator's own
          <code>score</code> (R&sup2; for a regressor). Every number comes from
          <code>nested_cv_evaluation</code>; the fold scores below are its <code>outer_scores</code>.</p>
        <table>
          <thead><tr><th>estimator</th><th>outer fold R&sup2;</th><th>mean outer</th>
            <th>five repeat means</th><th>95% CI</th><th>final validation</th></tr></thead>
          <tbody>
            <tr><td>Ridge(&alpha;=1.0)</td>
              <td>0.341&thinsp;&middot;&thinsp;0.345&thinsp;&middot;&thinsp;0.427&thinsp;&middot;&thinsp;0.415&thinsp;&middot;&thinsp;0.314</td>
              <td>0.389</td>
              <td>0.368&ndash;0.398</td><td>0.379&ndash;0.400</td><td>0.328</td></tr>
            <tr><td>KNeighbors(9)</td>
              <td>0.484&thinsp;&middot;&thinsp;0.421&thinsp;&middot;&thinsp;0.393&thinsp;&middot;&thinsp;0.364&thinsp;&middot;&thinsp;0.342</td>
              <td>0.428</td>
              <td>0.401&ndash;0.454</td><td>0.410&ndash;0.446</td><td>0.341</td></tr>
          </tbody>
        </table>
        <p>Three things in that table are worth more than the headline score. First, the outer folds
          for ridge span 0.314 to 0.427 — a spread of 0.113 around a mean of 0.389. A single split
          inside that range would have looked perfectly defensible and could have been off by
          &plusmn;0.06 without anyone noticing. Second, the final validation score for ridge (0.328)
          falls <em>below</em> the repeated-CV interval [0.379, 0.400]. That is not a contradiction
          and not a failed run: the interval describes how the procedure scores on average across
          repeats, while one 82-row holdout is a single draw with its own sampling error. Quoting the
          interval as a bound on that holdout would be the mistake. Third, k-nearest neighbours leads
          ridge by 0.039 on the outer estimate with non-overlapping intervals — a ranking the repeats
          support — but the gap collapses to 0.013 on the untouched partition (0.341 against 0.328).
          The comparison is about the procedure on the distribution the folds came from; the deployment
          decision is a different question, and this is what it looks like when they disagree.</p>
        <pre>import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from SKSurrogate import mltrack

X, y = load_diabetes(return_X_y=True)
cols = [f"x{i}" for i in range(X.shape[1])]
train = pd.DataFrame(X[:280], columns=cols); train["target"] = y[:280]
val = pd.DataFrame(X[280:], columns=cols);   val["target"] = y[280:]

tracker = mltrack("nested-cv-demo", db_name="nested.db")
tracker.RegisterData(train, "target", partition="train")
tracker.RegisterData(val, "target", partition="validation")
result = tracker.nested_cv_evaluation(Ridge(alpha=1.0), inner_cv=3, outer_cv=5,
                                      train_partition="train",
                                      validation_partition="validation", repeats=5)
result["mean_outer_score"], result["confidence_interval"]   # 0.3891, [0.3785, 0.3998]</pre>

        <h2>Reading the result honestly</h2>
        <p>Results carry an evaluation protocol: registered partition fingerprints, the CV splitter
          specification, the repeat seed policy, the preprocessing path, the scoring identity and
          whether a validation set was used. When two results are compared with
          <code>compare_repeated_cv_results</code>, known mismatches are rejected and the output
          reports whether alignment could be verified — opaque custom scorers, missing fingerprints
          and older result dictionaries remain explicitly <em>unverified</em>, which is a signal, not
          a gap to paper over.</p>
        <p>The paired comparison reports the candidate-minus-reference mean and median repeat-score
          difference, a percentile bootstrap interval and paired Cohen's <code>d_z</code>. It is deliberately
          descriptive: the resampling unit is a complete repeat-level score difference, repeats reuse
          observations, and the interval summarizes variation across repeats. It is not an
          independent-sample significance test, and excluding zero is not a significance claim. BCa
          intervals do not resolve dependence between repeats either; for a confirmatory comparison,
          define the independent unit and the comparison family before looking at the data.</p>

        <h2>Time series</h2>
        <p>For ordered observations, pass <code>TimeSeriesSplit</code> for both the inner and outer
          loops and choose a <code>gap</code> that excludes observations between the training and test
          windows. Rows must already be in chronological order: the package does not infer timestamps
          or sort them, and it does not construct lag, rolling or horizon features — doing that
          without future leakage is the caller's responsibility.</p>

        <h2>What it does not settle</h2>
        <p>Nested CV estimates the procedure's error on the distribution your folds were drawn from.
          It says nothing about a shifted deployment population, and it does not produce prediction
          intervals — that is <a href="@OTHER@">split conformal</a>. Reporting one number from one split
          is still the most common way to overstate a result; the API reference is in the
          <a href="https://sksurrogate.readthedocs.io/en/stable/mltrace.html" target="_blank" rel="noopener">tracking and evaluation guide</a>,
          and the same protocol underlies the
          <a href="@BENCH@">honest benchmark</a>.</p>
      </div>'''
            .replace("@CRUMB@", crumb(rel, "concepts <span>/</span> nested cross-validation"))
            .replace("@OTHER@", L(rel, "/concepts/conformal-intervals/"))
            .replace("@BENCH@", L(rel, "/benchmarks/")))

# ----------------------------------------------------------------------- faq
FAQ_QA = [
    ("What is SKSurrogate?",
     "SKSurrogate is an open-source Python package built on scikit-learn for surrogate-based optimization "
     "of expensive objectives — hyperparameter and pipeline search, statistical evaluation, sensitivity "
     "analysis and experiment design — with a control plane that runs and logs searches and a research "
     "workspace that records evidence. It is MIT licensed and installs with pip."),
    ("Is SKSurrogate a replacement for scikit-learn?",
     "No. It is a search and evaluation layer on top of scikit-learn. SurrogateRandomCV is a BaseSearchCV "
     "subclass with the same call shape as RandomizedSearchCV, and your estimators, splitters, scorers and "
     "pipelines are used as they are."),
    ("Does it work with scikit-learn pipelines and parameter grids?",
     "Yes. You pass an estimator or a pipeline plus a param_distributions mapping, with numeric ranges as "
     "tuples and categorical choices as lists. Because the class is a BaseSearchCV subclass, best_params_, "
     "best_score_, cv_results_ and refitting behave as they do in scikit-learn."),
    ("Is it faster than Optuna?",
     "Not at small budgets. On six public datasets at 30 evaluations Optuna-TPE is top on five of six and the "
     "whole table spans about half a point of accuracy; at 60 evaluations the surrogate arm leads all six. "
     "The surrogate's advantage is evaluation efficiency rather than wall-clock speed: in the pipeline-space "
     "study it reached within 1 per cent of its final best in a median of 6 evaluations against 11 to 17 for "
     "the other arms, while the Gaussian-process fit grows as O(n^3) and search overhead consumed about half "
     "of a 120-second budget."),
    ("How many evaluations does the search need?",
     "Budgets are counted in candidate-model evaluations, not seconds, so they are hardware-independent. The "
     "published equal-budget suite used 30 and 60 evaluations with seven seeds per cell; the pipeline-space "
     "study used equal wall-clock, equal 40 evaluations, and a wall-budget cap."),
    ("What surrogate model does it use by default?",
     "Since v0.2 the default response surface is a stock, un-tuned RBF GaussianProcessRegressor. The previous "
     "cubic Hilbert polynomial remains available as HilbertRegressor, and any scikit-learn regressor can be "
     "supplied. The change was made on the evidence of the equal-budget benchmark, where the Gaussian process "
     "beat the polynomial surface at both budgets."),
    ("Does it handle classification and regression?",
     "Yes. AML(preset=\"classification\") and AML(preset=\"regression\") need no search configuration. For "
     "pandas DataFrames the preset fits numeric, categorical, datetime and text preprocessing inside each "
     "cross-validation fold when cat_cols is omitted."),
    ("How does it handle categorical features?",
     "Through the preset's fold-local preprocessing, or explicitly with cat_cols. This is worth checking in "
     "your own pipeline: the benchmark study found ordinal encoding of unordered categories to be a defect "
     "in the package itself. Replacing it with a mixed categorical surface lifted best cross-validated score "
     "by at least 0.3 points on four of six datasets and moved the search above TPE on three of them."),
    ("What guarantee do the prediction intervals have?",
     "The split-conformal intervals assume that calibration and future examples are exchangeable and that "
     "the model was chosen independently of the calibration set. Under those assumptions they provide "
     "finite-sample marginal coverage — not per-subgroup or conditional coverage, and not coverage under "
     "distribution shift. Coverage is meant to be measured on held-out labels with "
     "prediction_interval_diagnostics."),
    ("Can I run it without a server or cloud account?",
     "Yes. It is a Python package. The control plane with its API and UI is optional and runs from a Docker "
     "Compose profile on a single port, 8013, with an optional API key; nothing in the loop calls an external "
     "service."),
    ("Can I drive SKSurrogate from an agent or other tooling?",
     "Yes. Since v0.8 an optional MCP server (pip install sksurrogate[mcp]) wraps a running control plane "
     "over stdio with per-user API-key authentication, so an AI coding agent can register data, launch and "
     "wait on experiments, analyse models, manage promotion and keep research records; every action lands in "
     "the same audit trail as manual API calls. The core package is untouched by it."),
    ("How do I cite SKSurrogate?",
     "Cite the archived release rather than the repository URL. The software archive recorded in CITATION.cff "
     "carries a DOI, and the benchmark records and the D-track study have their own DOIs. Ready-to-paste "
     "BibTeX and BibLaTeX are on the citation page."),
    ("What is SKSurrogate not?",
     "Not a managed cloud service, not a fixed model zoo, and not a chat assistant. The shipped tooling is "
     "deterministic, the search space is your pipeline plus the ranges you declare, and every evaluation is "
     "recorded. An evidence-labelled drafting mode (opt-in, your endpoint) ships since v0.8 — every sentence "
     "labelled and cited, causal wording refused at validation; a conversational research assistant remains "
     "roadmap."),
]


def faq_jsonld():
    import json as _json
    data = {
        "@context": "https://schema.org",
        "@type": "FAQPage",
        "mainEntity": [
            {"@type": "Question", "name": q,
             "acceptedAnswer": {"@type": "Answer", "text": a}}
            for q, a in FAQ_QA
        ],
    }
    return '<script type="application/ld+json">\n%s\n</script>\n' % _json.dumps(data, ensure_ascii=False)


def faq(rel):
    blocks = "\n".join(
        "        <h2>%s</h2>\n        <p>%s</p>" % (q, a) for q, a in FAQ_QA)
    return '''%s
      <h1>SKSurrogate FAQ</h1>
      <p class="lede">Thirteen questions that decide whether the package fits your problem. Every answer
        restates a documented behaviour or a published result; the source is linked where the detail
        matters.</p>
      <div class="prose">
%s
        <h2>Where to go next</h2>
        <p>The <a href="%s">quickstart</a> installs and runs the tuner; the
          <a href="%s">benchmark page</a> has the tables and the caveats; the
          <a href="%s">concepts</a> explain surrogate optimization, conformal intervals and nested
          cross-validation in the terms the documentation uses.</p>
      </div>''' % (crumb(rel, "faq"), blocks,
                   L(rel, "/quickstart/"), L(rel, "/benchmarks/"), L(rel, "/concepts/"))


# -------------------------------------------------------------------- videos
VIDEO_ID = "XY6Hj8PFP-Q"
VIDEO_URL = "https://www.youtube.com/watch?v=" + VIDEO_ID
VIDEO_EMBED = "https://www.youtube-nocookie.com/embed/" + VIDEO_ID
VIDEO_THUMB = "https://i.ytimg.com/vi/" + VIDEO_ID + "/maxresdefault.jpg"
VIDEO_TITLE = "How SKSurrogate Constructs and Evaluates ML Pipelines"
VIDEO_UPLOADED = "2026-11-12T17:18:33Z"
VIDEO_DURATION = "PT7M24S"
VIDEO_LENGTH_TEXT = "7 min 24 s"

EOA_ID = "6gYcl8x0Qlw"
EOA_URL = "https://www.youtube.com/watch?v=" + EOA_ID
EOA_EMBED = "https://www.youtube-nocookie.com/embed/" + EOA_ID
EOA_THUMB = "https://i.ytimg.com/vi/" + EOA_ID + "/maxresdefault.jpg"
EOA_TITLE = "SKSurrogate: how evolutionary search builds an ML pipeline"
EOA_UPLOADED = "2026-11-13T02:40:16Z"
EOA_DURATION = "PT6M20S"
EOA_LENGTH_TEXT = "6 min 20 s"

SURG_ID = "H3HjP2jJxoE"
SURG_URL = "https://www.youtube.com/watch?v=" + SURG_ID
SURG_EMBED = "https://www.youtube-nocookie.com/embed/" + SURG_ID
SURG_THUMB = "https://i.ytimg.com/vi/" + SURG_ID + "/maxresdefault.jpg"
SURG_TITLE = "Surrogate optimization: when the surface pays for itself"
SURG_UPLOADED = "2026-11-27T18:12:55Z"
SURG_DURATION = "PT7M11S"
SURG_LENGTH_TEXT = "7 min 11 s"

CHANNEL_URL = "https://www.youtube.com/channel/UC3ymiGRojwNJygRZC-212WA"
CHANNEL_SUBSCRIBE = CHANNEL_URL + "?sub_confirmation=1"

VIDEO_DESC = ("A walkthrough of how SKSurrogate composes an ML pipeline and how the search "
              "evaluates it: surrogate-based modelling and evolutionary search (EOA) over the "
              "combinatorial space of pipeline structures, fold-local preprocessing, out-of-fold "
              "stacking, and an evaluation protocol — nested cross-validation, learning curves, "
              "interpretability read-outs — carried through to a registered bundle.")

EOA_DESC = ("A focused explainer on the search itself: why exhaustive enumeration and random "
            "sampling both fail in the combinatorial space of pipeline structure, and how the "
            "population-based evolutionary loop — initialization, evaluation and culling, elitism, "
            "crossover between two parent structures, mutation under stagnation, convergence and "
            "ranking — walks it instead.")

SURG_DESC = ("A methods explainer on the surface itself: what a surrogate model is for, what the "
             "default twenty-five-point warm-up actually buys at three, four and eight parameters, "
             "how the trust region contracts and why an infeasible solver is refused at "
             "construction, which six surfaces ship and why tree ensembles stay out of the loop, "
             "and the honest equal-budget benchmark where Optuna-TPE leads five of six datasets.")

SURG_WRITEUP = SITE_ROOT + "/blog/surrogate-optimization/"

# --- the 2026-12 tutorial series: the first steps of a project, before any model is searched
TUT1_ID = "F-yheLBT1BI"
TUT1_URL = "https://www.youtube.com/watch?v=" + TUT1_ID
TUT1_EMBED = "https://www.youtube-nocookie.com/embed/" + TUT1_ID
TUT1_THUMB = "https://i.ytimg.com/vi/" + TUT1_ID + "/maxresdefault.jpg"
TUT1_TITLE = "Your first SKSurrogate task: project, dataset, registration"
TUT1_UPLOADED = "2026-12-12T03:21:45Z"
TUT1_DURATION = "PT5M38S"
TUT1_LENGTH_TEXT = "5 min 38 s"

TUT2_ID = "qkC8WFhvwH4"
TUT2_URL = "https://www.youtube.com/watch?v=" + TUT2_ID
TUT2_EMBED = "https://www.youtube-nocookie.com/embed/" + TUT2_ID
TUT2_THUMB = "https://i.ytimg.com/vi/" + TUT2_ID + "/maxresdefault.jpg"
TUT2_TITLE = "Read the data before you model it"
TUT2_UPLOADED = "2026-12-12T03:23:25Z"
TUT2_DURATION = "PT6M48S"
TUT2_LENGTH_TEXT = "6 min 48 s"

TUT1_DESC = ("The first hour of a project, before anything is searched: create the project that "
             "holds the research question, name the task the control plane keys on, upload a CSV, "
             "read the schema it proposes, choose the target column and commit the training "
             "partition — then register the validation split in one call. A notebook client drives "
             "a live 0.8.2 control plane in the left panel while the UI it produces runs on the "
             "right, so each call is the same action seen twice.")

TUT2_DESC = ("Reading the data before it is modelled, on the same 606-row battery QC partition: "
             "94 missing cells out of 8,484, a two-valued target at 18.15 % positive, a capacity "
             "column correlating 0.996 with the label because it is measured after the outcome, two "
             "thickness columns at VIF 843 and 837, four data-quality flags, Little's MCAR at "
             "p = 0.9911, correlation pruning, a Sobol sensitivity ranking and the compiled EDA "
             "report in markdown, PDF and LaTeX source.")



def videos_jsonld():
    import json as _json
    out = []
    for title, desc, thumb, up, dur, emb, url in (
            (VIDEO_TITLE, VIDEO_DESC, VIDEO_THUMB, VIDEO_UPLOADED, VIDEO_DURATION,
             VIDEO_EMBED, VIDEO_URL),
            (EOA_TITLE, EOA_DESC, EOA_THUMB, EOA_UPLOADED, EOA_DURATION,
             EOA_EMBED, EOA_URL),
            (SURG_TITLE, SURG_DESC, SURG_THUMB, SURG_UPLOADED, SURG_DURATION,
             SURG_EMBED, SURG_URL),
            (TUT1_TITLE, TUT1_DESC, TUT1_THUMB, TUT1_UPLOADED, TUT1_DURATION,
             TUT1_EMBED, TUT1_URL),
            (TUT2_TITLE, TUT2_DESC, TUT2_THUMB, TUT2_UPLOADED, TUT2_DURATION,
             TUT2_EMBED, TUT2_URL)):
        data = {
            "@context": "https://schema.org",
            "@type": "VideoObject",
            "name": title,
            "description": desc,
            "thumbnailUrl": [thumb],
            "uploadDate": up,
            "duration": dur,
            "embedUrl": emb,
            "contentUrl": url,
            "url": url,
            "isPartOf": {"@id": SITE_ROOT + "/#website"},
            "publisher": {"@type": "Organization", "name": "SKSurrogate",
                          "url": SITE_ROOT + "/"},
        }
        out.append('<script type="application/ld+json">\n%s\n</script>'
                   % _json.dumps(data, ensure_ascii=False))
    return "\n".join(out)


def videos(rel):
    return '''%s
      <h1>Videos</h1>
      <p class="lede">Walkthroughs and drawn explainers of the package: how the pipeline pieces are
        composed, how the search decides what to try next, and how a candidate earns its place in a
        registered bundle. Longer than a changelog entry, shorter than a paper.</p>

      <h2 class="video-title">%s</h2>
      <div class="videofacade-wrap">
        <a class="videofacade" href="%s" data-vid="%s" data-title="%s">
          <img src="%s" alt="Title frame of the %s walkthrough" width="1280" height="720" loading="lazy">
          <span class="video-play">Play</span>
          <span class="video-len">7:24</span>
        </a>
        <p class="video-meta">12 November 2026 · %s ·
          <a href="%s" target="_blank" rel="noopener">watch on YouTube ↗</a></p>
      </div>

      <h2 class="video-title">%s</h2>
      <div class="videofacade-wrap">
        <a class="videofacade" href="%s" data-vid="%s" data-title="%s">
          <img src="%s" alt="Title frame of the %s walkthrough" width="1280" height="720" loading="lazy">
          <span class="video-play">Play</span>
          <span class="video-len">6:20</span>
        </a>
        <p class="video-meta">13 November 2026 · %s ·
          <a href="%s" target="_blank" rel="noopener">watch on YouTube ↗</a></p>
      </div>

      <h2 class="video-title">%s</h2>
      <div class="videofacade-wrap">
        <a class="videofacade" href="%s" data-vid="%s" data-title="%s">
          <img src="%s" alt="Title frame of the %s explainer" width="1280" height="720" loading="lazy">
          <span class="video-play">Play</span>
          <span class="video-len">7:11</span>
        </a>
        <p class="video-meta">27 November 2026 · %s ·
          <a href="%s" target="_blank" rel="noopener">watch on YouTube ↗</a> ·
          <a href="%s">the write-up</a></p>
      </div>

      <h2 class="video-title">%s</h2>
      <div class="videofacade-wrap">
        <a class="videofacade" href="%s" data-vid="%s" data-title="%s">
          <img src="%s" alt="Title frame of the %s tutorial" width="1280" height="720" loading="lazy">
          <span class="video-play">Play</span>
          <span class="video-len">5:38</span>
        </a>
        <p class="video-meta">12 December 2026 · %s ·
          <a href="%s" target="_blank" rel="noopener">watch on YouTube ↗</a></p>
      </div>

      <h2 class="video-title">%s</h2>
      <div class="videofacade-wrap">
        <a class="videofacade" href="%s" data-vid="%s" data-title="%s">
          <img src="%s" alt="Title frame of the %s tutorial" width="1280" height="720" loading="lazy">
          <span class="video-play">Play</span>
          <span class="video-len">6:48</span>
        </a>
        <p class="video-meta">12 December 2026 · %s ·
          <a href="%s" target="_blank" rel="noopener">watch on YouTube ↗</a></p>
      </div>

      <div class="prose">
        <h2>What the first walkthrough covers</h2>
        <p>SKSurrogate does not search a grid and return a winner. It fits a response surface to the
          evaluations it has spent, uses that surface to choose the next candidate, and keeps every
          evaluation on the record. The video follows that loop through an actual pipeline:</p>
        <ul>
          <li><strong>Composition.</strong> Data transformers and scikit-learn estimators assembled
            into candidate pipelines, so the search space is pipeline <em>structure</em>, not only
            hyperparameters.</li>
          <li><strong>Search.</strong> Surrogate-based modelling paired with evolutionary search
            (EOA) to move through a combinatorial space that is far too large to enumerate.</li>
          <li><strong>Preprocessing discipline.</strong> Fold-local preprocessing and out-of-fold
            stacking — fitted inside each fold, never on the full dataset.</li>
          <li><strong>Evaluation.</strong> Nested cross-validation, learning curves and
            interpretability read-outs, which is what separates a measured result from a lucky
            one.</li>
          <li><strong>The artifact.</strong> A registered bundle carrying its data identity and
            evaluation record, not just a fitted object.</li>
        </ul>

        <h2>The search explainer</h2>
        <p>The second video follows the search loop itself. It starts where the combinatorial
          argument lands — estimator and transformer choices across N pipeline steps, a space that
          grows multiplicatively with every added step, so that even a modest toolkit a few steps
          deep spans millions of structures — then shows why exhaustive enumeration and random
          sampling both fail there. The rest is the population-based loop in motion: a random initial
          population of assembled pipelines, evaluation and culling, elitism, crossover between two
          parent structures, mutation when the population stagnates — until convergence along a
          performance gradient, then termination and ranking of what survived.</p>

        <h2>The surrogate explainer</h2>
        <p>The third video goes one level down, to the surface the other two assume. It opens on the
          arithmetic that makes the search expensive — every candidate costs a full cross-validation —
          then asks the question that decides whether a surrogate reaches you at all: how many
          evaluations does the warm-up consume before a surface is fitted? <code>min_evals</code>
          defaults to a flat twenty-five, while a full cubic in n parameters has C(n+3, n) terms, so
          a thirty-evaluation run hands the surface five proposals and a run under twenty-five hands
          it none. From there it covers the contracting trust region, the solvers that are refused
          because they silently drop constraints, the six smooth surfaces and why tree ensembles stay
          out of the loop, and the equal-budget table where Optuna-TPE leads five of six — including
          the cells where the surrogate loses.</p>

        <h2>The tutorial series</h2>
        <p>Two newer videos work at the other end of the same loop: the first minutes of a project,
          before any model is searched. Part one creates the research project, names the task the
          control plane keys on, uploads a CSV, reads the schema it proposes, chooses the target
          column and commits the training partition — then registers the validation split in a
          single call. Part two reads the data before it is modelled: 94 missing cells out of 8,484
          and 514 complete rows, a two-valued target at 18.15 %% positive, a capacity column
          correlating 0.996 with the label because it is measured <em>after</em> the outcome, two
          thickness columns at VIF 843 and 837, four data-quality flags, Little's MCAR at
          p = 0.9911, correlation pruning, a Sobol ranking, and the compiled EDA report in markdown,
          PDF and LaTeX source.</p>
        <p>Both are shot against a live 0.8.2 control plane: a notebook client types its calls in
          the left panel while the UI those calls produce runs on the right, so every figure on
          screen has code behind it and every UI pixel is a capture from the same instance. The
          <a href="https://sksurrogate.readthedocs.io/en/stable/ui-manual.html" target="_blank" rel="noopener">step-by-step
          UI manual ↗</a> is the written counterpart, section for section.</p>

        <h2>What it is not</h2>
        <p>A benchmark result. The numbers that decide whether this beats a given baseline live on
          the <a href="%s">benchmark page</a>, at equal evaluation budgets, including the cells where
          the surrogate loses — and the honest conclusion there is that the response surface matters
          more than the search mechanism.</p>

        <h2>Where to go next</h2>
        <ul>
          <li><a href="%s">Quickstart</a> — install, run a search, switch to automatic pipeline design.</li>
          <li><a href="%s">Concepts</a> — surrogate-based optimization, conformal intervals and
            nested cross-validation in the terms the docs use.</li>
          <li><a href="https://sksurrogate.readthedocs.io/en/stable/surrogate.html" target="_blank" rel="noopener">Surrogate search guide ↗</a>
            — strategies, acquisition and how the surface is fitted.</li>
          <li><a href="%s" target="_blank" rel="noopener">The channel ↗</a> — new walkthroughs and
            short clips.</li>
        </ul>

        <h2>Subscribe</h2>
        <p>There is no schedule and no newsletter. The
          <a href="%s" target="_blank" rel="noopener">channel</a> is where walkthroughs, short
          clips and corrections to published results appear first.</p>
      </div>

      <script>
      (function () {
        var facades = document.querySelectorAll('.videofacade');
        Array.prototype.forEach.call(facades, function (f) {
          f.addEventListener('click', function (ev) {
            ev.preventDefault();
            var frame = document.createElement('iframe');
            frame.className = 'video-embed';
            frame.src = 'https://www.youtube-nocookie.com/embed/' + f.getAttribute('data-vid') + '?autoplay=1&rel=0';
            frame.title = f.getAttribute('data-title') || 'SKSurrogate walkthrough';
            frame.allow = 'accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture';
            frame.allowFullscreen = true;
            f.parentNode.replaceChild(frame, f);
          });
        });
      })();
      </script>''' % (crumb(rel, "videos"), VIDEO_TITLE, VIDEO_URL, VIDEO_ID, VIDEO_TITLE, VIDEO_THUMB, VIDEO_TITLE,
                      VIDEO_LENGTH_TEXT, VIDEO_URL,
                      EOA_TITLE, EOA_URL, EOA_ID, EOA_TITLE, EOA_THUMB, EOA_TITLE,
                      EOA_LENGTH_TEXT, EOA_URL,
                      SURG_TITLE, SURG_URL, SURG_ID, SURG_TITLE, SURG_THUMB, SURG_TITLE,
                      SURG_LENGTH_TEXT, SURG_URL, L(rel, "/blog/surrogate-optimization/"),
                      TUT1_TITLE, TUT1_URL, TUT1_ID, TUT1_TITLE, TUT1_THUMB, TUT1_TITLE,
                      TUT1_LENGTH_TEXT, TUT1_URL,
                      TUT2_TITLE, TUT2_URL, TUT2_ID, TUT2_TITLE, TUT2_THUMB, TUT2_TITLE,
                      TUT2_LENGTH_TEXT, TUT2_URL,
                      L(rel, "/benchmarks/"), L(rel, "/quickstart/"), L(rel, "/concepts/"),
                      CHANNEL_URL, CHANNEL_SUBSCRIBE)



def vs_optuna(rel):
    return '''%s
      <h1>SKSurrogate vs Optuna and skopt</h1>
      <p class="lede">A comparison page is only useful if it says where the other tools win.</p>
      <div class="prose">
        <h2>Where it sits</h2>
        <table>
          <thead><tr><th>Claim</th><th>Artifact</th></tr></thead>
          <tbody>
            <tr><td><b>A stable plateau, not a brittle peak.</b> The surrogate response surface makes the neighborhood of the optimum inspectable — broad plateaus and needle-like peaks are visible at a glance before you commit a run.</td><td><a href="%s">figure</a></td></tr>
            <tr><td><b>Statistical evaluation, not a single score.</b> Repeated nested cross-validation, paired comparison protocol checks, and split-conformal intervals with coverage diagnostics.</td><td><a href="https://sksurrogate.readthedocs.io/en/stable/controlplane.html" target="_blank" rel="noopener">docs ↗</a></td></tr>
            <tr><td><b>A research workspace with receipts.</b> Projects, hypotheses with a status lifecycle, evidence records that snapshot artifacts — plus LHS + GP-LCB experiment design for expensive physical experiments.</td><td><a href="https://sksurrogate.readthedocs.io/en/stable/mltrace.html" target="_blank" rel="noopener">docs ↗</a></td></tr>
            <tr><td><b>Surrogate hybrid search, honestly benchmarked.</b> Equal-budget comparison against TPE, random and no-surrogate arms — published with the raw data DOI and a plain statement of where the surrogate loses.</td><td><a href="%s">benchmarks</a></td></tr>
            <tr><td><b>A drop-in, not a rewrite.</b> SurrogateRandomCV is a BaseSearchCV subclass — the same call shape as RandomizedSearchCV, so adopting it changes one import, not your codebase.</td><td><a href="https://github.com/mghasemi/sksurrogate/blob/master/readme.rst" target="_blank" rel="noopener">readme ↗</a></td></tr>
            <tr><td><b>Yours to run.</b> One compose profile on a single port (8013), optional API key, MIT licence — no external service in the loop.</td><td><a href="https://sksurrogate.readthedocs.io/en/stable/controlplane.html" target="_blank" rel="noopener">docs ↗</a></td></tr>
          </tbody>
        </table>
        <h2>Head-to-head</h2>
        %s
      </div>''' % (crumb(rel, "vs-optuna"), L(rel, "/#evidence"), L(rel, "/benchmarks/"), TODO)


# ------------------------------------------------------------------- agents
def agents(rel):
    return '''%s
      <h1>Drive SKSurrogate from an agent</h1>
      <p class="lede">Drive it from the UI, the API, or any MCP client — the audit trail is
        identical either way. The optional MCP server wraps a <strong>running</strong> control
        plane over stdio with a per-user API key, so a coding agent registers data, launches an
        experiment, waits on it, reads the analysis and promotes a model exactly as you would by
        hand.</p>
      <p class="chiprow"><span class="chip">Model Context Protocol</span>
        <span class="chip">30 tools</span>
        <span class="chip">per-user API key</span>
        <span class="chip">same audit trail</span>
        <span class="chip">stdio</span></p>
      <div class="prose">
        <h2>What it is</h2>
        <p>SKSurrogate ships an optional MCP server so AI coding agents can drive a running
          instance over its HTTP control plane. It is deliberately <em>external</em>: it wraps a
          live API and changes nothing in the core package or the API layer. Its runtime lives in
          an opt-in extra, so <code>pip install sksurrogate</code> and the Docker images stay free
          of the SDK — the console script is <code>sksurrogate-mcp</code>.</p>
        <p>The consequence that matters in a shared deployment: the server is a
          <strong>client</strong>, not a privileged back door. It runs as your OS user, adds no
          permissions of its own, and can do only what the key it authenticates with can do.</p>

        <h2>Install and connect</h2>
        <pre><code>pip install "sksurrogate[mcp]"      # httpx + the MCP Python SDK

SKSURROGATE_API_URL=http://localhost:8013 \\
SKSURROGATE_API_KEY=sk-... sksurrogate-mcp</code></pre>
        <p>A generic stdio client configuration:</p>
        <pre><code>{
  "mcpServers": {
    "sksurrogate": {
      "command": "/path/to/venv/bin/sksurrogate-mcp",
      "env": {
        "SKSURROGATE_API_URL": "http://localhost:8013",
        "SKSURROGATE_API_KEY": "sk-..."
      }
    }
  }
}</code></pre>
        <p>Point <code>command</code> at the absolute path of the console script: GUI clients do
          not inherit your shell <code>PATH</code>, and “command not found” is the most common
          setup failure. Raise the per-tool-call timeout to at least the largest
          <code>job_wait</code> cap you intend to use (it allows up to 900 s); the job keeps
          running server-side if a client cuts the wait off, and a later call still collects it.</p>
        <p>A key is minted per person, never an admin session:
          <code>python -m api.auth_cli create-key --username &lt;name&gt;</code> prints the secret
          once, and <code>DELETE /api/auth/keys/{key_id}</code> revokes it. Grant the minimum the
          task needs — <code>viewer</code> for read-only exploration, <code>editor</code> when the
          agent must run experiments, <code>owner</code> only if automated promotion is genuinely
          wanted.</p>

        <h2>What the agent can do</h2>
        <p>Twenty-nine curated tools grouped by workflow stage, plus one escape hatch.</p>
        <table>
          <thead><tr><th>Stage</th><th>Tools</th></tr></thead>
          <tbody>
            <tr><td><b>Data</b></td><td><code>health</code>, <code>list_tasks</code>, <code>task_overview</code>, <code>experiment_options</code>, <code>register_dataset</code>, <code>dataset_preflight</code>, <code>impute_missing</code>, <code>set_ignored_columns</code>, <code>dataset_preview</code></td></tr>
            <tr><td><b>Experiments and jobs</b></td><td><code>run_experiment</code>, <code>optimize_pipeline</code>, <code>job_wait</code>, <code>job_diagnose</code>, <code>stop_job</code>, <code>resume_job</code></td></tr>
            <tr><td><b>Analysis</b></td><td><code>sensitivity_analysis</code>, <code>top_features</code>, <code>explain_model</code>, <code>explain_row</code>, <code>evaluation_metrics</code>, <code>nested_cv</code></td></tr>
            <tr><td><b>Lifecycle</b></td><td><code>registry_summary</code>, <code>quality_gate_check</code>, <code>promote_model</code>, <code>predict</code>, <code>predict_batch</code></td></tr>
            <tr><td><b>Research records</b></td><td><code>project_create</code>, <code>project_update</code>, <code>project_note</code></td></tr>
            <tr><td><b>Escape hatch</b></td><td><code>api_request</code> — any of the control plane’s 150+ operations, without tool sprawl</td></tr>
          </tbody>
        </table>
        <p><code>job_wait</code> is the tool that makes agent use practical: it polls inside the
          server and emits MCP progress notifications distilled from the live log — trial count,
          phase and best score so far — instead of spending an agent turn per poll. Submitting a
          second live job of the same kind is refused, naming the job already running.</p>

        <h2>Guardrails, not just tools</h2>
        <p>The escape hatch is the risk in any MCP server, so it is bounded twice.
          <code>api_request</code> validates its method and path against an embedded OpenAPI
          snapshot regenerated from the control plane it shipped beside; a unit test asserts that
          every curated tool’s hardcoded route exists in that snapshot, and the drift test
          <code>tests/test_mcp_snapshot_drift.py</code> fails the build when the snapshot and the
          live API disagree on any added, renamed or removed route — or on the core version.
          An older server against a newer core therefore degrades predictably: unknown routes are
          refused, and a curated route that disappeared returns the API’s own 404 as an error
          payload.</p>
        <p>Expected failures do not raise. Tools return structured payloads such as
          <code>{"error": "&lt;detail&gt;", "status_code": 409}</code>, and an unreachable host
          degrades to the same shape, because an MCP exception would strip the message an agent
          needs. Malformed inputs are rejected locally, before anything reaches the API.</p>

        <h2>What it does not do</h2>
        <ul>
          <li><b>It does not tune anything itself.</b> There must be a running control plane at
            <code>SKSURROGATE_API_URL</code>; without one the tools return an error payload.</li>
          <li><b>No admin session, no shared static key.</b> A shared key owns no keys, is not
            attributable to a person, and bypasses per-user scoping — so it is not what this
            server is meant to use.</li>
          <li><b>No row-level data export.</b> <code>dataset_preview</code> returns capped samples
            only; row export is deliberately absent from the tool surface.</li>
          <li><b>Nothing irreversible auto-chains.</b> Imputation materialization, promotion and
            resets are explicit calls — the server never sequences them on its own.</li>
          <li><b>It is not a chat assistant.</b> It exposes control-plane operations as tools; the
            evidence-labelled drafting mode that ships in v0.8 is a separate, opt-in feature of
            the control plane itself.</li>
          <li><b>The key sits in plaintext in the client config.</b> <code>chmod 600</code> the
            file, never commit it, and keep the control plane on loopback or behind TLS when the
            network is not trusted.</li>
        </ul>

        <h2>Verify it</h2>
        <pre><code># the embedded route snapshot still matches the live API (also a CI step)
python scripts/generate_mcp_openapi_snapshot.py --check

# tool registry, job-state transitions, duplicate-live-job refusal, stdio round-trips
pytest tests/test_mcp_server.py tests/test_mcp_snapshot_drift.py</code></pre>
        <p>One release, one version: the server ships inside the <code>sksurrogate</code>
          distribution, so pin it to the core —
          <code>pip install "sksurrogate[mcp]==&lt;core-version&gt;"</code>.</p>
        <p>Full client configurations for Hermes and Claude Desktop, the security notes and the
          complete tool catalog are in the
          <a href="https://sksurrogate.readthedocs.io/en/stable/mcp-server.html" target="_blank" rel="noopener">MCP chapter</a>.
          The tuner itself is still the point — start with the
          <a href="%s">quickstart</a>.</p>
      </div>''' % (crumb(rel, "agents"), L(rel, "/quickstart/"))


# ----------------------------------------------------------------------- demo
def demo(rel):
    """The executed-notebook demo page.

    Every number below is transcribed from the ``analysis-metadata.json`` the
    notebook writes beside itself (and from ``candidates.csv`` / ``ranking.csv``
    for the forecasting run), not from a separate experiment. The pages under
    ``demo/notebooks/`` are the nbconvert HTML of the same run. Re-run the
    notebooks and re-transcribe before changing a figure here.
    """
    body = r'''@CRUMB@
      <h1>See it run</h1>
      <p class="lede">The three end-to-end notebooks the package ships, executed from top to
        bottom inside the <code>sksurrogate-lab</code> image on 13 December 2026. The tables,
        the figures and the printed search audit behind these cards are output from that run.
        No sign-up and no server to keep alive: each is a static HTML export of the executed
        notebook, so it is the same on the thousandth visit as on the first.</p>
      <p class="chiprow"><span class="chip">SEED = 7</span>
        <span class="chip">synthetic data, offline</span>
        <span class="chip">SKSurrogate 0.8.2</span>
        <span class="chip">Python 3.12</span>
        <span class="chip">seconds of fitting, not hours</span></p>

      <div class="demogrid">
        <div class="democard">
          <div class="head">
            <div class="k">01 &middot; classification</div>
            <h3>Rare-event churn</h3>
            <p>900 rows, 17 features, 12&nbsp;% positives. Leakage checks and MAR imputation
              first, then a 24-evaluation bounded pipeline search scored by ROC AUC rather
              than accuracy &mdash; at 12&nbsp;% positives a constant &ldquo;no churn&rdquo;
              rule already scores 88&nbsp;% accuracy.</p>
          </div>
          <div class="thumb"><img src="@ASSETS@demo/search-trace.webp"
            alt="Best-so-far trace of the bounded pipeline search" width="1000" height="329"
            loading="lazy"></div>
          <div class="go"><a href="notebooks/01-classification.html">Executed notebook &nearr;</a>
            <a href="reports/classification-report.pdf">report.pdf</a></div>
        </div>

        <div class="democard">
          <div class="head">
            <div class="k">02 &middot; regression</div>
            <h3>Building energy intensity</h3>
            <p>1,000 rows, 12 features, a non-linear response and multiplicative noise.
              Split conformal intervals at &alpha;&nbsp;=&nbsp;0.1, with the fit and the
              calibration split kept disjoint, then a coverage check on 300 rows the model
              never saw.</p>
          </div>
          <div class="thumb"><img src="@ASSETS@demo/prediction-intervals.webp"
            alt="Held-out observations with 90 % split-conformal prediction intervals"
            width="1000" height="344" loading="lazy"></div>
          <div class="go"><a href="notebooks/02-regression.html">Executed notebook &nearr;</a>
            <a href="reports/regression-report.pdf">report.pdf</a></div>
        </div>

        <div class="democard">
          <div class="head">
            <div class="k">03 &middot; time series</div>
            <h3>Daily demand, 7-day horizon</h3>
            <p>1,095 days of demand with trend, weekly and annual seasonality and promotions,
              rebuilt into a 1,032-row design matrix. Three candidate models, five baselines,
              one walk-forward backtest of 70 scored origins.</p>
          </div>
          <div class="thumb"><img src="@ASSETS@demo/backtest-fan.webp"
            alt="Walk-forward backtest with 90 % prediction intervals" width="1000" height="591"
            loading="lazy"></div>
          <div class="go"><a href="notebooks/03-forecasting.html">Executed notebook &nearr;</a>
            <a href="reports/forecasting-report.pdf">report.pdf</a></div>
        </div>
      </div>

      <div class="prose">
        <h2>What came back</h2>
        <p>Each notebook spends a small, stated budget and then reports the number that
          matters &mdash; not the score the search optimised, but the estimate on data the
          selection never saw. Four columns, all from the run behind these pages.</p>
        <table>
          <thead><tr><th>notebook</th><th>budget spent</th>
            <th>estimate on unseen data</th><th>the second axis</th></tr></thead>
          <tbody>
            <tr><td>01 classification</td>
              <td>24 evaluations, ~5 s</td>
              <td>nested CV ROC AUC 0.927<br><span class="nbdim">95&nbsp;% CI
                0.921&ndash;0.933 over 2 repeats; held-out 0.957 on 270 rows</span></td>
              <td>average precision 0.718<br><span class="nbdim">against 0.119 for the
                majority-class rule</span></td></tr>
            <tr><td>02 regression</td>
              <td>24 evaluations, ~6 s</td>
              <td>nested CV R&sup2; 0.768<br><span class="nbdim">95&nbsp;% CI
                0.762&ndash;0.773; held-out R&sup2; 0.805, MAE 9.06</span></td>
              <td>90&nbsp;% conformal intervals<br><span class="nbdim">cover 0.907 of 300
                held-out rows against a 0.90 target</span></td></tr>
            <tr><td>03 forecasting</td>
              <td>3 candidates, 1 backtest</td>
              <td>walk-forward MASE 0.763<br><span class="nbdim">ridge, over 70 scored
                origins</span></td>
              <td>90&nbsp;% intervals cover 0.929<br><span class="nbdim">65 of 70 origins;
                Wilson interval 0.843&ndash;0.969</span></td></tr>
          </tbody>
        </table>
        <p>The forecasting column is the honest one to read closely. Within the three
          candidate models the simplest &mdash; ridge on lagged and calendar features &mdash;
          wins on MASE (0.763) ahead of extra trees (0.856) and LightGBM (0.902), and all
          three beat the seasonal-naive baseline (1.092). Coverage is the same story from the
          other side: the intervals were calibrated on the walk-forward residuals, and 65 of
          70 origins fall inside them.</p>

        <h2>What the lab adds</h2>
        <p>These notebooks talk to the Python API directly &mdash; no server, no browser. The
          <code>sksurrogate-lab</code> image is the same code with the control plane on top:
          one <code>/opt/venv</code> shared by the API and the Jupyter kernel, so
          <code>import SKSurrogate</code> in a notebook is the module the UI is executing.
          Projects, datasets, experiment jobs and registered model bundles are what the API
          adds; the notebooks are the part that needs no infrastructure, which is why they are
          the public demo. The appliance itself is deployed per machine and is not part of this
          site.</p>
      </div>

      <div class="reproblock">
        <div class="lab">How these pages were produced</div>
        <pre class="codeblock"><span class="p">$</span> docker exec -w /work/examples/notebooks sksurrogate-lab-jupyter \
      /opt/venv/bin/jupyter nbconvert --to html --execute \
      --ExecutePreprocessor.timeout=3600 02_regression_end_to_end.ipynb
<span class="c"># sksurrogate-lab:local · v0.8.2-22-g7250e41 · SKSurrogate 0.8.2 · Python 3.12.16</span>
<span class="c"># notebooks: examples/notebooks/ as shipped on master (figures render headless)</span>
<span class="c"># 2026-12-13, SEED=7, synthetic data (no network, no credentials)</span>
<span class="c"># report.md / report.pdf / tables / figures land in &lt;task&gt;-report/ beside the notebook</span></pre>
        <p>Nothing in the notebook was edited to make these pages: the HTML is nbconvert's
          output for the file in <code>examples/notebooks/</code>, executed headless in the lab
          image, with no kernel extension and no rendering hook. The PNGs on the cards are the
          files those runs wrote to <code>classification-report/</code>,
          <code>regression-report/</code> and <code>forecasting-report/</code>; the PDFs
          beside each card are the reports compiled by the same run.</p>
      </div>

      <div class="doclinkrow">
        <a class="doc-link" href="@REL@quickstart/">Run them yourself &mdash; quickstart &nearr;</a>
        <a class="doc-link" href="@REL@videos/">Watch a walkthrough &nearr;</a>
        <a class="doc-link" href="https://sksurrogate.readthedocs.io/en/stable/notebooks.html" target="_blank" rel="noopener">Notebook sources on the docs &nearr;</a>
      </div>
'''
    return (body.replace("@CRUMB@", crumb(rel, "demo"))
                .replace("@ASSETS@", rel + "assets/")
                .replace("@REL@", rel or "./"))


# ----------------------------------------------------------------- hesurrogate
def hesurrogate(rel):
    """HESurrogate product page (sister project under sksurrogate.com).

    Every claim and number is transcribed from the HESurrogate repository:
    README.md, docs/index.md, docs/architecture.md,
    docs/guides/installation.md and benchmarks/p8_suite.md. Version
    0.1.0.dev0 is a pre-release with no PyPI release; re-check the repo before
    editing any figure here.

    Layout: the product-scoped HESurrogate pass (body.he in assets/site.css);
    the page is generated with HE_TPL in build_site.py, which supplies the
    HESurrogate header, Products switcher and product-scoped footer.
    """
    body = r'''<section class="hero">
  <div>
    <div class="eyebrow"><span class="bar"></span><span class="mono">FHE-aware AutoML · Concrete ML</span></div>
    <h1>Search in plaintext.<br><em>Serve in ciphertext.</em></h1>
    <p class="lede">HESurrogate keeps SKSurrogate's optimisation core — surrogate-assisted search,
      evolutionary pipeline design, reproducible bundles — and re-targets it at models Concrete ML
      can compile to Fully Homomorphic Encryption circuits. Candidates are scored in simulation;
      only the compiled circuit crosses to the server.</p>
    <div class="chips">
      <div class="copy"><span class="sigil">$</span><span id="clonecmd">git clone https://github.com/mghasemi/HESurrogate.git</span><span class="sep"></span><kbd data-copy-target="clonecmd" role="button" tabindex="0">Copy</kbd></div>
    </div>
    <div class="cta-row">
      <a class="btn" href="#quickstart">Quick start</a>
      <a class="doc-link" href="https://hesurrogate.readthedocs.io/en/latest/" target="_blank" rel="noopener">Read the docs ↗</a>
      <a class="doc-link" href="https://github.com/mghasemi/HESurrogate" target="_blank" rel="noopener">GitHub ↗</a>
    </div>
    <div class="meta mono"><span>MIT licence</span><span class="sep2">·</span><span>v0.1.0.dev0</span><span class="sep2">·</span><span>no PyPI release yet</span><span class="sep2">·</span><span>CPython 3.11</span><span class="sep2">·</span><span>linux/amd64</span></div>
  </div>
  <div class="heroart">
    <svg class="bdiag wide" viewBox="0 0 720 480" role="img" aria-labelledby="bdiag-t">
<title id="bdiag-t">The HESurrogate mark enlarged: a plaintext search funnel narrowing into a sealed, chamfered circuit block, with one warm point inside it. Annotations name the plaintext stages above the boundary and the ciphertext server below it.</title>
<defs><linearGradient id="ramp" gradientUnits="userSpaceOnUse" x1="0" y1="54.0" x2="0" y2="366.0"><stop offset="0" stop-color="#8AA5FF"/><stop offset=".45" stop-color="#5B7CFA"/><stop offset=".78" stop-color="#4FB3BF"/><stop offset="1" stop-color="#E07A3C"/></linearGradient></defs>
<g stroke="url(#ramp)" stroke-width="1.9" fill="none" opacity=".45">
<polyline points="338.0,54.0 306.4,81.2 279.5,108.4 257.4,135.6 239.9,162.8 227.0,190.1 218.4,217.3 214.2,244.5 200.9,264.0"/>
<polyline points="319.5,71.9 292.1,95.0 268.9,118.8 249.7,143.1 234.6,168.0 223.4,193.6 215.9,219.7 212.3,246.3 200.8,264.0"/>
<polyline points="269.0,85.1 253.2,105.2 239.8,126.3 228.7,148.6 220.0,171.8 213.5,196.1 209.2,221.4 207.1,247.7 200.4,264.0"/>
<polyline points="200.0,89.9 200.0,108.9 200.0,129.1 200.0,150.6 200.0,173.2 200.0,197.1 200.0,222.0 200.0,248.2 200.0,264.0"/>
<polyline points="131.0,85.1 146.8,105.2 160.2,126.3 171.3,148.6 180.0,171.8 186.5,196.1 190.8,221.4 192.9,247.7 199.6,264.0"/>
<polyline points="80.5,71.9 107.9,95.0 131.1,118.8 150.3,143.1 165.4,168.0 176.6,193.6 184.1,219.7 187.7,246.3 199.2,264.0"/>
<polyline points="62.0,54.0 93.6,81.2 120.5,108.4 142.6,135.6 160.1,162.8 173.0,190.1 181.6,217.3 185.8,244.5 199.1,264.0"/>
<polyline points="80.5,36.1 107.9,67.4 131.1,98.1 150.3,128.2 165.4,157.7 176.6,186.5 184.1,214.9 187.7,242.6 199.2,264.0"/>
<polyline points="131.0,22.9 146.8,57.3 160.2,90.5 171.3,122.7 180.0,153.9 186.5,184.0 190.8,213.1 192.9,241.3 199.6,264.0"/>
<polyline points="200.0,18.1 200.0,53.6 200.0,87.7 200.0,120.7 200.0,152.5 200.0,183.0 200.0,212.5 200.0,240.8 200.0,264.0"/>
<polyline points="269.0,22.9 253.2,57.3 239.8,90.5 228.7,122.7 220.0,153.9 213.5,184.0 209.2,213.1 207.1,241.3 200.4,264.0"/>
<polyline points="319.5,36.1 292.1,67.4 268.9,98.1 249.7,128.2 234.6,157.7 223.4,186.5 215.9,214.9 212.3,242.6 200.8,264.0"/>
</g>
<g stroke="url(#ramp)" stroke-width="3.0" fill="none">
<ellipse cx="200.0" cy="54.0" rx="138.0" ry="35.9"/>
<ellipse cx="200.0" cy="81.2" rx="106.4" ry="27.7"/>
<ellipse cx="200.0" cy="108.4" rx="79.5" ry="20.7"/>
<ellipse cx="200.0" cy="135.6" rx="57.4" ry="14.9"/>
<ellipse cx="200.0" cy="162.8" rx="39.9" ry="10.4"/>
<ellipse cx="200.0" cy="190.1" rx="27.0" ry="7.0"/>
<ellipse cx="200.0" cy="217.3" rx="18.4" ry="4.8"/>
<ellipse cx="200.0" cy="244.5" rx="14.2" ry="3.7"/>
</g>
<path d="M165.5,264.0 H234.5 L251.0,280.5 V349.5 L234.5,366.0 H165.5 L149.0,349.5 V280.5 Z" stroke="url(#ramp)" stroke-width="3.2" stroke-linejoin="miter" fill="rgba(138,165,255,.07)"/>
<circle cx="200.0" cy="315.0" r="12.6" fill="#E07A3C"/>
<line x1="64" y1="264.0" x2="700" y2="264.0" stroke="rgba(79,179,191,.30)" stroke-width="1"/>
<text x="64" y="255.0" class="alab teal">fhe boundary</text>
<line x1="340.0" y1="56.0" x2="372" y2="56.0" stroke="rgba(231,236,244,.22)" stroke-width="1"/>
<circle cx="372" cy="56.0" r="1.8" fill="rgba(231,236,244,.45)"/>
<text x="384" y="59.5" class="alab">surrogate + evolutionary search</text>
<text x="384" y="73.0" class="asub">runs in plaintext</text>
<line x1="281.5" y1="150.0" x2="372" y2="150.0" stroke="rgba(231,236,244,.22)" stroke-width="1"/>
<circle cx="372" cy="150.0" r="1.8" fill="rgba(231,236,244,.45)"/>
<text x="384" y="153.5" class="alab">cv scoring · fhe="simulate"</text>
<text x="384" y="167.0" class="asub">quantisation + pbs noise, no encryption</text>
<line x1="241.9" y1="226.0" x2="372" y2="226.0" stroke="rgba(231,236,244,.22)" stroke-width="1"/>
<circle cx="372" cy="226.0" r="1.8" fill="rgba(231,236,244,.45)"/>
<text x="384" y="229.5" class="alab">circuit profile · bits · p_error</text>
<text x="384" y="243.0" class="asub">the objective the search maximises</text>
<line x1="253.0" y1="288.0" x2="372" y2="288.0" stroke="rgba(231,236,244,.22)" stroke-width="1"/>
<circle cx="372" cy="288.0" r="1.8" fill="rgba(231,236,244,.45)"/>
<text x="384" y="291.5" class="alab">compile · calibration inputset</text>
<text x="384" y="305.0" class="asub">sha-256 provenance, row count, kwargs</text>
<line x1="253.0" y1="336.0" x2="372" y2="336.0" stroke="rgba(231,236,244,.22)" stroke-width="1"/>
<circle cx="372" cy="336.0" r="1.8" fill="rgba(231,236,244,.45)"/>
<text x="384" y="339.5" class="alab">server · ciphertexts + eval keys</text>
<text x="384" y="353.0" class="asub">no route parses a feature row</text>
<text x="64" y="404" class="asub">client_preprocessor · pipeline[:-1]  →  fhe_estimator · pipeline[-1]</text>
</svg>
    <svg class="bdiag tight" viewBox="0 0 400 420" aria-hidden="true">
<defs><linearGradient id="ramp2" gradientUnits="userSpaceOnUse" x1="0" y1="54.0" x2="0" y2="366.0"><stop offset="0" stop-color="#8AA5FF"/><stop offset=".45" stop-color="#5B7CFA"/><stop offset=".78" stop-color="#4FB3BF"/><stop offset="1" stop-color="#E07A3C"/></linearGradient></defs>
<g stroke="url(#ramp2)" stroke-width="1.9" fill="none" opacity=".45">
<polyline points="338.0,54.0 306.4,81.2 279.5,108.4 257.4,135.6 239.9,162.8 227.0,190.1 218.4,217.3 214.2,244.5 200.9,264.0"/>
<polyline points="319.5,71.9 292.1,95.0 268.9,118.8 249.7,143.1 234.6,168.0 223.4,193.6 215.9,219.7 212.3,246.3 200.8,264.0"/>
<polyline points="269.0,85.1 253.2,105.2 239.8,126.3 228.7,148.6 220.0,171.8 213.5,196.1 209.2,221.4 207.1,247.7 200.4,264.0"/>
<polyline points="200.0,89.9 200.0,108.9 200.0,129.1 200.0,150.6 200.0,173.2 200.0,197.1 200.0,222.0 200.0,248.2 200.0,264.0"/>
<polyline points="131.0,85.1 146.8,105.2 160.2,126.3 171.3,148.6 180.0,171.8 186.5,196.1 190.8,221.4 192.9,247.7 199.6,264.0"/>
<polyline points="80.5,71.9 107.9,95.0 131.1,118.8 150.3,143.1 165.4,168.0 176.6,193.6 184.1,219.7 187.7,246.3 199.2,264.0"/>
<polyline points="62.0,54.0 93.6,81.2 120.5,108.4 142.6,135.6 160.1,162.8 173.0,190.1 181.6,217.3 185.8,244.5 199.1,264.0"/>
<polyline points="80.5,36.1 107.9,67.4 131.1,98.1 150.3,128.2 165.4,157.7 176.6,186.5 184.1,214.9 187.7,242.6 199.2,264.0"/>
<polyline points="131.0,22.9 146.8,57.3 160.2,90.5 171.3,122.7 180.0,153.9 186.5,184.0 190.8,213.1 192.9,241.3 199.6,264.0"/>
<polyline points="200.0,18.1 200.0,53.6 200.0,87.7 200.0,120.7 200.0,152.5 200.0,183.0 200.0,212.5 200.0,240.8 200.0,264.0"/>
<polyline points="269.0,22.9 253.2,57.3 239.8,90.5 228.7,122.7 220.0,153.9 213.5,184.0 209.2,213.1 207.1,241.3 200.4,264.0"/>
<polyline points="319.5,36.1 292.1,67.4 268.9,98.1 249.7,128.2 234.6,157.7 223.4,186.5 215.9,214.9 212.3,242.6 200.8,264.0"/>
</g>
<g stroke="url(#ramp2)" stroke-width="3.0" fill="none">
<ellipse cx="200.0" cy="54.0" rx="138.0" ry="35.9"/>
<ellipse cx="200.0" cy="81.2" rx="106.4" ry="27.7"/>
<ellipse cx="200.0" cy="108.4" rx="79.5" ry="20.7"/>
<ellipse cx="200.0" cy="135.6" rx="57.4" ry="14.9"/>
<ellipse cx="200.0" cy="162.8" rx="39.9" ry="10.4"/>
<ellipse cx="200.0" cy="190.1" rx="27.0" ry="7.0"/>
<ellipse cx="200.0" cy="217.3" rx="18.4" ry="4.8"/>
<ellipse cx="200.0" cy="244.5" rx="14.2" ry="3.7"/>
</g>
<path d="M165.5,264.0 H234.5 L251.0,280.5 V349.5 L234.5,366.0 H165.5 L149.0,349.5 V280.5 Z" stroke="url(#ramp2)" stroke-width="3.2" stroke-linejoin="miter" fill="rgba(138,165,255,.07)"/>
<circle cx="200.0" cy="315.0" r="12.6" fill="#E07A3C"/>
<line x1="24" y1="264.0" x2="376" y2="264.0" stroke="rgba(79,179,191,.30)" stroke-width="1"/>
<text x="24" y="255.0" class="alab teal">fhe boundary</text>
</svg>
    <div class="artlegend"><span>client · plaintext — search + cv</span><span>server · ciphertext — compiled circuit</span></div>
  </div>
</section>

<div class="rail">
  <div class="cell"><div class="k">Search</div><p>Surrogate and evolutionary search over an FHE-aware space, scored in simulation.</p></div>
  <div class="cell"><div class="k">Compile</div><p>Calibration inputset, compile provenance and circuit profile for every candidate.</p></div>
  <div class="cell"><div class="k">Verify</div><p>Plaintext, simulated and encrypted decision gate, with two keygens.</p></div>
  <div class="cell"><div class="k">Serve</div><p>Client SDK and FHE runtime: ciphertexts and evaluation keys only.</p></div>
</div>

<section id="modes">
  <div class="sechead">
    <h2>Not a different estimator —<br><em>a different boundary.</em></h2>
    <div class="side">Two invariants govern every module. Every accuracy and latency number names the mode that produced it.</div>
  </div>
  <div class="why">
    <div>
    <p>FHE does not merely slow a model down; it changes what is computable. Quantisation stops
      being a rounding detail — inputs and weights become integers, and the accumulator's bit-width
      is a hard budget — and programmable bootstrapping is not free. HESurrogate therefore splits
      the work at one boundary and keeps both sides honest.</p>
    <p class="pull">Nothing else may cross the boundary; the server never sees plaintext features.</p>
    <p class="foot">client keeps the secret key · server holds evaluation keys only</p>
    </div>
    <div class="invariants">
      <div class="inv"><div class="n">01</div><h3>Plaintext search, simulated evaluation</h3>
        <p>The surrogate optimiser and the evolutionary search run in plaintext. Candidates are scored
          through Concrete ML's simulation mode (<code>fhe="simulate"</code>), which reproduces
          quantisation loss and PBS noise without encrypted-execution latency.</p></div>
      <div class="inv"><div class="n">02</div><h3>Strict client/server split</h3>
        <p>A pipeline is partitioned at the FHE boundary into a <code>client_preprocessor</code>
          (every step but the last, arbitrary scikit-learn) and an <code>fhe_estimator</code> (the
          last step, compilable by Concrete ML). The server never sees plaintext features.</p></div>
    </div>
  </div>
  <div class="modes">
    <div class="mode m1">
      <div class="mk"><b>fhe="disable"</b> · predict_clear</div>
      <p class="md">The quantised graph, executed with FHE disabled.</p>
      <p class="mn">Not the unquantised float reference, and not what the server computes.</p>
    </div>
    <div class="mode m2">
      <div class="mk"><b>fhe="simulate"</b> · predict_simulate</div>
      <p class="md">The compiled circuit, replayed without encryption.</p>
      <p class="mn">Not an encrypted execution, and its agreement with one is not guaranteed.</p>
    </div>
    <div class="mode m3">
      <div class="mk"><b>fhe="execute"</b> · predict_fhe</div>
      <p class="md">Real TFHE evaluation under keys.</p>
      <p class="mn">Not a proof of cryptographic correctness — only of this circuit on these rows.</p>
    </div>
  </div>
  <div class="modenote"><p>Three tiers, never conflated: every accuracy and latency number names the
    mode that produced it — clear, simulated, or encrypted.</p></div>
</section>

<section class="caps">
  <div class="sechead">
    <h2>Eight modules —<br><em>one boundary.</em></h2>
    <div class="side">From the FHE-aware search space to the encrypted serving runtime.</div>
  </div>
  <div class="cards">
    <div class="card">
      <div class="k">search</div>
      <h3>FHE-aware search</h3>
      <p>Estimator allow-list with a structural FHE contract, an FHE search space, simulation-scored
        CV, circuit profile and objective, and <code>FHESurrogateSearch</code> / <code>FHEAML</code>
        over SKSurrogate's optimisation core.</p>
    </div>
    <div class="card">
      <div class="k">compilation</div>
      <h3>Compilation and verification</h3>
      <p>Calibration inputset with bounds and coverage, compile provenance (transformed-inputset
        SHA-256, circuit profile), and a plaintext / simulated / encrypted decision gate with two
        keygens.</p>
    </div>
    <div class="card">
      <div class="k">bundles</div>
      <h3><code>.hebundle</code> and registry</h3>
      <p>Schema-v2 manifest with per-artifact SHA-256 checksums, a recompilation hook, and a registry
        that refuses to promote a circuit compiled for another
        <code>os</code>/<code>arch</code>/<code>device</code>.</p>
    </div>
    <div class="card">
      <div class="k">explainability</div>
      <h3>Explainability and fidelity</h3>
      <p>Simulation-backed permutation importance, PDP/ALE, Sobol/Morris/δ sensitivity, conformal
        intervals, nested CV and float-vs-simulated fidelity reports.</p>
    </div>
    <div class="card">
      <div class="k">serving</div>
      <h3>Encrypted serving runtime</h3>
      <p>Client crypto SDK, server FHE runtime, framed ciphertext protocol, a FastAPI host, and a
        hybrid multi-segment runtime with key policy — the server receives ciphertexts and public
        evaluation keys only.</p>
    </div>
    <div class="card">
      <div class="k">federation</div>
      <h3>Federation</h3>
      <p>Restricted <code>.modelcard</code> import, plaintext aggregation with optional one-shot
        Gaussian DP, a client CLI, <code>.hepayloads</code> and evaluation-key caching.</p>
    </div>
    <div class="card">
      <div class="k">control plane</div>
      <h3>Control plane, Web UI and MCP server</h3>
      <p>FastAPI control plane (datasets/EDA, search jobs, compile, gates, registry, keys, inference,
        projects), a React/Vite SPA, and an MCP server exposing local artifacts and control-plane
        tools.</p>
    </div>
    <div class="card">
      <div class="k">interop</div>
      <h3>Rust export and TFHE-rs gate</h3>
      <p>A generated Rust crate export and a TFHE-rs radix-format gate — generated, never compiled
        here; TFHE-rs interoperability is blocked upstream.</p>
    </div>
  </div>
</section>

<section id="snapshot">
  <div class="sechead">
    <h2>Measured,<br><em>not projected.</em></h2>
    <div class="side">Three rows transcribed verbatim from the suite the repository ships.</div>
  </div>
  <div class="snap">
    <div class="scard">
      <div class="sk">LogisticRegression</div>
      <div class="sacc">0.9790<span>accuracy · sim = clear = float</span></div>
      <dl>
        <div><dt>PBS</dt><dd>0</dd></div>
        <div><dt>bit width</dt><dd>10</dd></div>
        <div><dt>compile</dt><dd>0.0820 s</dd></div>
        <div><dt>keygen</dt><dd>0.0030 s</dd></div>
        <div><dt>ct / row</dt><dd>984 B</dd></div>
        <div><dt>eval / row</dt><dd>0.0140 s</dd></div>
      </dl>
    </div>
    <div class="scard">
      <div class="sk">DecisionTreeClassifier</div>
      <div class="sacc">0.9161<span>accuracy · sim = clear = float</span></div>
      <dl>
        <div><dt>PBS</dt><dd>43</dd></div>
        <div><dt>bit width</dt><dd>6</dd></div>
        <div><dt>compile</dt><dd>0.4760 s</dd></div>
        <div><dt>keygen</dt><dd>0.5120 s</dd></div>
        <div><dt>ct / row</dt><dd>984 B</dd></div>
        <div><dt>eval / row</dt><dd>0.4750 s</dd></div>
      </dl>
    </div>
    <div class="scard">
      <div class="sk">XGBClassifier</div>
      <div class="sacc">0.9580<span>accuracy · sim = clear = float</span></div>
      <dl>
        <div><dt>PBS</dt><dd>220</dd></div>
        <div><dt>bit width</dt><dd>6</dd></div>
        <div><dt>compile</dt><dd>0.4940 s</dd></div>
        <div><dt>keygen</dt><dd>0.5250 s</dd></div>
        <div><dt>ct / row</dt><dd>984 B</dd></div>
        <div><dt>eval / row</dt><dd>0.4445 s</dd></div>
      </dl>
    </div>
  </div>
  <details class="snapdetails">
    <summary>All columns — the full 10-column record</summary>
    <div class="tblwrap">
      <div class="tblscroll">
        <table class="bench">
          <thead><tr><th>model (breast_cancer)</th><th>acc sim</th><th>acc clear</th><th>acc float</th>
            <th>PBS</th><th>bit width</th><th>compile s</th><th>keygen s</th><th>ct bytes/row</th>
            <th>eval s/row</th></tr></thead>
          <tbody>
            <tr><td>LogisticRegression</td><td>0.9790</td><td>0.9790</td><td>0.9790</td><td>0</td>
              <td>10</td><td>0.0820</td><td>0.0030</td><td>984</td><td>0.0140</td></tr>
            <tr><td>DecisionTreeClassifier</td><td>0.9161</td><td>0.9161</td><td>0.9161</td><td>43</td>
              <td>6</td><td>0.4760</td><td>0.5120</td><td>984</td><td>0.4750</td></tr>
            <tr><td>XGBClassifier</td><td>0.9580</td><td>0.9580</td><td>0.9580</td><td>220</td>
              <td>6</td><td>0.4940</td><td>0.5250</td><td>984</td><td>0.4445</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </details>
  <div class="hebody">
    <p class="caveat">Source: <code>benchmarks/p8_suite.md</code> on <code>concrete-ml 1.9.0</code> /
      <code>concrete-python 2.10.0</code>. A small three-dataset suite (breast_cancer, wine, iris),
      not a claim of encrypted-mode equality beyond the verification gate.</p>
  </div>
</section>

<section id="quickstart">
  <div class="sechead">
    <h2>Quick start —<br><em>from source.</em></h2>
    <div class="side">No PyPI release yet; CPython 3.11 and linux/amd64 are the reference environment.</div>
  </div>
  <div class="qsgrid">
    <div class="qscol">
      <div class="qlab">1 · clone and install (source only)</div>
      <pre class="codeblock" id="qs-install">git clone https://github.com/mghasemi/HESurrogate.git
cd HESurrogate
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
uv pip install --python .venv/bin/python -e . --no-deps</pre>
      <button class="copybtn" type="button" data-copy-target="qs-install">Copy</button>
      <p class="qnote">Optional: the default <code>torch==2.3.1</code> wheel is the CUDA build and drags
        in about 2.8 GB of <code>nvidia-*</code> packages that FHE execution never touches. The CPU
        wheel is equivalent for Concrete ML and cuts the environment from ~6.2 GB to ~2.2 GB:</p>
      <pre class="codeblock" id="qs-torch">uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu \
    --reinstall-package torch torch==2.3.1</pre>
      <button class="copybtn" type="button" data-copy-target="qs-torch">Copy</button>
      <p class="qnote"><code>compile()</code> shells out to the system linker (<code>ld --shared</code>),
        so <code>binutils</code> must be installed wherever compilation happens. If your shell exports a
        <code>PYTHONPATH</code> from another environment, run project code as
        <code>env -u PYTHONPATH ./.venv/bin/python …</code>.</p>
    </div>
    <div class="qscol">
      <div class="qlab">2 · partition, fit, compile, score</div>
      <pre class="codeblock" id="qs-code">from sklearn.preprocessing import StandardScaler
from hesurrogate.adapters.catalog import get_fhe_estimator
from hesurrogate.core.split import SplitFHEPipeline

pipe = SplitFHEPipeline([
    ("scaler", StandardScaler()),                                      # client, plaintext
    ("estimator", get_fhe_estimator("LogisticRegression", n_bits=4)),  # server, FHE
])
pipe.fit(X_train, y_train)
pipe.compile(X_calibration)      # needs binutils (ld)
pipe.predict_simulate(X_test)    # compiled circuit, simulated PBS noise, not encrypted
pipe.fhe_summary()               # JSON-safe telemetry: bits, p_error, calibration fingerprint</pre>
      <button class="copybtn" type="button" data-copy-target="qs-code">Copy</button>
      <p class="qnote"><code>predict_simulate</code> is the compiled circuit replayed without
        encryption. It is not an encrypted execution, and its agreement with one is not guaranteed;
        full instructions are in the <a href="https://hesurrogate.readthedocs.io/en/latest/guides/installation.html" target="_blank" rel="noopener">installation guide ↗</a>.</p>
    </div>
  </div>
</section>

<section id="status">
  <div class="sechead">
    <h2>Status <em>and limits.</em></h2>
    <div class="side">What ships now, what is blocked upstream, and what is excluded by design.</div>
  </div>
  <div class="rail">
    <div class="cell"><div class="k">Version</div><p>v0.1.0.dev0 · pre-release</p></div>
    <div class="cell"><div class="k">Distribution</div><p>Source install only — no PyPI release</p></div>
    <div class="cell"><div class="k">Platform</div><p>linux/amd64; arm64 blocked upstream</p></div>
    <div class="cell"><div class="k">Tests</div><p>506 fast · 17 tier-2 · 523 collected</p></div>
  </div>
  <div class="hebody">
    <h3>Excluded from the server runtime by design</h3>
    <div class="exclgrid">
      <div class="excl">Server-side live drift monitoring on encrypted traffic</div>
      <div class="excl">Encrypted general retraining</div>
      <div class="excl">Heterogeneous stacking ensembles</div>
      <div class="excl">Recursive encrypted forecasting</div>
    </div>
    <p><strong>No PyPI release, no Docker registry image and no git tag yet.</strong> Linux amd64 only;
      <code>linux/arm64</code> images and TFHE-rs interoperability are blocked upstream. Monitoring and
      auditing belong to optional client-side SDK hooks.</p>
    <p><strong>Benchmark caveat.</strong> The snapshot above is a three-dataset suite. The quantised
      <code>BrevitasQATClassifier</code> rows compile and simulate but fail to bundle on this stack
      (ctypes pickling) — recorded as failures in <code>benchmarks/p8_suite.json</code>, not silently
      dropped.</p>
    <p><strong>Source.</strong> <a href="https://github.com/mghasemi/HESurrogate" target="_blank" rel="noopener">Repository README ↗</a> ·
      <a href="https://hesurrogate.readthedocs.io/en/latest/architecture.html" target="_blank" rel="noopener">Architecture and invariants ↗</a></p>
  </div>
</section>

<section class="sister">
  <div>
    <div class="t">Sister project</div>
    <p>HESurrogate shares its optimisation core with SKSurrogate — surrogate-assisted search,
      evolutionary pipeline design and reproducible manifests. SKSurrogate's documentation covers
      the search loop, evaluation and benchmarks; this page covers only what changes at the FHE boundary.</p>
  </div>
  <a class="doc-link" href="@HOME@">SKSurrogate ↗</a>
</section>'''
    return body.replace("@HOME@", rel)


PAGES = [
    dict(path="quickstart", title="SKSurrogate in five minutes — SKSurrogate",
         desc="Install SKSurrogate, run a surrogate-guided search over an SVM's hyperparameters, and switch to automatic pipeline design with AML — from the project readme.",
         body=quickstart, name="SKSurrogate in five minutes"),
    dict(path="demo", title="See it run: three executed notebooks — SKSurrogate",
         desc="The three end-to-end SKSurrogate notebooks executed with their real output: a 24-evaluation pipeline search on rare-event churn, 90 % conformal intervals with a coverage check, and a walk-forward backtest of daily demand.",
         body=demo, name="See it run: three executed notebooks", ogtype="website"),
    dict(path="agents", title="Drive SKSurrogate from an agent (MCP) — SKSurrogate",
         desc="The optional MCP server for SKSurrogate: 30 tools over a running control plane, per-user API-key authentication, the same audit trail as manual API calls, and an OpenAPI snapshot that stops an agent reaching a route that no longer exists.",
         body=agents, name="Drive SKSurrogate from an agent (MCP)"),
    dict(path="benchmarks", title="Honest benchmark: surrogate search vs TPE at small budgets — SKSurrogate",
         desc="Equal-budget comparison of SKSurrogate's surrogate-guided search against Optuna-TPE, random search and a no-surrogate ablation on six public datasets, with the raw-data DOI.",
         body=benchmarks, name="Honest benchmark: surrogate search vs TPE at small budgets"),
    dict(path="concepts", title="Concepts — SKSurrogate",
         desc="Surrogate-based optimization, split-conformal prediction intervals and nested cross-validation, defined in the terms the SKSurrogate documentation uses.",
         body=concepts_index, name="Concepts"),
    dict(path="concepts/surrogate-optimization", title="What is surrogate-based optimization? — SKSurrogate",
         desc="Surrogate-based optimization fits an approximate model to expensive evaluations and uses it to choose the next point. The mechanism, when it pays, the measured evidence, and the limitations.",
         body=concept_surrogate, name="What is surrogate-based optimization?"),
    dict(path="concepts/conformal-intervals", title="What is a split-conformal prediction interval? — SKSurrogate",
         desc="How split-conformal intervals are built, what their marginal coverage guarantee assumes, how to check empirical coverage, and when the guarantee fails.",
         body=concept_conformal, name="What is a split-conformal prediction interval?"),
    dict(path="concepts/nested-cross-validation", title="What is nested cross-validation? — SKSurrogate",
         desc="Nested cross-validation separates model selection from the estimate of generalisation error. What the nested_cv_evaluation API does, what it does not, and how to read the result honestly.",
         body=concept_nested, name="What is nested cross-validation?"),
    dict(path="cite", title="Cite SKSurrogate",
         desc="How to cite SKSurrogate: BibTeX and BibLaTeX for the archived software release, plus the DOIs of the benchmark and D-track datasets.",
         body=cite, name="Cite SKSurrogate"),
    dict(path="about", title="About SKSurrogate",
         desc="What SKSurrogate is, what it deliberately is not, how it is developed, who maintains it, and the licence it ships under.",
         body=about, name="About SKSurrogate"),
    dict(path="roadmap", title="Roadmap — SKSurrogate",
         desc="What is next, what is later, and what is explicitly not on the roadmap for SKSurrogate.",
         body=roadmap, name="Roadmap"),
    dict(path="blog", title="Notes and benchmarks — SKSurrogate",
         desc="Long-form write-ups of the studies behind SKSurrogate: equal-budget benchmarks, pre-registered hypotheses, and the results that did not go our way.",
         body=blog, name="Notes and benchmarks", ogtype="website"),
    dict(path="contact", title="Contact — SKSurrogate",
         desc="How to reach the SKSurrogate maintainer: reproducible bug reports, usage questions, security disclosure, and corrections to published results.",
         body=contact, name="Contact"),
    dict(path="faq", title="SKSurrogate FAQ",
         desc="Thirteen questions about SKSurrogate, answered from documented behaviour and published benchmark results: scikit-learn fit, speed versus Optuna, categorical features, conformal intervals, deployment.",
         body=faq, name="SKSurrogate FAQ", jsonld=faq_jsonld),
    dict(path="videos", title="Videos — SKSurrogate walkthroughs",
         desc="Screen-recorded walkthroughs of SKSurrogate: how pipelines are composed, how the surrogate search moves through them, and how a candidate is evaluated before a bundle is registered.",
         body=videos, name="Videos", jsonld=videos_jsonld, ogtype="website"),
    dict(path="vs-optuna", title="SKSurrogate vs Optuna and skopt",
         desc="How SKSurrogate compares with Optuna and scikit-optimize on the criteria that decide an HPO tool. (Structural shell — copy pending.)",
         body=vs_optuna, name="SKSurrogate vs Optuna and skopt", noindex=True),
    dict(path="hesurrogate", layout="he",
         title="HESurrogate — FHE-aware AutoML for Concrete ML models",
         desc="FHE-aware analogue of SKSurrogate: surrogate-assisted search, compilation and verification, reproducible bundles and encrypted serving for Concrete ML.",
         body=hesurrogate, name="HESurrogate", ogtype="website",
         og_image="/assets/hesurrogate/social-preview.png", og_image_w=1280, og_image_h=640,
         og_image_alt="HESurrogate — FHE-aware AutoML for Concrete ML models",
         site_name="HESurrogate", favicon="assets/hesurrogate/favicon.svg",
         logo_mark="assets/hesurrogate/mark.svg", brand_name="HESurrogate",
         brand_href="./",
         footer_version="hesurrogate v0.1.0.dev0 · pre-release · source install only"),
]
