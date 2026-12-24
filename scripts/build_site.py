#!/usr/bin/env python3
"""Assemble the Phase-3 pages of the SKSurrogate site.

Why a generator when the site is "no build step": the secondary pages share one
<head>, one nav and one footer, and hand-copying those across files is how sites
drift. The output is plain committed HTML — nothing runs at deploy time.
`index.html` and the long-form blog post keep their hand-authored markup.

Copy rules (HANDOFF-website-seo.md):
  * only reproduce approved text — readme.rst, docs/blog-honest-benchmark.md,
    CITATION.cff, and the existing homepage sections;
  * pages marked COPY_PENDING ship as shells with robots=noindex and stay out of
    sitemap.xml until the advisor's copy lands.

Run:  python scripts/build_site.py
"""
import hashlib
import os
import re

SITE = "https://sksurrogate.com"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NAV = [
    ("/demo/", "Demo", False),
    ("/benchmarks/", "Benchmarks", False),
    ("/concepts/", "Concepts", False),
    ("/quickstart/", "Quickstart", False),
    ("/blog/", "Blog", False),
    ("/videos/", "Videos", False),
    ("/faq/", "FAQ", False),
    ("/cite/", "Cite", False),
    ("/about/", "About", False),
    ("https://sksurrogate.readthedocs.io/en/stable/intro.html", "Docs \u2197", True),
    ("https://github.com/mghasemi/sksurrogate", "GitHub \u2197", True),
]

FOOTER = [
    ("Project", [
        ("https://github.com/mghasemi/sksurrogate", "GitHub \u2197", True),
        ("https://pypi.org/project/sksurrogate/", "PyPI \u2197", True),
        ("https://sksurrogate.readthedocs.io/en/stable/", "Documentation \u2197", True),
        ("https://github.com/mghasemi/sksurrogate/blob/master/CHANGELOG.rst", "Changelog \u2197", True),
        ("https://github.com/josephmisiti/awesome-machine-learning#python",
         "Listed in awesome-machine-learning \u2197", True),
    ]),
    ("Site", [
        ("/hesurrogate/", "HESurrogate (FHE-aware AutoML)", False),
        ("/quickstart/", "Quickstart", False),
        ("/demo/", "Demo (executed notebooks)", False),
        ("/agents/", "Agents (MCP)", False),
        ("/benchmarks/", "Benchmarks", False),
    ("/concepts/", "Concepts", False),
        ("/blog/", "Blog", False),
        ("/videos/", "Videos", False),
        ("/faq/", "FAQ", False),
        ("/cite/", "Citation", False),
        ("/about/", "About", False),
        ("/roadmap/", "Roadmap", False),
        ("/contact/", "Contact", False),
    ]),
    ("Maintainer", [
        ("https://mghasemi.net", "mghasemi.net \u2197", True),
        ("mailto:info@sksurrogate.com", "info@sksurrogate.com", False),
        ("https://orcid.org/0000-0002-9551-1780", "ORCID \u2197", True),
    ]),
]

HEADER_TPL = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="{desc}">
{robots}<link rel="canonical" href="{site}{path}">
<meta property="og:site_name" content="{site_name}">
<meta property="og:locale" content="en_US">
<meta property="og:type" content="{ogtype}">
<meta property="og:url" content="{site}{path}">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{desc}">
<meta property="og:image" content="{og_image}">
<meta property="og:image:width" content="{og_image_w}">
<meta property="og:image:height" content="{og_image_h}">
<meta property="og:image:alt" content="{og_image_alt}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:image" content="{og_image}">
<link rel="icon" href="{favicon}" type="image/svg+xml">
<link rel="apple-touch-icon" href="{rel}icons/icon-180.png">
<link rel="stylesheet" href="{rel}assets/site.css?v={cssv}">
<noscript><style>
  .prodbtn{{display:none}}
  .prodpanel{{position:static;width:auto;padding:0;border:0;background:none;box-shadow:none;
    opacity:1;visibility:visible;transform:none;display:flex;align-items:center;gap:16px;flex-wrap:wrap}}
  .prodpanel .lab{{display:block}}
  .prodpanel hr,.prodpanel .pdesc,.prodpanel .cur,.prodpanel .pmark{{display:none}}
  .prodpanel a{{padding:0;background:none}}
</style></noscript>
{jsonld}</head>
<body class="sub">

<header class="topbar">
  <a class="brand" href="{brand_href}"><img src="{logo_mark}" alt="">{brand_name}</a>
  <nav>
{nav}
  </nav>
</header>

<main class="wrap">
{body}
</main>

<footer class="subfooter">
{footer}
</footer>
<div class="subfootline">
  <span>© 2019–2026 Mehdi Ghasemi · MIT licence</span>
  <span>{footer_version}</span>
</div>
<script src="{rel}assets/site.js" defer></script>
{scripts}</body>
</html>
"""


HE_TPL = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="{desc}">
{robots}<link rel="canonical" href="{site}{path}">
<meta property="og:site_name" content="{site_name}">
<meta property="og:locale" content="en_US">
<meta property="og:type" content="{ogtype}">
<meta property="og:url" content="{site}{path}">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{desc}">
<meta property="og:image" content="{og_image}">
<meta property="og:image:width" content="{og_image_w}">
<meta property="og:image:height" content="{og_image_h}">
<meta property="og:image:alt" content="{og_image_alt}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:image" content="{og_image}">
<link rel="icon" href="{favicon}" type="image/svg+xml">
<link rel="apple-touch-icon" href="{rel}icons/icon-180.png">
<link rel="stylesheet" href="{rel}assets/site.css?v={cssv}">
<noscript><style>
  .prodbtn{{display:none}}
  .prodpanel{{position:static;width:auto;padding:0;border:0;background:none;box-shadow:none;
    opacity:1;visibility:visible;transform:none;display:flex;align-items:center;gap:16px;flex-wrap:wrap}}
  .prodpanel .lab{{display:block}}
  .prodpanel hr,.prodpanel .pdesc,.prodpanel .cur,.prodpanel .pmark{{display:none}}
  .prodpanel a{{padding:0;background:none}}
</style></noscript>
{jsonld}</head>
<body class="he">

<div class="strip">
  <div><b>hesurrogate v0.1.0.dev0</b> · pre-release · MIT licence · CPython 3.11 · linux/amd64</div>
  <nav>
    <a href="https://hesurrogate.readthedocs.io/en/latest/guides/installation.html" target="_blank" rel="noopener">Installation ↗</a>
    <a href="https://hesurrogate.readthedocs.io/en/latest/" target="_blank" rel="noopener">Documentation ↗</a>
  </nav>
</div>

<header class="hebar">
  <a class="brand" href="{brand_href}"><img src="{logo_mark}" alt="" width="26" height="26">{brand_name}</a>
  <nav>
{nav}
    <a href="#modes">Modes</a>
    <a href="#snapshot">Measured</a>
    <a href="https://hesurrogate.readthedocs.io/en/latest/" target="_blank" rel="noopener">Docs ↗</a>
    <a href="https://github.com/mghasemi/HESurrogate" target="_blank" rel="noopener">GitHub ↗</a>
  </nav>
  <a class="btn" href="#quickstart">Quick start</a>
</header>

<main>
{body}
</main>

{footer}
<div class="footline">
  <span>© 2019–2026 Mehdi Ghasemi · MIT licence</span>
  <span>{footer_version}</span>
</div>
<script src="{rel}assets/site.js" defer></script>
{scripts}</body>
</html>
"""


SK_PMARK = ('<svg class="pmark" viewBox="0 0 120 132" fill="none" aria-hidden="true"><defs>'
            '<linearGradient id="skm" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#8AA5FF"/>'
            '<stop offset=".42" stop-color="#5B7CFA"/><stop offset=".72" stop-color="#4FB3BF"/>'
            '<stop offset="1" stop-color="#E07A3C"/></linearGradient></defs>'
            '<g stroke="url(#skm)" stroke-width="9"><ellipse cx="60" cy="14" rx="40" ry="10.4"/>'
            '<ellipse cx="60" cy="29.8" rx="35.4" ry="9.2"/><ellipse cx="60" cy="45.6" rx="31.2" ry="8.1"/>'
            '<ellipse cx="60" cy="61.4" rx="27.3" ry="7.1"/><ellipse cx="60" cy="77.2" rx="23.6" ry="6.1"/>'
            '<ellipse cx="60" cy="93" rx="20.3" ry="5.3"/></g><circle cx="60" cy="120" r="9" fill="#E07A3C"/></svg>')


def prod_html(rel, current="sk"):
    """Products switcher: SKSurrogate (default) + HESurrogate."""
    sk_attr = ' aria-current="page"' if (current != "he" and rel == "") else (
        ' aria-current="true"' if current != "he" else "")
    he_attr = ' aria-current="page"' if current == "he" else ""
    return (
        '    <div class="prod" id="prod">\n'
        '      <button class="prodbtn" id="prodbtn" type="button" aria-expanded="false" '
        'aria-controls="prodpanel" aria-haspopup="true">Products'
        '<svg class="chev" viewBox="0 0 8 8" aria-hidden="true" fill="none">'
        '<path d="M1 2.6 4 5.8 7 2.6" stroke="currentColor" stroke-width="1.2" '
        'stroke-linecap="round" stroke-linejoin="round"/></svg></button>\n'
        '      <div class="prodpanel" id="prodpanel" aria-labelledby="prodbtn">\n'
        '        <span class="lab">Products</span>\n'
        '        <a href="%s#product"%s>%s<span><span class="pname">SKSurrogate'
        '<span class="cur">current</span></span><span class="pdesc">scikit-learn tuner · '
        'evidence attached</span></span></a>\n'
        '        <hr>\n'
        '        <a href="%shesurrogate/"%s><img class="pmark" src="%sassets/hesurrogate/mark.svg" alt="" width="17" height="17" loading="lazy">'
        '<span><span class="pname">HESurrogate</span><span class="pdesc">FHE-aware AutoML · '
        'pre-release</span></span></a>\n'
        '      </div>\n'
        '    </div>' % (rel, sk_attr, SK_PMARK, rel, he_attr, rel)
    )


def nav_html(rel, current="sk"):
    out = [prod_html(rel, current)]
    for href, label, ext in NAV:
        if ext:
            out.append('    <a href="%s" target="_blank" rel="noopener">%s</a>' % (href, label))
        elif href == "/":
            out.append('    <a href="%s">%s</a>' % (rel or "./", label))
        else:
            out.append('    <a href="%s%s">%s</a>' % (rel, href.lstrip("/"), label))
    return "\n".join(out)


def footer_html(rel):
    blocks = []
    for title, links in FOOTER:
        items = []
        for href, label, ext in links:
            if href.startswith(("http", "mailto")):
                items.append('      <li><a href="%s"%s>%s</a></li>'
                             % (href, ' target="_blank" rel="noopener"' if ext else "", label))
            else:
                items.append('      <li><a href="%s%s">%s</a></li>' % (rel, href.lstrip("/"), label))
        blocks.append("  <div>\n    <h5>%s</h5>\n    <ul>\n%s\n    </ul>\n  </div>"
                      % (title, "\n".join(items)))
    return "\n".join(blocks)


def he_footer_html(rel):
    return """<footer class="footer">
  <div><h5>Project</h5><ul>
    <li><a href="https://github.com/mghasemi/HESurrogate" target="_blank" rel="noopener">GitHub ↗</a></li>
    <li><a href="https://hesurrogate.readthedocs.io/en/latest/" target="_blank" rel="noopener">Documentation ↗</a></li>
    <li><a href="https://hesurrogate.readthedocs.io/en/latest/guides/installation.html" target="_blank" rel="noopener">Installation ↗</a></li>
    <li><a href="https://hesurrogate.readthedocs.io/en/latest/architecture.html" target="_blank" rel="noopener">Architecture and invariants ↗</a></li>
    <li><a href="https://hesurrogate.readthedocs.io/en/latest/guides/examples-and-benchmarks.html" target="_blank" rel="noopener">Examples and benchmarks ↗</a></li>
  </ul></div>
  <div><h5>Products</h5><ul>
    <li><a href="%s">SKSurrogate</a></li>
    <li><a href="%shesurrogate/">HESurrogate — this page</a></li>
  </ul></div>
  <div><h5>Maintainer</h5><ul>
    <li><a href="https://mghasemi.net" target="_blank" rel="noopener">mghasemi.net ↗</a></li>
    <li><a href="mailto:info@sksurrogate.com">info@sksurrogate.com</a></li>
    <li><a href="https://orcid.org/0000-0002-9551-1780" target="_blank" rel="noopener">ORCID ↗</a></li>
  </ul></div>
  <div><h5>Status</h5><ul>
    <li>v0.1.0.dev0 · pre-release</li>
    <li>Source install only</li>
    <li>linux/amd64</li>
    <li>Concrete ML 1.9.0</li>
  </ul></div>
  <div class="ledecol"><h5>hesurrogate</h5>
    <p>A Concrete-ecosystem analogue of SKSurrogate for privacy-preserving AutoML: plaintext
      search, simulated scoring, compiled circuits and an encrypted serving runtime.</p>
  </div>
</footer>""" % (rel, rel)


def rel_for(path):
    """'../' per directory level: /quickstart/ lives at quickstart/index.html."""
    depth = len([p for p in path.strip("/").split("/") if p])
    return "../" * depth


def css_version():
    """Content hash for cache-busting the stylesheet.

    site.css is served with cache-control: max-age=14400 and sits behind a
    Cloudflare zone, so an unversioned href keeps serving the old file for
    hours after a deploy. The hash changes whenever the file does.
    """
    with open(os.path.join(ROOT, "assets", "site.css"), "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()[:8]


# Defaults for the per-page head/brand overrides. Every value below is the
# SKSurrogate value the template used to hard-code; only a page that passes an
# override (currently /hesurrogate/) renders a different identity.
PAGE_DEFAULTS = dict(
    layout="sub",
    og_image="/assets/og-card.png",
    og_image_w=1200,
    og_image_h=630,
    og_image_alt="SKSurrogate — from raw dataset to deployed, drift-monitored model. MIT, pip install sksurrogate.",
    site_name="SKSurrogate",
    favicon="assets/mark.svg",
    logo_mark="assets/mark.svg",
    brand_name="SKSurrogate",
    brand_href=None,
    footer_version="sksurrogate v0.8.2 · scikit-learn-native",
)


def write_page(path, title, desc, body_fn, ogtype="article", jsonld="",
               noindex=False, scripts="", **overrides):
    opts = dict(PAGE_DEFAULTS)
    unknown = set(overrides) - set(opts)
    if unknown:
        raise TypeError("unknown per-page override(s): %s" % ", ".join(sorted(unknown)))
    opts.update(overrides)
    rel = rel_for(path)
    og_image = opts["og_image"]
    if og_image.startswith("/"):
        og_image = SITE + og_image
    he = opts["layout"] == "he"
    tpl = HE_TPL if he else HEADER_TPL
    html = tpl.format(
        title=title, desc=desc, site=SITE, path=path, rel=rel, ogtype=ogtype,
        robots=('<meta name="robots" content="noindex">\n' if noindex else ""),
        jsonld=jsonld,
        nav=prod_html(rel, current="he") if he else nav_html(rel),
        footer=he_footer_html(rel) if he else footer_html(rel),
        body=body_fn(rel), scripts=scripts, cssv=css_version(),
        og_image=og_image, og_image_w=opts["og_image_w"], og_image_h=opts["og_image_h"],
        og_image_alt=opts["og_image_alt"], site_name=opts["site_name"],
        favicon=rel + opts["favicon"], logo_mark=rel + opts["logo_mark"],
        brand_name=opts["brand_name"],
        brand_href=(rel or "./") if opts["brand_href"] is None else opts["brand_href"],
        footer_version=opts["footer_version"])
    out_dir = os.path.join(ROOT, path.strip("/"))
    os.makedirs(out_dir, exist_ok=True)
    target = os.path.join(out_dir, "index.html")
    with open(target, "w") as fh:
        fh.write(html)
    return target


def webpage_jsonld(path, name):
    return ('<script type="application/ld+json">\n'
            '{"@context":"https://schema.org","@type":"WebPage","@id":"%s%s",'
            '"url":"%s%s","name":"%s","isPartOf":{"@id":"%s/#website"}}\n'
            '</script>\n') % (SITE, path, SITE, path, name, SITE)


TODO = ('<p class="todo">Copy pending — this page is a structural shell. Nothing here '
        'is approved text, and the page is excluded from search indexing '
        '(robots: noindex) until the copy lands.</p>')


def crumb(rel, *parts):
    html = '<div class="crumb"><a href="%s">sksurrogate</a>' % (rel or "./")
    for p in parts:
        html += "<span>/</span>" + p
    return html + "</div>"


KATEX_SCRIPTS = (
    '<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.19.1/dist/katex.min.css" crossorigin="anonymous">\n'
    '<script defer src="https://cdn.jsdelivr.net/npm/katex@0.19.1/dist/katex.min.js" crossorigin="anonymous"></script>\n'
    '<script defer src="https://cdn.jsdelivr.net/npm/katex@0.19.1/dist/contrib/auto-render.min.js" crossorigin="anonymous"></script>\n'
    '<script>window.addEventListener("DOMContentLoaded", function () {'
    ' renderMathInElement(document.body, {'
    ' delimiters: [{left: "$$", right: "$$", display: true},'
    ' {left: "$", right: "$", display: false}],'
    ' throwOnError: false }); });</script>\n'
)

# ------------------------------------------------------------------ driver
def main():
    from site_pages import PAGES  # same directory as this script

    written = []
    for page in PAGES:
        url_path = "/%s/" % page["path"]
        noindex = page.get("noindex", False)
        if noindex:
            jsonld = ""
        elif "jsonld" in page:
            jsonld = page["jsonld"]()
        else:
            jsonld = webpage_jsonld(url_path, page["name"])
        overrides = {k: page[k] for k in PAGE_DEFAULTS if k in page}
        target = write_page(url_path, page["title"], page["desc"], page["body"],
                            ogtype=page.get("ogtype", "article"), jsonld=jsonld,
                            noindex=noindex, scripts=page.get("scripts", ""),
                            **overrides)
        written.append((url_path, target, noindex))
        print("wrote", os.path.relpath(target, ROOT))

    # the long-form post keeps its hand-authored body (a fragment under
    # scripts/sources/); only the wrapper is rebuilt, and internal links are
    # normalised to the target depth so the build is idempotent.
    post_src = os.path.join(ROOT, "scripts", "sources", "honest_benchmark_body.html")
    if os.path.exists(post_src):
        raw = open(post_src).read().strip()

        def post_body(rel, raw=raw):
            body = raw.replace('href="../cite.html"', 'href="%scite/"' % rel)
            body = re.sub(r'href="(?:\.\./)*cite/"', 'href="%scite/"' % rel, body)
            body = re.sub(r'href="(?:\.\./)*blog/"', 'href="%sblog/"' % rel, body)
            body = re.sub(r'href="(?:\.\./)*#', 'href="%s#' % rel, body)
            return body

        title = "An Honest Benchmark of My Own AutoML Package — SKSurrogate"
        desc = ("At equal evaluation budgets on six public datasets, surrogate-guided search does "
                "not beat Optuna-TPE on accuracy. What is real: the response surface matters more "
                "than the search mechanism.")
        jsonld = ('<script type="application/ld+json">\n'
                  '{"@context":"https://schema.org","@type":"BlogPosting",'
                  '"mainEntityOfPage":"%s/blog/honest-benchmark/",'
                  '"headline":"An Honest Benchmark of My Own AutoML Package",'
                  '"description":"At equal evaluation budgets on six public datasets, '
                  'surrogate-guided search does not beat Optuna-TPE on accuracy.",'
                  '"datePublished":"2026-10-26","author":{"@type":"Person",'
                  '"name":"Mehdi Ghasemi","url":"https://mghasemi.net"}}\n</script>\n' % SITE)
        target = write_page("/blog/honest-benchmark/", title, desc, post_body,
                            ogtype="article", jsonld=jsonld, scripts=KATEX_SCRIPTS)
        written.append(("/blog/honest-benchmark/", target, False))
        print("wrote", os.path.relpath(target, ROOT))

    post2_src = os.path.join(ROOT, "scripts", "sources", "paired_comparison_body.html")
    if os.path.exists(post2_src):
        raw2 = open(post2_src).read().strip()

        def post2_body(rel, raw=raw2):
            body = raw.replace('href="../cite.html"', 'href="%scite/"' % rel)
            body = re.sub(r'href="(?:\.\./)*cite/"', 'href="%scite/"' % rel, body)
            body = re.sub(r'href="(?:\.\./)*blog/"', 'href="%sblog/"' % rel, body)
            body = re.sub(r'href="(?:\.\./)*#', 'href="%s#' % rel, body)
            return body

        title2 = "Two models, twenty folds, and the cost nobody counts — SKSurrogate"
        desc2 = ("A paired model comparison with the cost axis: on breast cancer and diabetes the "
                 "linear model wins accuracy and cost, and the forest is dominated on every axis. "
                 "Report the interval, the adjusted test and the bill.")
        jsonld2 = ('<script type="application/ld+json">\n'
                   '{"@context":"https://schema.org","@type":"BlogPosting",'
                   '"mainEntityOfPage":"%s/blog/paired-comparison/",'
                   '"headline":"Two models, twenty folds, and the cost nobody counts",'
                   '"description":"A paired model comparison with the cost axis.",'
                   '"datePublished":"2026-12-12","author":{"@type":"Person",'
                   '"name":"Mehdi Ghasemi","url":"https://mghasemi.net"}}\n</script>\n' % SITE)
        target2 = write_page("/blog/paired-comparison/", title2, desc2, post2_body,
                             ogtype="article", jsonld=jsonld2)
        written.append(("/blog/paired-comparison/", target2, False))
        print("wrote", os.path.relpath(target2, ROOT))

    post3_src = os.path.join(ROOT, "scripts", "sources", "bayessearchcv_migration_body.html")
    if os.path.exists(post3_src):
        raw3 = open(post3_src).read().strip()

        def post3_body(rel, raw=raw3):
            body = raw.replace('href="../cite.html"', 'href="%scite/"' % rel)
            body = re.sub(r'href="(?:\.\./)*cite/"', 'href="%scite/"' % rel, body)
            body = re.sub(r'href="(?:\.\./)*blog/"', 'href="%sblog/"' % rel, body)
            body = re.sub(r'href="(?:\.\./)*#"', 'href="%s#' % rel, body)
            return body

        title3 = "BayesSearchCV on scikit-learn 1.10: the exact failure, and three ways out — SKSurrogate"
        desc3 = ("scikit-optimize is archived and its BayesSearchCV raises ValueError: Invalid "
                 "parameter 'n_jobs' at fit on scikit-learn 1.10. The measured version boundary, "
                 "the cause, and three migrations.")
        jsonld3 = ('<script type="application/ld+json">\n'
                   '{"@context":"https://schema.org","@type":"BlogPosting",'
                   '"mainEntityOfPage":"%s/blog/bayessearchcv-migration/",'
                   '"headline":"BayesSearchCV on scikit-learn 1.10: the exact failure, and three ways out",'
                   '"description":"scikit-optimize is archived and its BayesSearchCV raises ValueError at fit on scikit-learn 1.10.",'
                   '"datePublished":"2026-12-13","author":{"@type":"Person",'
                   '"name":"Mehdi Ghasemi","url":"https://mghasemi.net"}}\n</script>\n' % SITE)
        target3 = write_page("/blog/bayessearchcv-migration/", title3, desc3, post3_body,
                             ogtype="article", jsonld=jsonld3)
        written.append(("/blog/bayessearchcv-migration/", target3, False))
        print("wrote", os.path.relpath(target3, ROOT))

    # Hand-authored post: this generator does not write it, but the sitemap is built
    # from `written`, so an unlisted post silently drops out of the sitemap on rebuild.
    written.append(("/blog/surrogate-optimization/",
                    os.path.join(ROOT, "blog/surrogate-optimization/index.html"), False))
    written.append(("/blog/release-0-8-2/",
                    os.path.join(ROOT, "blog/release-0-8-2/index.html"), False))

    # sitemap: only indexable pages, with lastmod from each file's own last change.
    # A single HEAD date for every URL tells Google nothing about what actually moved,
    # and an over-reported lastmod is how a sitemap teaches crawlers to ignore the field.
    import datetime as dt
    import subprocess

    def _git(*args):
        try:
            return subprocess.check_output(["git"] + list(args), cwd=ROOT,
                                           stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return ""

    head_date = _git("log", "-1", "--format=%cs") or "2026-11-10"

    def file_lastmod(relpath):
        # uncommitted change == about to be published today
        if _git("status", "--porcelain", "--", relpath):
            return dt.date.today().isoformat()
        return _git("log", "-1", "--format=%cs", "--", relpath) or head_date

    entries = [("/", file_lastmod("index.html"))]
    entries += [(p, file_lastmod(os.path.relpath(t, ROOT)))
                for p, t, noindex in written if not noindex]
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">']
    for path, lm in entries:
        lines.append("  <url><loc>%s%s</loc><lastmod>%s</lastmod></url>" % (SITE, path, lm))
    lines.append("</urlset>")
    open(os.path.join(ROOT, "sitemap.xml"), "w").write("\n".join(lines) + "\n")
    print("wrote sitemap.xml (%d urls, %d noindex pages excluded)"
          % (len(entries), sum(1 for _, _, n in written if n)))


if __name__ == "__main__":
    main()
