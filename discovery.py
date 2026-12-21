"""Pick the most useful subpages (about/team/contact/pricing...) from a homepage's links."""
from __future__ import annotations

import re
from urllib.parse import urlsplit, urlunsplit

# keyword -> weight (higher = more valuable for lead enrichment)
KEYWORD_WEIGHTS = {
    "about": 10, "team": 10, "leadership": 9, "founders": 9, "company": 9, "contact": 9,
    "people": 7, "who-we-are": 8, "our-story": 7, "management": 6, "pricing": 6,
    "customers": 3, "press": 2,
}
FALLBACK_PATHS = ["/about", "/team", "/company", "/contact", "/pricing"]
SKIP_EXT = re.compile(r"\.(pdf|png|jpe?g|gif|svg|webp|zip|mp4|xml|json|css|js)$", re.I)


def _host(url: str) -> str:
    return urlsplit(url).netloc.lower().removeprefix("www.")


def _canonical(url: str) -> str:
    p = urlsplit(url)
    return urlunsplit((p.scheme, p.netloc.lower(), p.path.rstrip("/") or "/", "", ""))


def _score(path: str) -> float:
    segments = [s for s in path.lower().split("/") if s]
    best = 0.0
    for seg in segments:
        for kw, weight in KEYWORD_WEIGHTS.items():
            if seg == kw or seg.startswith(kw + "-") or seg.endswith("-" + kw):
                best = max(best, weight)
    return best - 0.5 * max(len(segments) - 1, 0) if best else 0.0  # prefer shallow paths


def discover_pages(home_url: str, links: list[str], limit: int = 5) -> list[str]:
    """Return up to `limit` same-site subpage URLs, best first.

    Falls back to conventional paths (/about, /team ...) when the homepage links are sparse
    (e.g. mega-menus not rendered). Speculative URLs that 404 are simply skipped later.
    """
    base = _host(home_url)
    home_canon = _canonical(home_url)
    scored: dict[str, float] = {}
    for link in links:
        p = urlsplit(link)
        if p.scheme not in ("http", "https") or _host(link) != base or SKIP_EXT.search(p.path):
            continue
        canon = _canonical(link)
        if canon == home_canon:
            continue
        s = _score(p.path)
        if s > 0:
            scored[canon] = max(scored.get(canon, 0), s)

    ranked = [u for u, _ in sorted(scored.items(), key=lambda kv: -kv[1])][:limit]
    if len(ranked) < min(3, limit):
        root = f"{urlsplit(home_url).scheme}://{urlsplit(home_url).netloc}"
        for path in FALLBACK_PATHS:
            cand = _canonical(root + path)
            if cand not in ranked and len(ranked) < limit:
                ranked.append(cand)
    return ranked
