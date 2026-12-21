"""HTML -> compact markdown for the LLM, plus deterministic extraction of emails/LinkedIn/links."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import urljoin

from bs4 import BeautifulSoup
from markdownify import markdownify

DROP_TAGS = [
    "script", "style", "noscript", "svg", "canvas", "iframe", "form", "template",
    "picture", "video", "audio", "link", "meta", "nav", "button", "select", "dialog",
]
DROP_SELECTORS = [
    "[role=navigation]", "[aria-hidden=true]", "[id*=cookie]", "[class*=cookie-]",
    "[id*=onetrust]", "[class*=onetrust]", "[id*=consent]", "[class*=gdpr]",
]
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
JUNK_EMAIL = re.compile(
    r"(\.(png|jpe?g|gif|svg|webp|css|js)$|sentry|wixpress|example\.|domain\.com|@2x|your(name|email)@|"
    r"^(user|name|email|test)@)",
    re.I,
)
LINKEDIN_RE = re.compile(r"https?://(?:[a-z]{2,3}\.)?linkedin\.com/(?:in|company)/[A-Za-z0-9_%\-.]+", re.I)


@dataclass
class CleanedPage:
    url: str
    title: str
    markdown: str
    emails: list[str] = field(default_factory=list)
    linkedin_links: list[tuple[str, str]] = field(default_factory=list)  # (anchor text, url)
    links: list[str] = field(default_factory=list)  # absolute hrefs, for subpage discovery


def find_emails(text: str) -> list[str]:
    found = (m.group(0).lower().rstrip(".") for m in EMAIL_RE.finditer(text))
    return list(dict.fromkeys(e for e in found if not JUNK_EMAIL.search(e)))


def normalize_linkedin(url: str) -> str:
    """Canonical form so URLs from the LLM can be matched against URLs found in the HTML."""
    m = LINKEDIN_RE.match(url.strip())
    return m.group(0).lower().replace("http://", "https://").rstrip("/") if m else ""


def clean_html(html: str, url: str, max_chars: int = 12_000) -> CleanedPage:
    soup = BeautifulSoup(html, "lxml")

    # 1) Harvest structured signals BEFORE stripping anything (nav/footer often hold them).
    links: list[str] = []
    linkedin: dict[str, str] = {}
    emails: list[str] = find_emails(html)
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.lower().startswith("mailto:"):
            emails += find_emails(href[7:].split("?")[0])
            continue
        if href.startswith(("#", "javascript:", "tel:")):
            continue
        absolute = urljoin(url, href)
        links.append(absolute)
        canon = normalize_linkedin(absolute)
        if canon and canon not in linkedin:
            linkedin[canon] = a.get_text(" ", strip=True)[:60]

    title = soup.title.get_text(strip=True) if soup.title else ""
    meta = " ".join(
        m.get("content", "")
        for m in soup.find_all("meta")
        if m.get("name") in ("description",) or m.get("property") in ("og:description", "og:site_name")
    ).strip()

    # 2) Strip noise.
    for sel in DROP_SELECTORS:
        for el in soup.select(sel):
            el.decompose()
    for tag in soup(DROP_TAGS):
        tag.decompose()
    root = soup.find("main") or soup.body or soup

    # 3) Markdown without link targets or images (saves tokens; links were harvested above).
    md = markdownify(str(root), heading_style="ATX", strip=["a", "img"])
    md = _compact(md)
    head = f"Title: {title}\n" + (f"Meta: {meta}\n" if meta else "")
    markdown = (head + "\n" + md)[:max_chars]

    return CleanedPage(
        url=url,
        title=title,
        markdown=markdown,
        emails=list(dict.fromkeys(emails)),
        linkedin_links=[(text, u) for u, text in linkedin.items()],
        links=list(dict.fromkeys(links)),
    )


def _compact(md: str) -> str:
    """Collapse whitespace and drop repeated short lines (menus, repeated CTAs)."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in md.splitlines():
        line = re.sub(r"[ \t]+", " ", raw).strip()
        if not line:
            if out and out[-1] != "":
                out.append("")
            continue
        if len(line) < 80:
            if line in seen:
                continue
            seen.add(line)
        out.append(line)
    return "\n".join(out).strip()
