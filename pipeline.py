"""Orchestration: per-domain crawl -> clean -> extract -> validate. One bad site never stops the run."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from typing import Protocol

from .cleaner import CleanedPage, clean_html, find_emails, normalize_linkedin
from .discovery import discover_pages
from .extractor import Extractor, build_context
from .fetcher import FetchResult
from .models import CompanyIntel, DomainResult, PageInfo, Usage
from .search import LinkedInSearcher

log = logging.getLogger(__name__)
MAX_TEAM = 15


class Fetcher(Protocol):
    async def fetch(self, url: str) -> FetchResult: ...


def normalize_domain(raw: str) -> str:
    d = raw.strip().lower().removeprefix("https://").removeprefix("http://").split("/")[0]
    return d.removeprefix("www.")


async def _fetch_home(fetcher: Fetcher, domain: str, errors: list[str]) -> FetchResult | None:
    """Try the common URL variants; return the first successful fetch."""
    for url in (f"https://{domain}", f"https://www.{domain}", f"http://{domain}"):
        res = await fetcher.fetch(url)
        if res.ok:
            return res
        errors.append(f"{url}: {res.error or res.status}")
    return None


def postprocess(intel: CompanyIntel, pages: list[CleanedPage], domain: str, pages_ok: int) -> CompanyIntel:
    """Ground the LLM output against what was really on the pages (anti-hallucination)."""
    source_text = "\n".join(p.markdown for p in pages).lower()
    found_emails = {e for p in pages for e in p.emails}
    found_linkedin = {normalize_linkedin(u) for p in pages for _, u in p.linkedin_links}

    emails = [e for e in intel.contact_emails if e in found_emails or e in source_text]
    emails += [e for e in sorted(found_emails) if e.endswith("@" + domain) or e.endswith("." + domain)]
    intel.contact_emails = list(dict.fromkeys(emails))[:10]

    seen: set[str] = set()
    team = []
    for m in intel.team:
        key = m.name.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        m.linkedin_url = (
            normalize_linkedin(m.linkedin_url) if m.linkedin_url and normalize_linkedin(m.linkedin_url) in found_linkedin
            else None  # drop LinkedIn URLs the model could not have seen
        ) or None
        team.append(m)
    intel.team = team[:MAX_TEAM]

    if pages_ok <= 1:  # only the homepage was readable -> cap claimed confidence
        intel.confidence_score = min(intel.confidence_score, 0.6)
    return intel


async def enrich_domain(
    raw_domain: str,
    fetcher: Fetcher,
    extractor: Extractor,
    searcher: LinkedInSearcher | None = None,
    max_pages: int = 5,
) -> DomainResult:
    """Process one domain. Never raises; failures are reported in the result."""
    domain = normalize_domain(raw_domain)
    start = time.perf_counter()
    result = DomainResult(domain=domain, status="failed")
    try:
        home = await _fetch_home(fetcher, domain, result.errors)
        if home is None:
            result.pages.append(PageInfo(url=f"https://{domain}", error="homepage unreachable"))
            return result

        home_page = clean_html(home.html, home.final_url)
        pages = [home_page]
        result.pages.append(PageInfo(url=home.final_url, http_status=home.status, chars_sent_to_llm=len(home_page.markdown)))

        targets = discover_pages(home.final_url, home_page.links, limit=max_pages)
        fetched = await asyncio.gather(*(fetcher.fetch(u) for u in targets), return_exceptions=True)
        seen_hashes = {hashlib.md5(home_page.markdown.encode()).hexdigest()}
        for url, res in zip(targets, fetched):
            if isinstance(res, BaseException):
                result.pages.append(PageInfo(url=url, error=f"{type(res).__name__}: {res}"))
                continue
            if not res.ok:
                result.pages.append(PageInfo(url=url, http_status=res.status, error=res.error))
                continue
            page = clean_html(res.html, res.final_url)
            digest = hashlib.md5(page.markdown.encode()).hexdigest()
            if digest in seen_hashes or len(page.markdown) < 200:  # duplicate / soft-404 / empty shell
                result.pages.append(PageInfo(url=url, http_status=res.status, error="skipped: duplicate or empty"))
                continue
            seen_hashes.add(digest)
            pages.append(page)
            result.pages.append(PageInfo(url=res.final_url, http_status=res.status, chars_sent_to_llm=len(page.markdown)))

        context = build_context(pages)
        intel, usage = await extractor.extract(domain, context)
        result.usage.add(usage)
        intel = postprocess(intel, pages, domain, pages_ok=len(pages))

        if searcher and intel.team:
            await searcher.fill_missing(domain.split(".")[0].title(), intel.team)

        result.data = intel
        result.status = "ok" if len(pages) > 1 else "partial"
    except Exception as exc:  # noqa: BLE001 - last line of defence: a domain must never crash the batch
        log.exception("unhandled error for %s", domain)
        result.errors.append(f"{type(exc).__name__}: {exc}")
        result.status = "partial" if result.data else "failed"
    finally:
        result.elapsed_seconds = round(time.perf_counter() - start, 2)
    return result


async def run_batch(
    domains: list[str],
    fetcher: Fetcher,
    extractor: Extractor,
    searcher: LinkedInSearcher | None = None,
    max_pages: int = 5,
    concurrency: int = 2,
) -> tuple[list[DomainResult], Usage]:
    sem = asyncio.Semaphore(concurrency)

    async def one(d: str) -> DomainResult:
        async with sem:
            log.info("processing %s", d)
            return await enrich_domain(d, fetcher, extractor, searcher, max_pages)

    results = await asyncio.gather(*(one(d) for d in domains))
    total = Usage()
    for r in results:
        total.add(r.usage)
    return list(results), total
