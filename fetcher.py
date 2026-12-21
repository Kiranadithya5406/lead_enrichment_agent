"""Headless-browser page retrieval with retries, timeouts and bot-block detection."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from playwright.async_api import Browser, BrowserContext, Playwright, async_playwright
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import TimeoutError as PlaywrightTimeout

log = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
BLOCK_MARKERS = (
    "just a moment",
    "attention required",
    "access denied",
    "verify you are human",
    "are you a robot",
    "captcha",
    "request blocked",
)
SKIPPED_RESOURCES = {"image", "media", "font"}  # not needed for text; speeds up loads


@dataclass
class FetchResult:
    url: str
    final_url: str
    status: int | None
    html: str = ""
    error: str | None = None
    blocked: bool = False

    @property
    def ok(self) -> bool:
        return self.error is None and not self.blocked and self.status is not None and self.status < 400


class BrowserFetcher:
    """Async context manager wrapping one shared Chromium instance."""

    def __init__(
        self,
        headless: bool = True,
        timeout_ms: int = 25_000,
        retries: int = 2,
        max_parallel_pages: int = 3,
    ) -> None:
        self.headless = headless
        self.timeout_ms = timeout_ms
        self.retries = retries
        self._sem = asyncio.Semaphore(max_parallel_pages)
        self._pw: Playwright | None = None
        self._browser: Browser | None = None
        self._ctx: BrowserContext | None = None

    async def __aenter__(self) -> "BrowserFetcher":
        self._pw = await async_playwright().start()
        try:
            self._browser = await self._pw.chromium.launch(headless=self.headless)
        except PlaywrightError as exc:
            await self._pw.stop()
            raise RuntimeError(
                "Could not launch Chromium. Run `playwright install chromium` first. "
                f"Original error: {exc}"
            ) from exc
        self._ctx = await self._browser.new_context(
            user_agent=USER_AGENT, viewport={"width": 1366, "height": 900}, locale="en-US"
        )
        await self._ctx.route(
            "**/*",
            lambda route: route.abort()
            if route.request.resource_type in SKIPPED_RESOURCES
            else route.continue_(),
        )
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        for closer in (self._ctx, self._browser):
            if closer:
                try:
                    await closer.close()
                except PlaywrightError:
                    pass
        if self._pw:
            await self._pw.stop()

    async def fetch(self, url: str) -> FetchResult:
        """Fetch one URL. Never raises: failures are returned in FetchResult.error."""
        assert self._ctx is not None, "use `async with BrowserFetcher()`"
        async with self._sem:
            last = FetchResult(url, url, None, error="not attempted")
            for attempt in range(self.retries + 1):
                last = await self._fetch_once(url)
                if last.ok or last.status in (400, 401, 404, 410):  # retrying won't help
                    return last
                if attempt < self.retries:
                    delay = 2**attempt + (2 if last.status == 429 else 0)
                    log.info("retry %d for %s (%s) in %ss", attempt + 1, url, last.error or last.status, delay)
                    await asyncio.sleep(delay)
            return last

    async def _fetch_once(self, url: str) -> FetchResult:
        assert self._ctx is not None
        page = await self._ctx.new_page()
        try:
            resp = await page.goto(url, wait_until="domcontentloaded", timeout=self.timeout_ms)
            status = resp.status if resp else None
            # Let client-side frameworks render; best effort only (some sites never go idle).
            try:
                await page.wait_for_load_state("networkidle", timeout=6_000)
            except PlaywrightTimeout:
                pass
            await self._scroll(page)
            html = await page.content()
            title = (await page.title()).lower()
            blocked = status in (403, 429, 503) or (
                len(html) < 20_000 and any(m in title or m in html[:5000].lower() for m in BLOCK_MARKERS)
            )
            error = None
            if blocked:
                error = f"blocked by anti-bot protection (HTTP {status})"
            elif status is not None and status >= 400:
                error = f"HTTP {status}"
            return FetchResult(url, page.url, status, html, error, blocked)
        except PlaywrightTimeout:
            return FetchResult(url, url, None, error=f"timeout after {self.timeout_ms} ms")
        except PlaywrightError as exc:
            return FetchResult(url, url, None, error=f"browser error: {str(exc).splitlines()[0][:200]}")
        finally:
            await page.close()

    @staticmethod
    async def _scroll(page) -> None:
        """Scroll to trigger lazy-loaded sections (team grids, logos, etc.)."""
        try:
            for _ in range(4):
                await page.mouse.wheel(0, 1800)
                await page.wait_for_timeout(250)
        except PlaywrightError:
            pass
