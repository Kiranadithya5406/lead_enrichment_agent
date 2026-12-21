"""Bonus: look up missing LinkedIn profile URLs via Tavily web search."""
from __future__ import annotations

import asyncio
import json
import logging
import re
import urllib.request

from .cleaner import normalize_linkedin
from .models import TeamMember

log = logging.getLogger(__name__)
PROFILE_RE = re.compile(r"https?://(?:[a-z]{2,3}\.)?linkedin\.com/in/[A-Za-z0-9_%\-.]+", re.I)


class LinkedInSearcher:
    def __init__(self, api_key: str, max_lookups: int = 5) -> None:
        self.api_key = api_key
        self.max_lookups = max_lookups

    async def fill_missing(self, company: str, team: list[TeamMember]) -> int:
        """Fill linkedin_url for members lacking one. Returns number of searches performed."""
        searches = 0
        for member in team:
            if member.linkedin_url or searches >= self.max_lookups:
                continue
            searches += 1
            try:
                results = await asyncio.to_thread(self._search, f'{member.name} {company} LinkedIn')
            except Exception as exc:  # network/rate-limit: search is best-effort
                log.warning("LinkedIn search failed for %s: %s", member.name, exc)
                continue
            member.linkedin_url = self._best_match(member.name, results)
        return searches

    def _search(self, query: str) -> list[dict]:
        req = urllib.request.Request(
            "https://api.tavily.com/search",
            data=json.dumps({"query": query, "max_results": 5, "include_domains": ["linkedin.com"]}).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.load(resp).get("results", [])

    @staticmethod
    def _best_match(name: str, results: list[dict]) -> str | None:
        """Accept a profile only if the person's first AND last name appear in its slug/title."""
        tokens = [t for t in re.split(r"\W+", name.lower()) if len(t) > 1]
        if len(tokens) < 2:
            return None
        for r in results:
            url = r.get("url", "")
            if not PROFILE_RE.match(url):
                continue
            haystack = (url + " " + r.get("title", "")).lower()
            if tokens[0] in haystack and tokens[-1] in haystack:
                return normalize_linkedin(url) or None
        return None
