"""CLI: python -m lead_enrichment [domains...] [--out output.json]"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from .extractor import Extractor, client_from_env
from .fetcher import BrowserFetcher
from .pipeline import run_batch
from .search import LinkedInSearcher

DEFAULT_DOMAINS = ["postman.com", "supabase.com", "vapi.ai"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="lead_enrichment", description="Autonomous lead enrichment agent")
    p.add_argument("domains", nargs="*", help=f"company domains (default: {' '.join(DEFAULT_DOMAINS)})")
    p.add_argument("--domains-file", help="text file with one domain per line")
    p.add_argument("--out", default="output.json", help="output JSON path (default: output.json)")
    p.add_argument("--max-pages", type=int, default=5, help="max subpages per domain (default: 5)")
    p.add_argument("--concurrency", type=int, default=2, help="domains processed in parallel (default: 2)")
    p.add_argument("--headed", action="store_true", help="show the browser window (debugging)")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


async def amain(args: argparse.Namespace) -> int:
    domains = list(args.domains)
    if args.domains_file:
        domains += [l.strip() for l in Path(args.domains_file).read_text().splitlines() if l.strip()]
    domains = domains or DEFAULT_DOMAINS

    client = client_from_env()
    extractor = Extractor(client)
    tavily = os.getenv("TAVILY_API_KEY")
    searcher = LinkedInSearcher(tavily) if tavily else None

    async with BrowserFetcher(headless=not args.headed) as fetcher:
        results, total = await run_batch(
            domains, fetcher, extractor, searcher, max_pages=args.max_pages, concurrency=args.concurrency
        )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": client.model,
        "linkedin_search_enabled": searcher is not None,
        "totals": total.model_dump(),
        "results": [r.model_dump() for r in results],
    }
    Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    print(f"\n{'domain':<18}{'status':<9}{'pages':>6}{'in_tok':>9}{'out_tok':>9}{'cost_usd':>11}{'conf':>6}")
    for r in results:
        ok_pages = sum(1 for p in r.pages if not p.error)
        conf = f"{r.data.confidence_score:.2f}" if r.data else "-"
        print(f"{r.domain:<18}{r.status:<9}{ok_pages:>6}{r.usage.input_tokens:>9}{r.usage.output_tokens:>9}"
              f"{r.usage.cost_usd:>11.4f}{conf:>6}")
        for err in r.errors[:3]:
            print(f"    ! {err}")
    print(f"\nTotal estimated cost: ${total.cost_usd:.4f}  ->  {args.out}")
    return 0 if any(r.status != "failed" for r in results) else 1


def main() -> None:
    load_dotenv()
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        sys.exit(asyncio.run(amain(args)))
    except (RuntimeError, ValueError, TypeError) as exc:  # config problems: missing browser/API key, bad provider
        sys.exit(f"Error: {exc}")


if __name__ == "__main__":
    main()
