"""Crawl a website (same domain only) and save each page as a markdown file in data/knowledge/.

Usage (PowerShell or bash):
    python scripts/scrape_site.py https://bingold.to --max-pages 25

Be polite: it waits between requests and respects robots.txt. Review the output files before ingesting,
and only use content you are permitted to use.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from urllib import robotparser
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402

HEADERS = {"User-Agent": "AurumIQ-research-bot/1.0 (educational project)"}


def clean_page(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "svg", "form"]):
        tag.decompose()
    title = (soup.title.string or "page").strip() if soup.title else "page"
    lines = []
    for el in soup.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        text = " ".join(el.get_text(" ", strip=True).split())
        if len(text) < 3:
            continue
        if el.name in {"h1", "h2", "h3", "h4"}:
            lines.append(f"\n{'#' * int(el.name[1])} {text}")
        elif el.name == "li":
            lines.append(f"- {text}")
        else:
            lines.append(text)
    return title, "\n".join(lines).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--max-pages", type=int, default=25)
    ap.add_argument("--delay", type=float, default=1.0)
    args = ap.parse_args()

    base = urlparse(args.url)
    rp = robotparser.RobotFileParser(f"{base.scheme}://{base.netloc}/robots.txt")
    try:
        rp.read()
    except Exception:
        rp = None

    out_dir = config.KNOWLEDGE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    seen, queue, saved = set(), [args.url], 0

    while queue and saved < args.max_pages:
        url = queue.pop(0).split("#")[0]
        if url in seen:
            continue
        seen.add(url)
        if rp and not rp.can_fetch(HEADERS["User-Agent"], url):
            print(f"skip (robots): {url}")
            continue
        try:
            r = requests.get(url, headers=HEADERS, timeout=20)
            r.raise_for_status()
        except Exception as exc:
            print(f"fail: {url} ({exc})")
            continue
        if "text/html" not in r.headers.get("content-type", ""):
            continue

        title, body = clean_page(r.text)
        if len(body.split()) >= 40:
            slug = re.sub(r"[^a-z0-9]+", "-", (urlparse(url).path.strip("/") or "home").lower()).strip("-")
            path = out_dir / f"web_{slug}.md"
            path.write_text(f"# {title}\n\nSource: {url}\n\n{body}\n", encoding="utf-8")
            saved += 1
            print(f"saved: {path.name} ({len(body.split())} words)")

        for a in BeautifulSoup(r.text, "html.parser").find_all("a", href=True):
            link = urljoin(url, a["href"]).split("#")[0]
            if urlparse(link).netloc == base.netloc and link not in seen:
                queue.append(link)
        time.sleep(args.delay)

    print(f"\nDone. {saved} pages saved to {out_dir}. Now run: python scripts/ingest.py")


if __name__ == "__main__":
    main()
