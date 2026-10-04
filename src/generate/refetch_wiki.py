"""
refetch_wiki.py — re-fetch cached articles that the HTML extractor mangled.

The cache was built in two eras. Early on, Wikipedia pages went through the
generic HTML path, where justext classified the lead paragraph as boilerplate and
threw it away. The Wikipedia API route was added later, when the 34%
fetch-failure rate was fixed, so everything cached before that is missing its
summary:

    Carmelaram    LIVE 2,565 ch  "Carmelaram is a suburb of Bangalore..."
                CACHED   927 ch  "History\\nOriginally Carmelite Priests..."

That is the worst part to lose. A Wikipedia lead states what the thing is, when,
who and why it matters — the densest quiz material on the page. Questions were
being judged "unsupported by their source" when the source did support them and
we had deleted the supporting paragraph.

WHY FULL EXTRACTS, NOT JUST THE LEAD
  Prepending the missing lead was tried and rejected: justext removed MORE than
  the lead, so the repair would have looked complete while leaving the article
  half gone.

      Carmelaram   cached 927 + lead 400 = 1,327  vs full 2,565  -> 1,238 lost
      Dear Basket. cached 2,379 + lead 700 = 3,079 vs full 3,712 ->   633 lost

  A cache that looks repaired but is not is worse than one that is obviously
  broken. The API caps full extracts at ONE page per request, so this is
  necessarily sequential.

RATE LIMITING IS REAL
  The first attempt used 4 threads at 0.1s and got HTTP 429 with a 96% failure
  rate — and the block outlasted the run, which made a follow-up test look like
  "slower is worse" and sent me chasing the wrong cause. One request at a time
  with backoff, and it self-heals if we are still throttled.

SAFETY
  Only REPLACES with a strictly LONGER text. A short response (disambiguation,
  redirect miss, throttled error) is discarded, so a bad fetch cannot degrade a
  good entry, and re-running is harmless.

    python3 -m src.generate.refetch_wiki --dry-run
    python3 -m src.generate.refetch_wiki
"""

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from dotenv import load_dotenv

from src.generate.netutil import UA, _download, _extract_best

load_dotenv()
from src.generate.store import get_conn

PAUSE = 1.5       # one request at a time
THIN = 2_500      # below this a cached article is suspect
MAX_RETRY = 5

_SECTION = re.compile(
    r"^(Production|Early life|History|Plot|Background|Career|Reception|Legacy|"
    r"Overview|Biography|Development|Synopsis|Cast|Etymology|Origins?|Description|"
    r"Geography|Culture|Formation|Life|Career and)\b")


def lead_missing(text: str) -> bool:
    return bool(_SECTION.match((text or "").strip()))


def _title(url: str) -> str:
    return urllib.parse.unquote(url.split("/wiki/", 1)[1]).replace("_", " ")


def serper_scrape(url: str) -> str | None:
    """Serper's scrape endpoint. Measured the most complete of the three on
    Carmelaram — 3,163 chars vs 2,565 from the Wikipedia API and 2,310 from
    relaxed justext — because it keeps INFOBOX and table text that
    prop=extracts drops by design, and that is where dates, places and
    categories live. Not universal: awoiaf.westeros.org returns HTTP 500, hence
    the fallback chain."""
    key = os.environ.get("SERPER_API_KEY")
    if not key:
        return None
    try:
        req = urllib.request.Request(
            "https://scrape.serper.dev",
            data=json.dumps({"url": url}).encode(),
            headers={"X-API-KEY": key, "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=90) as r:
            return (json.load(r).get("text") or "").strip() or None
    except Exception:
        return None


def fetch_full(title: str, lang: str = "en") -> str | None:
    """Full plaintext extract, backing off on 429 rather than giving up. A
    swallowed 429 is what produced the 96%-failure run that looked like a
    parsing bug for an hour."""
    q = urllib.parse.urlencode({
        "action": "query", "prop": "extracts", "explaintext": 1,
        "redirects": 1, "format": "json", "titles": title})
    url = f"https://{lang}.wikipedia.org/w/api.php?{q}"
    delay = 5.0
    for attempt in range(MAX_RETRY):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA),
                                        timeout=40) as r:
                d = json.load(r)
            p = next(iter(d.get("query", {}).get("pages", {}).values()), {})
            return p.get("extract") or None
        except urllib.error.HTTPError as e:
            if e.code != 429:
                return None
            print(f"      429 — backing off {delay:.0f}s", flush=True)
            time.sleep(delay)
            delay *= 2
        except Exception:
            return None
    return None


def run(dry: bool) -> None:
    conn = get_conn()
    rows = conn.execute(
        "SELECT url, text FROM articles WHERE status = 'ok' AND text IS NOT NULL").fetchall()
    print(f"  cached articles : {len(rows):,}")
    # Two damage signatures: opens on a section heading (lead discarded), or is
    # implausibly short. The second catches non-Wikipedia wikis, which the API
    # repair cannot touch — awoiaf.westeros.org cached 623 chars for a page that
    # re-extracts to 3,265 once max_link_density is relaxed.
    todo = [(u, t) for u, t in rows if lead_missing(t) or len(t) < THIN]
    print(f"  suspected damaged: {len(todo):,}")
    if not todo:
        print("  nothing to repair."); conn.close(); return

    updates, skipped, failed, gained = [], 0, 0, 0
    for i, (u, old) in enumerate(todo, 1):
        # Try every route and keep the LONGEST. They fail on different pages and
        # capture different parts (Serper keeps infoboxes, the API drops them),
        # so ranking them fixed would lose material on some pages either way.
        cands = [serper_scrape(u)]
        if "wikipedia.org/wiki/" in u:
            cands.append(fetch_full(_title(u),
                                    urllib.parse.urlparse(u).netloc.split(".")[0]))
        else:
            raw = _download(u, 20)                 # now retries relaxed on thin pages
            cands.append(_extract_best(raw) if raw else None)
        cands = [c for c in cands if c]
        new = max(cands, key=len) if cands else None
        time.sleep(PAUSE)
        if not new:
            failed += 1
        elif len(new) > len(old):
            gained += len(new) - len(old)
            updates.append((new, u))
        else:
            skipped += 1
        if i % 25 == 0:
            print(f"    {i}/{len(todo)}  repaired {len(updates)}  failed {failed}", flush=True)
    print(f"\n  repaired (longer) : {len(updates):,}")
    print(f"  cached was better : {skipped:,}")
    print(f"  fetch failed      : {failed:,}")
    print(f"  text recovered    : {gained/1000:,.0f}K chars")

    if dry:
        print("\n  DRY RUN — nothing written."); conn.close(); return
    conn.executemany("UPDATE articles SET text = ? WHERE url = ?", updates)
    conn.commit(); conn.close()
    print(f"\n  updated {len(updates):,} rows (longer text only, nothing shortened).")


def main():
    p = argparse.ArgumentParser(description="Re-fetch mangled Wikipedia articles.")
    p.add_argument("--dry-run", action="store_true")
    run(p.parse_args().dry_run)


if __name__ == "__main__":
    main()
