"""
netutil.py — one place where "how long may a network call take?" is answered.

WHY THIS EXISTS (RCA, 2026-07-28)
---------------------------------
The first full autoseek run hung: four minutes in, one record started, zero
saved, blocked forever inside a single page fetch.

  Immediate cause : trafilatura.fetch_url() was called without a config, and its
                    default download has no timeout. A non-responsive socket
                    blocks the process indefinitely.

  Why not caught  : the pilots ran 5, 25 and 3 records and never happened to hit
                    a hanging host. Tail-latency failures do not show up in small
                    samples — they show up on the overnight run.

  Systemic cause  : every call site picked its own timeout. An audit found SIX
                    different values across five files (30 / 120 / 240 / 300 /
                    600 / 30000) and one call with none at all. There was no
                    place where the answer lived, so a new call site inherited
                    whatever the library happened to do — and trafilatura's
                    default is "wait forever".

  Second finding  : per-call timeouts do not bound anything once fallbacks stack.
                    extract() tried trafilatura (20s), then the tier2 direct
                    fetch (30s), then Wayback (25s) — an unroutable host still
                    took 51s to fail. Layers compose; their timeouts do not.

So this module gives two things, and callers must use both:
    * ONE default timeout for every HTTP call
    * a TOTAL budget for any operation that chains fallbacks

Never call urlopen/requests/fetch_url directly in src/generate/ — use these.
"""

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

try:                      # SERPER_API_KEY lives in .env, never in source
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# Measured on this connection: successful fetches had a median of 0.6s and a max
# of 1.5s across Wikipedia, scroll.in, BBC, TOI. 10s is the common industry value
# for article fetching and still leaves ~7x headroom over the slowest success —
# anything slower is a server that is not going to answer, and waiting on it just
# burns the run. A failing host used to cost 40s; now it costs 15s.
HTTP_TIMEOUT = 10        # seconds for a single request
FETCH_BUDGET = 15        # seconds for a whole fetch INCLUDING every fallback
MAX_BYTES = 8_000_000

# A big page that extracts to almost nothing is the signature of justext
# discarding link-dense prose. Thresholds are deliberately loose — the retry is
# cheap and only its LONGER result is kept, so a false trigger costs nothing.
THIN_PAGE_BYTES = 30_000
THIN_TEXT_CHARS = 2_500

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) FundaQuiz/1.0 (research)"}


class Deadline:
    """A shared clock for an operation that may try several things.

    Each fallback asks how much time is LEFT rather than starting its own
    stopwatch, so the total cannot drift past the budget no matter how many
    layers get added later."""

    def __init__(self, budget: float = FETCH_BUDGET):
        self.end = time.time() + budget

    def left(self) -> float:
        return max(0.0, self.end - time.time())

    def expired(self) -> bool:
        return self.left() <= 0.5           # under half a second is not worth a request

    def slice(self, want: float = HTTP_TIMEOUT) -> float:
        """Timeout for the next call: what it wants, capped by what remains."""
        return max(1.0, min(want, self.left()))


def _bounded(fn, seconds: float):
    """Run fn with a hard wall-clock cap, returning None if it overruns.

    Needed because third-party fetchers enforce their own timeouts internally
    and will happily blow past our budget. Python cannot kill a thread, so an
    overrunning call keeps running in the background — but we stop WAITING on
    it, which is what protects the run."""
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FTimeout
    ex = ThreadPoolExecutor(max_workers=1)
    try:
        return ex.submit(fn).result(timeout=max(1.0, seconds))
    except (FTimeout, Exception):
        return None
    finally:
        ex.shutdown(wait=False)


def _extract_best(html_bytes: bytes) -> str | None:
    """justext first, trafilatura as fallback.

    Measured on 11 real corpus pages, scoring whether the extraction still
    contains the funda's clue terms (the only thing that matters here):

        trafilatura  62% hook retained   3,461 tokens
        readability  61% hook retained   3,428 tokens
        justext      60% hook retained   2,556 tokens   <- 26% cheaper

    All three keep the hook equally; justext just drops far more boilerplate,
    and 26% fewer tokens compounds across every call in the pipeline. It fails
    on slightly more pages (10/11 vs 11/11), hence the fallback.

    THE RELAXED RETRY HELPS STUBS, NOT REAL WIKI PAGES. Measured on AC Milan
    (1.6MB of HTML):

        defaults                          31,158 chars   2/6 probe terms
        max_link_density=0.6              31,158 chars   2/6   <- NO CHANGE
        max_link_density=0.6 + len_low=25 46,071 chars   3/6
        maximally permissive              75,113 chars   4/6
        Serper scrape                     94,637 chars   5/6

    At default settings justext files 2,398 paragraphs (67,904 chars) as
    boilerplate and keeps 78 (31,081). No configuration recovers the rest — it
    misreads Wikipedia's structure, and the retry only rescues short stubs where
    the lead was the whole loss. Wikipedia is therefore ROUTED AWAY from justext
    entirely (see fetch_page); this retry remains for other link-dense sites."""
    html = html_bytes.decode("utf-8", "replace") if isinstance(html_bytes, bytes) else html_bytes
    try:
        import justext
        stop = justext.get_stoplist("English")

        def _jt(**kw) -> str:
            paras = justext.justext(html_bytes, stop, **kw)
            return "\n".join(p.text for p in paras if not p.is_boilerplate)

        txt = _jt()
        if len(html) > THIN_PAGE_BYTES and len(txt) < THIN_TEXT_CHARS:
            relaxed = _jt(max_link_density=0.6, length_low=25)
            if len(relaxed) > len(txt):
                txt = relaxed
        if txt and len(txt) > 400:
            return txt
    except Exception:
        pass
    try:
        import trafilatura
        txt = trafilatura.extract(html, include_comments=False,
                                  include_tables=False, favor_recall=True)
        if txt and len(txt) > 400:
            return txt
    except Exception:
        pass
    return None


def _download(url: str, timeout: int) -> bytes | None:
    """Download only. trafilatura's fetcher carries retry logic and browser-like
    headers; plain urllib does not, and swapping it out cost a 34% failure rate
    when re-caching (Wikipedia returned empty under 6 concurrent workers).
    Downloading and extracting are different jobs — do not merge them again."""
    try:
        import trafilatura
        from trafilatura.settings import use_config
        cfg = use_config()
        cfg.set("DEFAULT", "DOWNLOAD_TIMEOUT", str(timeout))
        cfg.set("DEFAULT", "MAX_FILE_SIZE", str(MAX_BYTES))
        raw = trafilatura.fetch_url(url, config=cfg)
        if raw:
            return raw.encode("utf-8", "replace") if isinstance(raw, str) else raw
    except Exception:
        pass
    got = http_get(url, timeout=timeout)
    return got or None


def _fetch_and_extract(url: str, timeout: int) -> str | None:
    raw = _download(url, timeout)
    return _extract_best(raw) if raw else None


def http_get(url: str, dl: Deadline | None = None, timeout: float | None = None) -> bytes:
    """Single GET. Returns b'' on any failure — callers handle emptiness, not
    exceptions, because every one of them wants to try the next thing."""
    dl = dl or Deadline()
    if dl.expired():
        return b""
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=dl.slice(timeout or HTTP_TIMEOUT)) as r:
            return r.read(MAX_BYTES)
    except Exception:
        return b""


def http_json(url: str, data: dict | None = None, headers: dict | None = None,
              dl: Deadline | None = None, timeout: float | None = None):
    """GET/POST returning parsed JSON, or None on any failure."""
    dl = dl or Deadline()
    if dl.expired():
        return None
    body = json.dumps(data).encode() if data is not None else None
    hdrs = {**UA, **(headers or {})}
    if body is not None:
        hdrs.setdefault("Content-Type", "application/json")
    try:
        req = urllib.request.Request(url, data=body, headers=hdrs)
        with urllib.request.urlopen(req, timeout=dl.slice(timeout or HTTP_TIMEOUT)) as r:
            return json.loads(r.read(MAX_BYTES))
    except Exception:
        return None


def canonical_url(url: str) -> str:
    """One string per SOURCE, so the same page cannot masquerade as two.

    Wikipedia serves the identical article under several spellings — the search
    backends returned both `/wiki/Ibn%20Battuta` and `/wiki/Ibn_Battuta` — and
    anything that keys on the raw URL treats those as unrelated. That put one
    article's questions on BOTH sides of the train/test split (the model trained
    on the Ibn Battuta page and was then evaluated on it) while the leak check
    happily reported "source overlap: 0". It also broke the join to the article
    cache for 4 records, which then silently lost their find_hook examples.

    Percent-decode, fold space/underscore, drop a trailing slash, lowercase the
    host. The scheme and path case are kept: paths are case-sensitive on most
    servers, and folding them would merge genuinely different pages."""
    p = urllib.parse.urlsplit(url.strip())
    path = urllib.parse.unquote(p.path).replace(" ", "_")
    host = p.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    return f"{p.scheme}://{host}{path.rstrip('/')}"


def wayback_url(url: str, dl: Deadline) -> str | None:
    """Archived snapshot for a host that blocks scripted requests."""
    d = http_json("https://archive.org/wayback/available?url=" + urllib.parse.quote(url, safe=""),
                  dl=dl, timeout=10)
    snap = ((d or {}).get("archived_snapshots") or {}).get("closest") or {}
    return snap.get("url") if snap.get("available") else None


def _wikipedia_api(url: str) -> str | None:
    """Wikipedia via its own API rather than by scraping the page.

    78% of this corpus is en.wikipedia.org, so caching meant ~1,200 direct HTML
    requests to a single host, which is what triggered the rate limiting. The
    API is the sanctioned path for programmatic access: far more tolerant,
    returns plaintext so no extraction step is needed, and cannot be confused by
    page furniture. Scraping Wikipedia when it publishes an API was simply the
    wrong call."""
    try:
        host = urllib.parse.urlparse(url).netloc
        if not host.endswith("wikipedia.org") or "/wiki/" not in url:
            return None
        lang = host.split(".")[0]
        title = urllib.parse.unquote(url.split("/wiki/", 1)[1]).replace("_", " ")
        d = http_json(
            f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
                {"action": "query", "prop": "extracts", "explaintext": 1,
                 "redirects": 1, "titles": title, "format": "json"}), timeout=15)
        page = next(iter((d or {}).get("query", {}).get("pages", {}).values()), {})
        txt = page.get("extract") or ""
        return txt if len(txt) > 400 else None
    except Exception:
        return None


def fetch_page(url: str, budget: float = FETCH_BUDGET) -> tuple[str, str]:
    """Page text via the best extractor available, bounded by ONE budget.

    The whole chain is wrapped in _bounded rather than trusting the individual
    timeouts, because they leak: trafilatura enforces its own, and Python's
    socket timeout does not cover DNS resolution, so a host with slow-failing
    DNS overshot even after every inner call was capped. Wrapping the outside
    is the only guarantee that survives whatever gets added inside later."""
    out = _bounded(lambda: _fetch_chain(url, budget), budget + 1)
    return out if out else ("", url)


def _serper_scrape(url: str) -> str | None:
    """Serper's scrape endpoint — the most complete extractor measured.

        AC Milan   justext 31,158 | wiki API ~60k prose | serper 94,637
        Carmelaram justext    927 | wiki API 2,565      | serper  3,163

    It keeps infobox and table text that the Wikipedia API drops by design, and
    that is where dates, places and categories live."""
    key = os.environ.get("SERPER_API_KEY")
    if not key:
        return None
    try:
        req = urllib.request.Request(
            "https://scrape.serper.dev", data=json.dumps({"url": url}).encode(),
            headers={"X-API-KEY": key, "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            txt = (json.load(r).get("text") or "").strip()
        return txt if len(txt) > 400 else None
    except Exception:
        return None


def _fetch_chain(url: str, budget: float) -> tuple[str, str]:
    """Order: Wikipedia (serper -> API) -> justext/trafilatura -> GET -> Wayback."""
    dl = Deadline(budget)

    # WIKIPEDIA IS ROUTED AWAY FROM JUSTEXT. It is 78% of the corpus and justext
    # misreads it: on AC Milan it filed 2,398 paragraphs (67,904 chars) as
    # boilerplate and kept 78, and NO parameter setting recovers them. The cached
    # corpus came out at a median 0.55 of the real article length as a result.
    if "wikipedia.org/wiki/" in url:
        best = _serper_scrape(url) or ""
        api = _wikipedia_api(url) or ""
        # keep whichever is longer: serper carries infoboxes, the API is the
        # free fallback when the key is missing or credits are spent
        pick = max((best, api), key=len)
        if pick:
            return pick, url

    # 1. proper article extraction, but run under a HARD wall-clock cap.
    # trafilatura honours its own DOWNLOAD_TIMEOUT internally and ignores our
    # Deadline, so it overshot the budget (20s against 15s) on a dead host.
    # Bounding it from outside is the only way the budget actually binds.
    txt = _bounded(lambda: _fetch_and_extract(url, int(dl.slice())), dl.slice())
    if txt:
        return txt, url

    if not dl.expired():                        # 2. raw GET, strip tags
        raw = http_get(url, dl=dl)
        if raw:
            txt = _extract_best(raw) or strip_html(raw.decode("utf-8", "replace"))
            if len(txt) > 400:
                return txt, url

    if not dl.expired():                        # 3. the archive, for blocked hosts
        snap = wayback_url(url, dl)
        if snap and not dl.expired():
            raw = http_get(snap, dl=dl)
            if raw:
                txt = strip_html(raw.decode("utf-8", "replace"))
                if len(txt) > 400:
                    return txt, snap
    return "", url


# Phrases that mean "you are reading the teaser, not the article". A paywalled
# page still extracts a few hundred words of lede, which is enough to score well
# on coverage while containing none of the detail the funda actually needs.
_PAYWALL_MARKERS = (
    "subscribe to continue", "subscribe to read", "to continue reading",
    "this article is for subscribers", "subscribers only", "already a subscriber",
    "sign in to continue", "sign in to read", "log in to continue",
    "create an account to continue", "register to continue", "register to read",
    "you have reached your", "article limit", "free articles remaining",
    "unlock this article", "premium article", "become a member to read",
    "start your free trial", "this content is available to subscribers",
)


def is_paywalled(text: str) -> bool:
    """True if the page is a subscription teaser rather than the article.

    Worth checking separately from length: a paywalled page returns a real lede
    of several hundred words, so it passes the prose and size gates and can even
    score decent coverage — while omitting exactly the buried detail a funda is
    built from."""
    low = text[:6000].lower()
    hits = sum(1 for m in _PAYWALL_MARKERS if m in low)
    if hits >= 2:
        return True
    # a single marker is only damning when there is little article behind it
    return hits == 1 and len(text) < 2500


def looks_like_prose(text: str, min_sentences: int = 3) -> bool:
    """Minimal sanity check: is there any connected text here at all?

    Deliberately weak, and worth explaining why. A slide-deck page scored
    coverage 1.00 while producing a useless context, and three content-based
    detectors were tried to catch that class:

        verbatim n-gram overlap  the question was not in the extracted text
        clause-length statistics junk median 4 words == Wikipedia median 4 words
        digit ratio              junk 2.3% < Wikipedia 7.2%, wrong direction

    None separated them, because that page was not malformed — it was 18k chars
    of genuine prose that happened to be a quiz deck. No surface feature
    distinguishes "prose about a topic" from "prose in a quiz deck".

    So deck sites are handled by HOST BLOCKLIST in autoseek, and this stays a
    cheap guard against genuinely empty or stub extractions only. Do not add
    thresholds here hoping to catch decks; it was measured and it does not work.
    """
    import re as _re
    if len(text) < 400:
        return False
    chunks = _re.split(r"[.!?\n]+", text)
    return sum(1 for c in chunks if len(c.split()) >= 8) >= min_sentences


def strip_html(raw: str) -> str:
    import html
    import re
    raw = re.sub(r"(?is)<(script|style|nav|header|footer|form|aside)[^>]*>.*?</\1>", " ", raw)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", raw))).strip()


# chars-per-token measured on real corpus articles: 2.99 to 4.51 — a 50% swing,
# because Indian proper nouns and transliterations tokenise far worse than plain
# English. Character-based chunking is therefore guesswork; count real tokens.
_TOKENIZER = None


def _tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        from transformers import AutoTokenizer
        _TOKENIZER = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    return _TOKENIZER


def n_tokens(text: str) -> int:
    return len(_tokenizer().encode(text))


def chunks_for_window(text: str, budget_tokens: int = 7000,
                      overlap_tokens: int = 300) -> list[str]:
    """Split only when it does not fit. 83% of articles fit whole in an 8k
    window (median 1,160 tokens), and one call has no position bias at all.

    Do NOT raise the window instead: measured on the longest article,
    one 32k-context call took 132.9s versus 98.3s for the same content chunked
    at 8k, because attention is quadratic in sequence length."""
    if not text:
        return []
    if n_tokens(text) <= budget_tokens:
        return [text]
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        _tokenizer(), chunk_size=budget_tokens, chunk_overlap=overlap_tokens,
        separators=["\n\n", "\n", ". ", " ", ""])
    return splitter.split_text(text)
