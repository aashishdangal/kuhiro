"""Collect air-pollution news photos from Nepali outlets, with day-level PM2.5 context.

Grade "news" only: never in the manifest, never trained on, never redistributed (log.md
D70, and the header of configs/collect_news.yaml for why).

Steps, all resumable and append-only under data/raw/:
  1. walk each outlet's tag pages until a 404, collecting article URLs
  2. fetch each article once; keep its HTML gzipped as received
  3. parse title, publication time, images, captions and photo credits
  4. keep articles about the valley's air (configs: relevance)
  5. download each article image once (unless --no-images)
  6. write data/processed/news_photos.csv: one row per image, with the official stations'
     daily mean PM2.5 for the article's day AND the image's upload day, and a file-photo flag

Usage:
    python -m src.ingest.fetch_news --config configs/collect_news.yaml
    python -m src.ingest.fetch_news --config configs/collect_news.yaml --no-images
"""

from __future__ import annotations

import argparse
import collections
import csv
import gzip
import hashlib
import re
import statistics
import time
from datetime import date, datetime, timedelta
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
import yaml

from src.ingest.fetch_commons import append_jsonl, now_utc, read_jsonl
from src.label.epa_pm25 import aqi_from_pm25
from src.label.sources import nepal_local_date, parse_utc
from src.nepal_time import to_local

TABLE_COLUMNS = [
    "photo_id", "outlet", "article_url", "article_title", "published_local", "article_date",
    "image_url", "image_upload_date", "upload_precision", "caption", "credit",
    "file_photo", "file_photo_reason",
    # Day-level context, never a label. pm25_* in ug/m3; aqi_* is the US EPA PM2.5
    # sub-index of the same number (which EPA table is still unverified, D18).
    "pm25_article_day", "aqi_article_day",            # AirNow day mean
    "pm25_peak_hour", "aqi_peak_hour",                # AirNow worst hour that day
    "doenv_valley_max_pm25", "doenv_valley_max_station", "aqi_doenv_valley_max",
    "pm25_lowcost_median", "aqi_lowcost_median",      # valley low-cost stations, median of
    "n_lowcost_stations", "lowcost_source",           # day means (openaq | aqicn_log)
    "aqi_quoted_in_article",                          # what the story itself says
    "pm25_previous_day", "pm25_upload_day", "file", "sha256", "licence", "grade",
    # Hand-supplied leads only (D70 addendum).
    "lead_publication", "lead_photographer", "lead_note",
    "date_basis",        # which date the context columns use: stated_capture | filename_time | publication
    "stated_capture",    # a capture date/time the source itself states, verbatim
]


# --- HTML parsing (stdlib only) ---------------------------------------------------


class ArticleParser(HTMLParser):
    """Collects meta tags, links, and images with the figcaption around them."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.meta: dict[str, str] = {}
        self.links: list[str] = []
        self.images: list[dict[str, str]] = []
        self.text: list[str] = []
        self.title = ""
        self._in_title = self._in_caption = False
        self._figure: list[dict[str, str]] | None = None
        self._caption: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ("script", "style", "noscript"):
            self._skip_depth += 1
        elif tag == "meta":
            key = a.get("property") or a.get("name")
            if key and a.get("content") and key not in self.meta:
                self.meta[key] = a["content"]
        elif tag == "a" and a.get("href"):
            self.links.append(a["href"])
        elif tag == "title":
            self._in_title = True
        elif tag == "figure":
            self._figure = []
        elif tag == "figcaption":
            self._in_caption, self._caption = True, []
        elif tag == "img":
            src = a.get("data-src") or a.get("data-lazy-src") or a.get("src") or ""
            if a.get("srcset") and not src.startswith("http"):
                src = a["srcset"].split(",")[-1].strip().split(" ")[0]
            if src:
                img = {"src": src, "alt": a.get("alt", ""), "caption": ""}
                self.images.append(img)
                if self._figure is not None:
                    self._figure.append(img)

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript"):
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag == "title":
            self._in_title = False
        elif tag == "figcaption":
            self._in_caption = False
            caption = " ".join("".join(self._caption).split())
            for img in self._figure or []:
                img["caption"] = caption
        elif tag == "figure":
            self._figure = None

    def handle_data(self, data):
        if self._skip_depth:
            return
        if self._in_title:
            self.title += data
        if self._in_caption:
            self._caption.append(data)
        self.text.append(data)


def parse_article(html_text: str, url: str) -> dict:
    p = ArticleParser()
    p.feed(html_text)
    title = unescape(p.meta.get("og:title") or p.title).strip()
    published = (p.meta.get("article:published_time") or "")
    if not published:
        found = re.search(r'"datePublished"\s*:\s*"([^"]+)"', html_text)
        published = found.group(1) if found else ""
    images = [{**img, "src": urljoin(url, img["src"])} for img in p.images]
    og = p.meta.get("og:image")
    if og:
        images.insert(0, {"src": urljoin(url, og), "alt": "", "caption": ""})
    return {"title": title, "published": published, "images": images,
            "links": [urljoin(url, h) for h in p.links],
            "text": " ".join(" ".join(p.text).split())}


# --- dates, relevance, file photos ------------------------------------------------


def upload_date(image_url: str) -> tuple[date | None, str]:
    """When was this image put on the server? Returns (date, precision).

    WordPress keeps /uploads/YYYY/MM/ (month precision); Nepali Times prefixes the file
    name with YYYYMMDDhhmmss (day precision). Neither is the capture date, only an upper
    bound on it - but it is enough to catch an old photo recycled for a new story.
    """
    found = re.search(r"/uploads/(20\d{2})/(\d{2})/", image_url)
    if found:
        return date(int(found.group(1)), int(found.group(2)), 1), "month"
    found = re.search(r"/(20\d{2})(\d{2})(\d{2})\d{6}_", image_url)
    if found:
        try:
            return date(int(found.group(1)), int(found.group(2)), int(found.group(3))), "day"
        except ValueError:
            return None, ""
    return None, ""


def article_date(published: str) -> tuple[date | None, str]:
    """Nepal-local publication date and the local timestamp string."""
    if not published:
        return None, ""
    try:
        moment = datetime.fromisoformat(published.replace("Z", "+00:00"))
    except ValueError:
        return None, ""
    # A stamp without a zone is taken as Nepal time: that is what these outlets publish in.
    local = to_local(moment) if moment.tzinfo else moment
    return local.date(), local.strftime("%Y-%m-%d %H:%M")


def relevant(article: dict, rules: dict) -> bool:
    text = (article["title"] + " " + article["text"][:6000]).lower()
    title = article["title"].lower()
    if any(word in title for word in rules.get("exclude_title") or []):
        return False
    return (any(w in text for w in rules["place"]) and any(w in text for w in rules["air"]))


def file_photo(caption: str, uploaded: date | None, precision: str, published: date | None,
               config: dict) -> tuple[bool, str]:
    low = (caption or "").lower()
    for word in config.get("file_photo_words") or []:
        if word in low:
            return True, f"caption says '{word}'"
    if uploaded and published:
        if precision == "day" and (published - uploaded).days > int(config["file_photo_gap_days"]):
            return True, f"uploaded {(published - uploaded).days} days before the article"
        if precision == "month" and (published.year, published.month) > (uploaded.year, uploaded.month):
            return True, f"uploaded {uploaded:%Y-%m}, article {published:%Y-%m}"
    return False, ""


def credit_of(caption: str, text: str) -> str:
    found = re.search(r"(?:photo|photos|image)s?\s*(?:courtesy)?\s*[:\-]\s*([^|.\n]{2,60})",
                      caption or "", re.I)
    if found:
        return found.group(1).strip()
    found = re.search(r"Photos?:\s*([A-Z][A-Za-z .]{2,40})", text)
    return found.group(1).strip() if found else ""


# --- station context --------------------------------------------------------------


def load_daily_official(stations: list[str], hourly: Path = Path("data/interim/aq_hourly.csv")
                        ) -> dict[str, dict[str, float]]:
    """{local date: {"mean", "peak"}} over the official stations' hours that day.

    Both, because a news story quotes the worst hour, not the day's average: on
    2021-01-08 the day mean was 77.6 ug/m3 (AQI 162) while the article said "AQI 300+".
    """
    by_day: dict[str, list[float]] = collections.defaultdict(list)
    with hourly.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["station_id"] in stations and row["pm25"]:
                value = float(row["pm25"])
                if value > 0:
                    by_day[nepal_local_date(parse_utc(row["hour_utc"]))].append(value)
    return {d: {"mean": statistics.fmean(v), "peak": max(v)}
            for d, v in by_day.items() if len(v) >= 12}


def load_doenv_valley_max(names: list[str], daily: Path = Path("data/interim/aq_daily.csv")
                          ) -> dict[str, tuple[float, str]]:
    """{local date: (highest DoENV daily mean in the valley, which station)}.

    Articles often quote the worst station in the city (Ratnapark, Pulchowk ...), which
    the two AirNow monitors do not see. DoENV daily covers 2016-08 to 2024-12.
    """
    best: dict[str, tuple[float, str]] = {}
    if not daily.exists():
        return best
    with daily.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["station_name"] in names and row["pm25"]:
                value = float(row["pm25"])
                if value > 0 and value > best.get(row["date_local"], (-1.0, ""))[0]:
                    best[row["date_local"]] = (value, row["station_name"])
    return best


def _excluded_station_ids(path: Path = Path("configs/label_station.yaml")) -> set[str]:
    if not path.exists():
        return set()
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {str(e["id"]) for e in config.get("excluded_stations") or [] if "id" in e}


def load_daily_lowcost_valley(bbox: list[float]) -> dict[str, tuple[float, int, str]]:
    """{local date: (median of valley low-cost station day means, n stations, source)}.

    The fallback for dates the official monitors miss: the Embassy stopped 2026-06 and Phora
    Durbar 2025-03, so every recent story would otherwise have no context. A MEDIAN across
    stations, because one faulty low-cost sensor (D19, D57) must not set the number. OpenAQ
    hourly first; the aqicn log (inverted US AQI, D18) only for days OpenAQ does not reach.
    Blocklisted stations (configs/label_station.yaml) are left out, as in labelling.
    """
    west, south, east, north = bbox
    excluded = _excluded_station_ids()
    valley: set[str] = set()
    with Path("data/interim/stations.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                lat, lon = float(row["latitude"]), float(row["longitude"])
            except (TypeError, ValueError):
                continue
            if (row["station_type"] == "lowcost" and row["station_id"] not in excluded
                    and west <= lon <= east and south <= lat <= north):
                valley.add(row["station_id"])

    def collapse(values: dict[tuple[str, str], list[float]], need: int, source: str,
                 out: dict[str, tuple[float, int, str]]) -> None:
        per_day: dict[str, list[float]] = collections.defaultdict(list)
        for (day, _station), v in values.items():
            if len(v) >= need:
                per_day[day].append(statistics.fmean(v))
        for day, means in per_day.items():
            if day not in out and len(means) >= 3:
                out[day] = (statistics.median(means), len(means), source)

    out: dict[str, tuple[float, int, str]] = {}
    hourly: dict[tuple[str, str], list[float]] = collections.defaultdict(list)
    with Path("data/interim/aq_hourly.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["station_id"] in valley and row["pm25"] and float(row["pm25"]) > 0:
                hourly[(nepal_local_date(parse_utc(row["hour_utc"])), row["station_id"])].append(float(row["pm25"]))
    collapse(hourly, 12, "openaq", out)

    log = Path("data/interim/measurements.csv")
    if log.exists():
        readings: dict[tuple[str, str], list[float]] = collections.defaultdict(list)
        with log.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    lat, lon, value = float(row["latitude"]), float(row["longitude"]), float(row["pm25_ugm3"])
                except (TypeError, ValueError):
                    continue
                if value > 0 and west <= lon <= east and south <= lat <= north:
                    readings[(nepal_local_date(parse_utc(row["reading_time_utc"])), row["station_id"])].append(value)
        collapse(readings, 12, "aqicn_log", out)  # 30-min readings: >= 6 h of a day
    return out


def fill_context(row: dict[str, str], day_date: date | None, daily: dict, doenv: dict,
                 lowcost: dict | None = None) -> None:
    """Fill the day-level PM2.5 / AQI columns for one local date (context, never a label)."""
    if day_date is None:
        return
    day = day_date.isoformat()
    if lowcost and day in lowcost:
        value, n, source = lowcost[day]
        row.update({"pm25_lowcost_median": f"{value:.1f}", "aqi_lowcost_median": str(aqi_from_pm25(value)),
                    "n_lowcost_stations": str(n), "lowcost_source": source})
    if day in daily:
        mean, peak = daily[day]["mean"], daily[day]["peak"]
        row.update({"pm25_article_day": f"{mean:.1f}", "aqi_article_day": str(aqi_from_pm25(mean)),
                    "pm25_peak_hour": f"{peak:.1f}", "aqi_peak_hour": str(aqi_from_pm25(peak))})
    if day in doenv:
        value, station = doenv[day]
        row.update({"doenv_valley_max_pm25": f"{value:.1f}", "doenv_valley_max_station": station,
                    "aqi_doenv_valley_max": str(aqi_from_pm25(value))})
    prev = (day_date - timedelta(days=1)).isoformat()
    row["pm25_previous_day"] = f"{daily[prev]['mean']:.1f}" if prev in daily else ""


_AQI_QUOTE = re.compile(r"(?:\bAQI\b|air quality index)[^0-9.]{0,40}?(\d{2,3})\b", re.I)


def aqi_quoted(text: str) -> str:
    """AQI numbers the article itself quotes, in order, e.g. "300;380". Context only:
    some are about other cities or other days, and which scale they use is unstated."""
    found = [m for m in _AQI_QUOTE.findall(text) if 20 <= int(m) <= 999]
    return ";".join(dict.fromkeys(found))


# --- the crawl --------------------------------------------------------------------


class Polite:
    def __init__(self, config: dict) -> None:
        self.session = requests.Session()
        self.session.headers["User-Agent"] = config["user_agent"]
        self.interval = float(config.get("min_interval_s", 2.0))
        self._last = 0.0

    def get(self, url: str) -> requests.Response | None:
        wait = self.interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        try:
            return self.session.get(url, timeout=40)
        except requests.RequestException:
            return None


def crawl_tags(client: Polite, name: str, outlet: dict, config: dict, raw: Path) -> set[str]:
    log = raw / name / "tag_pages.jsonl"
    seen = {r["url"]: r for r in read_jsonl(log)}
    pattern = re.compile(outlet["article_pattern"])
    articles: set[str] = set()
    for tag in outlet["tags"]:
        for page in range(1, int(config["max_pages_per_tag"]) + 1):
            url = outlet["tag_url"].format(base=outlet["base"], tag=tag, page=page)
            record = seen.get(url)
            if record is None:
                response = client.get(url)
                status = response.status_code if response is not None else 0
                links = []
                if status == 200:
                    parsed = ArticleParser()
                    parsed.feed(response.text)
                    links = sorted({urljoin(url, h).split("#")[0].split("?")[0].rstrip("/")
                                    for h in parsed.links})
                record = {"url": url, "status": status, "fetched_at_utc": now_utc(), "links": links}
                append_jsonl(log, record)
            if record["status"] != 200:
                break
            articles |= {link for link in record["links"]
                         if pattern.match(link) and "/tag/" not in link}
    return articles


def fetch_articles(client: Polite, name: str, urls: set[str], raw: Path) -> dict[str, Path]:
    index = raw / name / "articles.jsonl"
    have = {r["url"]: r for r in read_jsonl(index)}
    html_dir = raw / name / "html"
    html_dir.mkdir(parents=True, exist_ok=True)
    for url in sorted(urls - set(have)):
        response = client.get(url)
        status = response.status_code if response is not None else 0
        key = hashlib.sha1(url.encode()).hexdigest()[:16]
        if status == 200:
            path = html_dir / f"{key}.html.gz"
            if not path.exists():
                path.write_bytes(gzip.compress(response.content))
        record = {"url": url, "status": status, "key": key, "fetched_at_utc": now_utc()}
        append_jsonl(index, record)
        have[url] = record
    return {u: html_dir / f"{r['key']}.html.gz" for u, r in have.items() if r["status"] == 200}


def image_ok(src: str, outlet: dict, config: dict) -> bool:
    low = src.lower()
    if not any(host in low for host in outlet["image_hosts"]):
        return False
    if not re.search(r"\.(jpe?g|png|webp)(\?|$)", low):
        return False
    # Match furniture words against the FILE NAME only: "ads" is inside every
    # WordPress ".../uploads/..." path, which once rejected every Onlinekhabar photo.
    name = Path(urlparse(low).path).name
    return not any(s in name for s in config.get("skip_image_substrings") or [])


def download(client: Polite, url: str, folder: Path, photo_id: str) -> tuple[str, str]:
    suffix = Path(urlparse(url).path).suffix.lower() or ".jpg"
    path = folder / f"{photo_id}{suffix}"
    if path.exists():
        return path.as_posix(), hashlib.sha256(path.read_bytes()).hexdigest()
    response = client.get(url)
    if response is None or response.status_code != 200 or not response.content:
        return "", ""
    folder.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:  # data/raw is append-only
        f.write(response.content)
    return path.as_posix(), hashlib.sha256(response.content).hexdigest()


# --- hand-supplied leads ------------------------------------------------------------


def site_of(host: str) -> str:
    """The registrable part of a host: npcdn.ratopati.com -> ratopati.com."""
    parts = host.lower().split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else host.lower()


_IMG_URL = re.compile(r'(https?://[^"\'\s<>()]+?\.(?:jpe?g|png|webp))(?=[?"\'\s<>)])', re.I)
_CONTENT_PATH = re.compile(r"/(?:uploads?|media|content|cover|news|wp-content)/", re.I)


def lead_images(html_text: str, page_url: str, config: dict) -> list[str]:
    """Gallery images of one photo story, in page order.

    Kept: same site as the page (CDN subdomains count), a content-looking path, not page
    furniture by file name, and appearing before the first related-stories marker.
    """
    cut = len(html_text)
    for marker in config.get("lead_cut_markers") or []:
        position = html_text.find(marker)
        if 0 < position < cut:
            cut = position
    site = site_of(urlparse(page_url).netloc)
    found: list[str] = []
    for match in _IMG_URL.finditer(html_text[:cut]):
        src = match.group(1)
        parsed = urlparse(src)
        name = Path(parsed.path).name.lower()
        if site_of(parsed.netloc) != site or not _CONTENT_PATH.search(parsed.path):
            continue
        if any(s in name for s in config.get("skip_image_substrings") or []):
            continue
        if src not in found:
            found.append(src)
    return found[: int(config.get("lead_max_images", 40))]


_WHATSAPP = re.compile(r"WhatsApp\s*Image\s*(20\d{2})[-_]?(\d{2})[-_]?(\d{2})\s*at\s*"
                       r"(\d{1,2})[._]?(\d{2})[._]?(\d{2})\s*(AM|PM)?", re.I)


def filename_time(image_url: str) -> datetime | None:
    """A capture time some outlets leave in the file name, e.g.
    WhatsAppImage20261209at45300PM -> 2026-12-09 16:53:00 (Nepal local, naive).

    Weak evidence - it is when the photo was saved in WhatsApp - but it is a time, which
    no article date is.
    """
    m = _WHATSAPP.search(Path(urlparse(image_url).path).name)
    if not m:
        return None
    year, month, day, hour, minute, second = (int(g) for g in m.groups()[:6])
    if m.group(7):
        hour = hour % 12 + (12 if m.group(7).upper() == "PM" else 0)
    try:
        return datetime(year, month, day, hour, minute, second)
    except ValueError:
        return None


_DATE_TAKEN = re.compile(r"Date taken\s+(\d{1,2}\s+[A-Z][a-z]+\s+20\d{2})")


def agency_metadata(html_text: str) -> dict[str, str]:
    """Date taken, caption and preview URL from an agency photo/gallery page (metadata only)."""
    text = " ".join(unescape(re.sub(r"<[^>]+>", " ", re.sub(r"<script.*?</script>|<style.*?</style>",
                                                              " ", html_text, flags=re.S))).split())
    taken = _DATE_TAKEN.search(text)
    meta = ArticleParser()
    meta.feed(html_text)
    return {"date_taken": taken.group(1) if taken else "",
            "caption": unescape(meta.meta.get("og:description", "")).strip(),
            "title": unescape(meta.meta.get("og:title", "") or meta.title).strip(),
            "image": meta.meta.get("og:image", "")}


def download_checked(client: Polite, url: str, folder: Path, photo_id: str, min_edge: int
                     ) -> tuple[str, str, str]:
    """Download one image unless it is smaller than `min_edge` px. Returns (file, sha, why not)."""
    suffix = Path(urlparse(url).path).suffix.lower() or ".jpg"
    path = folder / f"{photo_id}{suffix}"
    if path.exists():
        return path.as_posix(), hashlib.sha256(path.read_bytes()).hexdigest(), ""
    response = client.get(url)
    if response is None or response.status_code != 200 or not response.content:
        return "", "", "download failed"
    try:
        from PIL import Image
        import io
        with Image.open(io.BytesIO(response.content)) as im:
            if max(im.size) < min_edge:
                return "", "", f"too small ({im.size[0]}x{im.size[1]})"
    except Exception:
        return "", "", "not a readable image"
    folder.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:  # data/raw is append-only
        f.write(response.content)
    return path.as_posix(), hashlib.sha256(response.content).hexdigest(), ""


def lead_publication_date(lead: dict, url: str, meta_published: str) -> tuple[date | None, str, str]:
    """(date, local stamp, where it came from) for a lead, most trustworthy first.

    The date the user's lead list states beats the URL's /YYYY/MM/DD/, which beats page
    metadata: the Kathmandu Post's metadata says 2015-02-05 on every visual story, a
    placeholder, while its URLs carry the real date.
    """
    if lead.get("published"):
        return date.fromisoformat(str(lead["published"])), str(lead["published"]), "lead_list"
    found = re.search(r"/(20\d{2})/(\d{2})/(\d{2})/", url)
    if found:
        day = date(int(found.group(1)), int(found.group(2)), int(found.group(3)))
        return day, day.isoformat(), "url"
    day, stamp = article_date(meta_published)
    return day, stamp, "page_metadata" if day else ""


def process_leads(client: Polite, config: dict, raw: Path, images_dir: Path, daily: dict,
                  doenv: dict, lowcost: dict, no_images: bool, funnel: collections.Counter,
                  seen_images: set[str] | None = None) -> list[dict[str, str]]:
    seen_images = seen_images if seen_images is not None else set()
    leads = config.get("leads") or []
    if not leads:
        return []
    pages = fetch_articles(client, "leads", {lead["url"] for lead in leads}, raw)
    metadata_only = set(config.get("metadata_only_domains") or [])
    min_edge = int(config.get("lead_min_edge_px", 500))
    rows: list[dict[str, str]] = []
    for lead in leads:
        url = lead["url"]
        path = pages.get(url)
        if path is None:
            funnel["leads: page not fetched"] += 1
            continue
        html_text = gzip.decompress(path.read_bytes()).decode("utf-8", "replace")
        site = site_of(urlparse(url).netloc)
        article = parse_article(html_text, url)
        published, published_local, date_source = lead_publication_date(lead, url, article["published"])
        base = {c: "" for c in TABLE_COLUMNS}
        base.update({"outlet": f"lead_{site.split('.')[0]}", "article_url": url,
                     "article_title": article["title"], "published_local": published_local,
                     "article_date": published.isoformat() if published else "",
                     "lead_publication": lead.get("publication", ""),
                     "lead_photographer": lead.get("photographer", ""),
                     "lead_note": "; ".join(x for x in (lead.get("note", ""),
                                                        f"publication date from {date_source}") if x),
                     "credit": lead.get("photographer", ""),
                     "aqi_quoted_in_article": aqi_quoted(article["text"]),
                     "file_photo": "false", "grade": "news"})

        if site in metadata_only:
            meta = agency_metadata(html_text)
            row = dict(base)
            taken = None
            if meta["date_taken"]:
                try:
                    taken = datetime.strptime(meta["date_taken"], "%d %B %Y").date()
                except ValueError:
                    taken = None
            row.update({"photo_id": f"news_lead_{hashlib.sha1(url.encode()).hexdigest()[:12]}",
                        "image_url": meta["image"], "caption": meta["caption"][:500],
                        "article_title": meta["title"] or row["article_title"],
                        "stated_capture": meta["date_taken"],
                        "date_basis": "stated_capture" if taken else "publication",
                        "licence": "rights-managed agency image: METADATA ONLY, not downloaded (D70)"})
            fill_context(row, taken or published, daily, doenv, lowcost)
            rows.append(row)
            funnel["leads: agency pages, metadata only"] += 1
            continue

        images = lead_images(html_text, url, config)
        funnel["leads: story pages"] += 1
        for src in images:
            if src in seen_images:
                funnel["leads: duplicate image, kept once"] += 1
                continue
            seen_images.add(src)
            row = dict(base)
            stamp = filename_time(src)
            day_date = stamp.date() if stamp else published
            row.update({"photo_id": f"news_lead_{hashlib.sha1(src.encode()).hexdigest()[:12]}",
                        "image_url": src,
                        "stated_capture": stamp.strftime("%Y-%m-%d %H:%M") if stamp else "",
                        "date_basis": "filename_time" if stamp else "publication",
                        "licence": "all rights reserved (private research copy, D70)"})
            uploaded, precision = upload_date(src)
            row["image_upload_date"] = uploaded.isoformat() if uploaded else ""
            row["upload_precision"] = precision
            is_file, why = file_photo("", uploaded, precision, published, config)
            row["file_photo"], row["file_photo_reason"] = str(is_file).lower(), why
            fill_context(row, day_date, daily, doenv, lowcost)
            if not no_images:
                row["file"], row["sha256"], skipped = download_checked(
                    client, src, images_dir / row["outlet"], row["photo_id"], min_edge)
                if skipped:
                    funnel[f"leads: image skipped, {skipped.split(' (')[0]}"] += 1
                    continue
                append_jsonl(images_dir / "ATTRIBUTION.jsonl", {
                    "photo_id": row["photo_id"], "file": row["file"], "article_url": url,
                    "image_url": src, "credit": row["credit"], "publication": row["lead_publication"],
                    "licence": row["licence"], "sha256": row["sha256"], "downloaded_at_utc": now_utc(),
                })
            rows.append(row)
            funnel["leads: images kept"] += 1
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/collect_news.yaml")
    parser.add_argument("--no-images", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    raw, images_dir = Path(config["output"]["raw_dir"]), Path(config["output"]["images_dir"])
    client = Polite(config)
    daily = load_daily_official([str(s) for s in config["label_stations"]])
    doenv = load_doenv_valley_max(config.get("doenv_valley_stations") or [])
    lowcost = load_daily_lowcost_valley(config.get("valley_bbox") or [85.20, 27.60, 85.45, 27.80])

    rows: list[dict[str, str]] = []
    funnel: collections.Counter = collections.Counter()
    seen_images: set[str] = set()
    for name, outlet in config["outlets"].items():
        urls = crawl_tags(client, name, outlet, config, raw)
        pages = fetch_articles(client, name, urls, raw)
        print(f"{name}: {len(urls)} article links, {len(pages)} fetched")
        funnel[f"{name}: articles"] += len(pages)
        for url, path in sorted(pages.items()):
            article = parse_article(gzip.decompress(path.read_bytes()).decode("utf-8", "replace"), url)
            if not relevant(article, config["relevance"]):
                funnel[f"{name}: not about valley air"] += 1
                continue
            funnel[f"{name}: relevant articles"] += 1
            published, published_local = article_date(article["published"])
            quoted = aqi_quoted(article["text"])
            kept = 0
            for img in article["images"]:
                src = img["src"].split("?")[0]
                if src in seen_images or not image_ok(src, outlet, config):
                    continue
                seen_images.add(src)
                if kept >= int(config["max_images_per_article"]):
                    break
                kept += 1
                uploaded, precision = upload_date(src)
                is_file, why = file_photo(img["caption"], uploaded, precision, published, config)
                photo_id = f"news_{name}_{hashlib.sha1(src.encode()).hexdigest()[:12]}"
                row = {c: "" for c in TABLE_COLUMNS}
                row.update({
                    "photo_id": photo_id, "outlet": name, "article_url": url,
                    "article_title": article["title"], "published_local": published_local,
                    "article_date": published.isoformat() if published else "",
                    "image_url": src,
                    "image_upload_date": uploaded.isoformat() if uploaded else "",
                    "upload_precision": precision, "caption": img["caption"] or img["alt"],
                    "credit": credit_of(img["caption"], article["text"]),
                    "file_photo": str(is_file).lower(), "file_photo_reason": why,
                    "licence": "all rights reserved (private research copy, D70)",
                    "grade": "news",
                })
                row["aqi_quoted_in_article"] = quoted
                row["date_basis"] = "publication"
                fill_context(row, published, daily, doenv, lowcost)
                if uploaded and precision == "day" and uploaded.isoformat() in daily:
                    row["pm25_upload_day"] = f"{daily[uploaded.isoformat()]['mean']:.1f}"
                if not args.no_images:
                    row["file"], row["sha256"] = download(client, src, images_dir / name, photo_id)
                    if row["file"]:
                        append_jsonl(images_dir / "ATTRIBUTION.jsonl", {
                            "photo_id": photo_id, "file": row["file"], "article_url": url,
                            "image_url": src, "credit": row["credit"], "caption": row["caption"],
                            "licence": row["licence"], "sha256": row["sha256"],
                            "downloaded_at_utc": now_utc(),
                        })
                rows.append(row)

    rows += process_leads(client, config, raw, images_dir, daily, doenv, lowcost, args.no_images, funnel,
                          seen_images)

    table = Path(config["output"]["table"])
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TABLE_COLUMNS)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["article_date"], reverse=True))

    report = write_report(rows, funnel)
    Path(config["output"]["report"]).write_text(report, encoding="utf-8")
    print(report)
    return 0


def write_report(rows: list[dict[str, str]], funnel: collections.Counter) -> str:
    fresh = [r for r in rows if r["file_photo"] == "false"]
    with_pm = [r for r in fresh if r["pm25_article_day"]]
    high = [r for r in with_pm if float(r["pm25_article_day"]) >= 100]
    lines = ["News photos of air pollution - collection report (grade: news; NEVER trained on)",
             f"generated {datetime.now():%Y-%m-%d %H:%M} by src.ingest.fetch_news", ""]
    lines += [f"  {k:<40} {v:>5}" for k, v in funnel.items()]
    lines += ["", f"  images collected                         {len(rows):>5}",
              f"  downloaded                               {sum(1 for r in rows if r['file']):>5}",
              f"  flagged as file photos                   {len(rows) - len(fresh):>5}",
              f"  not flagged (date still unproven)        {len(fresh):>5}",
              f"    with an official day mean for the article date  {len(with_pm):>4}",
              f"    article day >= 100 ug/m3                        {len(high):>4}",
              "", "  Not flagged does NOT mean taken that day: most outlets give no upload date",
              "  finer than a month, and none give a capture time. Day labels here are context,",
              "  not ground truth."]
    reasons = collections.Counter(r["file_photo_reason"].split(" ")[0] for r in rows if r["file_photo"] == "true")
    if reasons:
        lines += ["", "  file-photo evidence: " + ", ".join(f"{k} {v}" for k, v in reasons.items())]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
