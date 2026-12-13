"""Review photos by eye in a local browser page, one key per decision.

Serves a page on http://127.0.0.1:8765 (this machine only - the photos are never uploaded
anywhere) that shows one photo at a time, highest PM2.5 first, and records a decision per
key press. Decisions are APPENDED to data/web_photo_review.csv as they are made, so closing
the browser loses nothing, and the newest decision for a photo wins. Restarting resumes at
the first photo with no decision.

Why a human pass: a Commons photo near a station is often a temple interior, a statue or a
portrait - no sky, no distance, nothing that carries haze. Fed to a model with the day's
PM2.5 attached, such a photo is pure noise, and it is noise that correlates with whoever
photographed temples on bad days. Nothing in the metadata separates them; eyes do.

Keys
  1  keep - skyline     distant view: hills, horizon, city across the valley (> 1 km)
  2  keep - street      outdoor with sky or a real depth of view (~100 m to 1 km)
  3  drop - indoor
  4  drop - close-up    statue, object, wall, portrait: no distance to see haze through
  5  drop - edited      heavy filter / HDR / collage / screenshot / text overlay
  6  drop - dark        night, deep shade, or unusable exposure
  7  drop - other       (anything else: give the reason in a note if it matters)
  p  toggle "identifiable people" - kept for training, but NEVER for a figure (CLAUDE.md)
  left / right  move without deciding;  n  next undecided

Usage:
    python -m src.ingest.review_photos            # then open http://127.0.0.1:8765
    python -m src.ingest.review_photos --include-unverified
"""

from __future__ import annotations

import argparse
import csv
import json
import mimetypes
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import yaml

REVIEW_PATH = Path("data/web_photo_review.csv")
#: News photos (D70) are reviewed into their own file: they are never trained on, and a
#: decision about one must never be read as a decision about a Commons photo.
NEWS_REVIEW_PATH = Path("data/news_photo_review.csv")
NEWS_TABLE = Path("data/processed/news_photos.csv")
REVIEW_COLUMNS = ["photo_id", "decision", "view_type", "reason", "people", "reviewed_at_utc"]

#: key -> (decision, view_type, reason)
KEYS: dict[str, tuple[str, str, str]] = {
    "1": ("keep", "skyline", ""),
    "2": ("keep", "street", ""),
    "3": ("drop", "unknown", "indoor"),
    "4": ("drop", "unknown", "close_up"),
    "5": ("drop", "unknown", "edited"),
    "6": ("drop", "unknown", "dark"),
    "7": ("drop", "unknown", "other"),
}


def load_items(table: Path, images_dir: Path) -> list[dict[str, str]]:
    """Photos that were downloaded, in table order (highest PM2.5 first)."""
    files = {p.stem: p for p in images_dir.glob("*") if p.suffix.lower() != ".jsonl"}
    items = []
    with table.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            path = files.get(row["photo_id"])
            if path is None:
                continue
            items.append({
                "photo_id": row["photo_id"], "file": str(path),
                "pm25": row["pm25_ugm3"], "tier": row["label_quality"],
                "taken_local": row["taken_local"], "title": row["title"],
                "page_url": row["page_url"], "group": row["label_group"],
                "camera": f"{row['camera_make']} {row['camera_model']}".strip(),
            })
    return items


def news_pm_note(row: dict[str, str]) -> str:
    """One line putting every day-level number on the AQI scale, so a story quoting
    "AQI 300" can be compared like with like. None of these is the photo's own moment."""
    parts = []
    if row.get("aqi_article_day"):
        parts.append(f"day mean AQI {row['aqi_article_day']} ({float(row['pm25_article_day']):.0f} µg/m³)")
    if row.get("aqi_peak_hour"):
        parts.append(f"worst hour AQI {row['aqi_peak_hour']}")
    if row.get("aqi_doenv_valley_max"):
        parts.append(f"worst DoENV station AQI {row['aqi_doenv_valley_max']} ({row['doenv_valley_max_station']})")
    if row.get("aqi_lowcost_median"):
        parts.append(f"low-cost median AQI {row['aqi_lowcost_median']} "
                     f"({row['n_lowcost_stations']} stations, {row['lowcost_source']}; reads high)")
    if row.get("stated_capture"):
        parts.append(f"source says taken {row['stated_capture']}")
    if row.get("aqi_quoted_in_article"):
        parts.append(f"article says AQI {row['aqi_quoted_in_article'].replace(';', ' / ')}")
    return " · ".join(parts) or "no station data for the article date"


def load_news_items(table: Path = NEWS_TABLE) -> list[dict[str, str]]:
    """Downloaded news photos, highest article-day PM2.5 first, unknown PM last."""
    items = []
    with table.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row["file"] or not Path(row["file"]).exists():
                continue
            flag = "FILE PHOTO" if row["file_photo"] == "true" else "date unproven"
            items.append({
                "photo_id": row["photo_id"], "file": row["file"],
                "pm25": row["pm25_article_day"] or "nan", "tier": "news",
                "pm_note": news_pm_note(row),
                "taken_local": f"article {row['article_date']}", "title": row["article_title"],
                "page_url": row["article_url"], "group": row["article_url"],
                "camera": f"{row['outlet']} | {flag} | {row['caption'][:90]}".strip(" |"),
            })
    items.sort(key=lambda it: -(float(it["pm25"]) if it["pm25"] != "nan" else -1))
    return items


def load_decisions(path: Path = REVIEW_PATH) -> dict[str, dict[str, str]]:
    """{photo_id: newest decision}. The file is a log; later lines win."""
    decisions: dict[str, dict[str, str]] = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                decisions[row["photo_id"]] = row
    return decisions


def record(photo_id: str, key: str, people: bool, path: Path = REVIEW_PATH) -> dict[str, str]:
    """Append one decision. Never rewrites earlier lines."""
    if key not in KEYS:
        raise ValueError(f"unknown key {key!r}")
    decision, view_type, reason = KEYS[key]
    row = {"photo_id": photo_id, "decision": decision, "view_type": view_type,
           "reason": reason, "people": str(bool(people)).lower(),
           "reviewed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REVIEW_COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow(row)
    return row


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Photo review</title>
<style>
:root{color-scheme:dark}*{box-sizing:border-box}
body{margin:0;background:#0d1117;color:#e6edf3;font:14px/1.5 system-ui,sans-serif;
 display:grid;grid-template-rows:auto 1fr auto;height:100vh}
header,footer{padding:.6rem 1rem;background:#161b22;border-bottom:1px solid #272e38;
 display:flex;gap:1.2rem;align-items:center;flex-wrap:wrap}
footer{border-top:1px solid #272e38;border-bottom:0;font-size:.85rem;color:#9aa7b4}
main{display:flex;align-items:center;justify-content:center;min-height:0;padding:.5rem}
img{max-width:100%;max-height:100%;object-fit:contain}
.pm{font-weight:700;font-size:1.1rem}.hi{color:#f0795a}.dec{padding:.15rem .5rem;border-radius:6px}
.keep{background:#1f4d2e}.drop{background:#5c2a22}.none{background:#30363d}
.people{background:#7a5a1f;padding:.15rem .5rem;border-radius:6px}
kbd{background:#30363d;border-radius:4px;padding:0 .35rem;font-family:ui-monospace,monospace}
a{color:#79c0ff}.bar{flex:1;height:6px;background:#30363d;border-radius:3px;min-width:120px}
.bar>div{height:100%;background:#5fcf80;border-radius:3px}
</style></head><body>
<header><span class="pm" id="pm"></span><span id="meta"></span>
<span id="dec" class="dec none">undecided</span><span id="ppl"></span>
<div class="bar"><div id="prog"></div></div><span id="count"></span></header>
<main><img id="img" alt="photo under review"></main>
<footer><span><kbd>1</kbd> skyline <kbd>2</kbd> street (keep)</span>
<span><kbd>3</kbd> indoor <kbd>4</kbd> close-up <kbd>5</kbd> edited <kbd>6</kbd> dark <kbd>7</kbd> other (drop)</span>
<span><kbd>p</kbd> people</span><span><kbd>&larr;</kbd><kbd>&rarr;</kbd> move <kbd>n</kbd> next undecided</span>
<a id="link" target="_blank" rel="noopener">Commons page</a></footer>
<script>
let items=[],dec={},i=0,people=false;
const $=id=>document.getElementById(id);
async function load(){const r=await fetch('/api/state');const s=await r.json();
 items=s.items;dec=s.decisions;i=firstOpen(0);show();}
function firstOpen(from){for(let k=from;k<items.length;k++)if(!dec[items[k].photo_id])return k;
 return Math.min(from,items.length-1);}
function show(){if(!items.length){$('meta').textContent='nothing to review';return;}
 const it=items[i],d=dec[it.photo_id];people=d?d.people==='true':false;
 $('img').src='/img/'+encodeURIComponent(it.photo_id);
 const pm=parseFloat(it.pm25);$('pm').textContent=it.pm_note||(isNaN(pm)?'no station data':pm.toFixed(0)+' \\u00b5g/m\\u00b3');
 $('pm').className='pm'+(pm>=100?' hi':'');
 $('meta').textContent=`${it.taken_local} \\u00b7 tier ${it.tier} \\u00b7 ${it.camera} \\u00b7 ${it.title.replace('File:','')}`;
 $('dec').textContent=d?(d.decision+(d.reason?': '+d.reason:': '+d.view_type)):'undecided';
 $('dec').className='dec '+(d?d.decision:'none');
 $('ppl').innerHTML=people?'<span class="people">people</span>':'';
 $('link').href=it.page_url;const n=Object.keys(dec).filter(k=>items.some(x=>x.photo_id===k)).length;
 $('count').textContent=`${i+1} / ${items.length} \\u00b7 decided ${n}`;
 $('prog').style.width=(100*n/items.length)+'%';}
async function decide(key){const it=items[i];
 const r=await fetch('/api/tag',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({photo_id:it.photo_id,key:key,people:people})});
 if(!r.ok){alert('save failed');return;}dec[it.photo_id]=await r.json();
 i=Math.min(i+1,items.length-1);show();}
document.addEventListener('keydown',e=>{if(e.ctrlKey||e.metaKey||e.altKey)return;
 if('1234567'.includes(e.key))decide(e.key);
 else if(e.key==='p'){people=!people;$('ppl').innerHTML=people?'<span class="people">people</span>':'';}
 else if(e.key==='ArrowRight'){i=Math.min(i+1,items.length-1);show();}
 else if(e.key==='ArrowLeft'){i=Math.max(i-1,0);show();}
 else if(e.key==='n'){i=firstOpen(i+1);show();}});
load();
</script></body></html>"""


def make_handler(items: list[dict[str, str]], review_path: Path = REVIEW_PATH):
    by_id = {it["photo_id"]: it for it in items}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:  # keep the terminal quiet
            pass

        def _send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/":
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path == "/api/state":
                body = json.dumps({"items": items, "decisions": load_decisions(review_path)})
                self._send(200, body.encode("utf-8"), "application/json")
            elif self.path.startswith("/img/"):
                item = by_id.get(unquote(self.path[5:]))
                if item is None:
                    self._send(404, b"not found", "text/plain")
                    return
                path = Path(item["file"])
                kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
                self._send(200, path.read_bytes(), kind)
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            if self.path != "/api/tag":
                self._send(404, b"not found", "text/plain")
                return
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if payload.get("photo_id") not in by_id:
                self._send(400, b"unknown photo", "text/plain")
                return
            try:
                row = record(payload["photo_id"], str(payload["key"]), bool(payload.get("people")),
                             review_path)
            except ValueError as error:
                self._send(400, str(error).encode(), "text/plain")
                return
            self._send(200, json.dumps(row).encode("utf-8"), "application/json")

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/collect_web_winter.yaml")
    parser.add_argument("--include-unverified", action="store_true")
    parser.add_argument("--news", action="store_true",
                        help="review the news photos (D70) into data/news_photo_review.csv")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.news:
        items, review_path = load_news_items(), NEWS_REVIEW_PATH
    else:
        out = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))["output"]
        table = Path(out["unverified_csv"] if args.include_unverified else out["labels_csv"])
        images = Path(out["unverified_images_dir"] if args.include_unverified else out["images_dir"])
        items, review_path = load_items(table, images), REVIEW_PATH
    decided = sum(1 for it in items if it["photo_id"] in load_decisions(review_path))
    print(f"{len(items)} photos, {decided} already decided. Decisions -> {review_path}")
    print(f"Open http://127.0.0.1:{args.port}   (Ctrl+C to stop; nothing is lost)")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(items, review_path))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
