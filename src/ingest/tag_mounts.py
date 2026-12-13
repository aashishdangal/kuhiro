"""Mount tagging page: tag each Mapillary sequence once, by eye (plan 7.3).

    python -m src.ingest.tag_mounts            # then open http://127.0.0.1:8767

Shows up to three downloaded frames (start, middle, end) of each sequence that has images
on disk, and records, per sequence:
  mount              windscreen | outside (roof/helmet) | handheld | unknown
  glass_condition    clean | dirty | glare_heavy        (windscreen only)
  dashboard_visible  yes | no                           (windscreen only; else no)

Keys: 1-4 mount, then for windscreen 1-3 glass and y/n dashboard. Backspace undoes the
current step, arrows move between sequences.

Saved to data/sequence_tags.csv, **appended**, never rewritten: the newest row for a sequence
wins, so a correction is just tagging it again. The page reloads its list on refresh, so
sequences appear as the downloader fetches them (highest PM2.5 first).
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import pandas as pd

CANDIDATES = Path("data/processed/coverage_candidates.csv")
IMAGES_DIR = Path("data/raw/photos/mapillary")
TAGS_PATH = Path("data/sequence_tags.csv")
TAG_COLUMNS = ["sequence", "mount", "glass_condition", "dashboard_visible", "tagged_at_utc"]
MOUNTS = {"windscreen", "outside", "handheld", "unknown"}
GLASS = {"clean", "dirty", "glare_heavy"}


def validate(mount: str, glass: str, dashboard: str) -> tuple[str, str, str]:
    """Normalise one tag; raise ValueError on an impossible combination."""
    if mount not in MOUNTS:
        raise ValueError(f"mount must be one of {sorted(MOUNTS)}")
    if mount == "windscreen":
        if glass not in GLASS:
            raise ValueError(f"windscreen needs glass_condition in {sorted(GLASS)}")
        if dashboard not in {"yes", "no"}:
            raise ValueError("windscreen needs dashboard_visible yes/no")
        return mount, glass, dashboard
    return mount, "", "no"


def load_tags(path: Path = TAGS_PATH) -> dict[str, dict[str, str]]:
    """{sequence: newest tag row}."""
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {row["sequence"]: row for row in csv.DictReader(f)}


def record(sequence: str, mount: str, glass: str, dashboard: str,
           path: Path = TAGS_PATH) -> dict[str, str]:
    mount, glass, dashboard = validate(mount, glass, dashboard)
    row = {"sequence": sequence, "mount": mount, "glass_condition": glass,
           "dashboard_visible": dashboard,
           "tagged_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TAG_COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow(row)
    return row


def load_sequences(candidates: pd.DataFrame, images_dir: Path = IMAGES_DIR) -> list[dict]:
    """Sequences with at least one frame on disk, highest PM2.5 first."""
    items = []
    for sequence, group in candidates.groupby("sequence"):
        group = group.sort_values("captured_at_utc")
        on_disk = [r for r in group.itertuples(index=False)
                   if (images_dir / sequence / f"{r.image_id}.jpg").exists()]
        if not on_disk:
            continue
        picks = [on_disk[0], on_disk[len(on_disk) // 2], on_disk[-1]]
        frames = list(dict.fromkeys(r.image_id for r in picks))
        pm = pd.to_numeric(group.pm25, errors="coerce")
        items.append({
            "sequence": sequence, "frames": frames, "n_frames": len(group),
            "first_local": str(group.local_date.iloc[0]), "city": str(group.city.iloc[0]),
            "pm_max": None if pm.isna().all() else round(float(pm.max()), 1)})
    items.sort(key=lambda it: (it["pm_max"] is None, -(it["pm_max"] or 0), it["sequence"]))
    return items


def contact_sheets(candidates: pd.DataFrame, out_dir: Path, per_sheet: int = 9,
                   images_dir: Path = IMAGES_DIR, tile: int = 512) -> dict[int, int]:
    """Grid images of each untagged sequence's middle frame, numbered; {item no: sheet no}.

    Written to a scratch folder, never under data/: they are a viewing aid, not data.
    """
    from PIL import Image, ImageDraw
    tagged = load_tags()
    items = [it for it in load_sequences(candidates, images_dir) if it["sequence"] not in tagged]
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = 3
    index: dict[int, int] = {}
    lines = []
    for sheet_no, start in enumerate(range(0, len(items), per_sheet)):
        chunk = items[start:start + per_sheet]
        rows = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * tile, rows * tile * 3 // 4), "black")
        for k, it in enumerate(chunk):
            frame = it["frames"][len(it["frames"]) // 2]
            with Image.open(images_dir / it["sequence"] / f"{frame}.jpg") as im:
                im = im.convert("RGB")
                im.thumbnail((tile, tile * 3 // 4))
                x, y = (k % cols) * tile, (k // cols) * tile * 3 // 4
                sheet.paste(im, (x, y))
            draw = ImageDraw.Draw(sheet)
            draw.rectangle([x, y, x + 46, y + 26], fill="yellow")
            draw.text((x + 6, y + 6), str(start + k), fill="black")
            index[start + k] = sheet_no
            lines.append(f"{start + k},{sheet_no},{it['sequence']}")
        sheet.save(out_dir / f"sheet_{sheet_no:03d}.jpg", quality=85)
    (out_dir / "index.csv").write_text("item,sheet,sequence\n" + "\n".join(lines) + "\n", encoding="utf-8")
    return index


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Mount tagging</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;background:#111;color:#eee}
header{padding:10px 16px;background:#222;display:flex;gap:24px;align-items:center;flex-wrap:wrap}
#frames{display:flex;gap:6px;padding:8px;justify-content:center}
#frames img{max-width:33vw;max-height:62vh;object-fit:contain;background:#000}
#prompt{font-size:20px;padding:8px 16px;text-align:center}
.keys{display:flex;gap:10px;justify-content:center;flex-wrap:wrap;padding:6px}
.keys span{background:#333;padding:6px 10px;border-radius:6px}
.done{color:#7c7}
</style></head><body>
<header><b id="pos"></b><span id="meta"></span><span id="tag"></span><span id="count"></span></header>
<div id="frames"></div><div id="prompt"></div><div class="keys" id="keys"></div>
<script>
let items=[], tags={}, i=0, step=0, draft={};
const STEPS=[
 {q:"Mount?", keys:{"1":"windscreen","2":"outside","3":"handheld","4":"unknown"}, f:"mount"},
 {q:"Glass condition?", keys:{"1":"clean","2":"dirty","3":"glare_heavy"}, f:"glass"},
 {q:"Dashboard visible?", keys:{"y":"yes","n":"no"}, f:"dashboard"}];
async function load(){const s=await (await fetch("/api/state")).json(); items=s.items; tags=s.tags;
 i=items.findIndex(it=>!tags[it.sequence]); if(i<0)i=0; show();}
function show(){ if(!items.length){document.getElementById("prompt").textContent="No sequences on disk yet - refresh later.";return;}
 const it=items[i], t=tags[it.sequence]; step=0; draft={};
 document.getElementById("pos").textContent=`${i+1} / ${items.length}`;
 document.getElementById("meta").textContent=`${it.sequence} | ${it.city} | ${it.first_local} | ${it.n_frames} frames | max PM2.5 ${it.pm_max ?? "?"}`;
 document.getElementById("tag").innerHTML=t?`<span class="done">tagged: ${t.mount}${t.glass_condition?" / "+t.glass_condition:""}${t.mount=="windscreen"?" / dash "+t.dashboard_visible:""}</span>`:"untagged";
 document.getElementById("count").textContent=`${Object.keys(tags).length} tagged`;
 document.getElementById("frames").innerHTML=it.frames.map(f=>`<img src="/img/${encodeURIComponent(it.sequence)}/${f}">`).join("");
 prompt();}
function prompt(){const s=STEPS[step]; document.getElementById("prompt").textContent=s.q;
 document.getElementById("keys").innerHTML=Object.entries(s.keys).map(([k,v])=>`<span><b>${k}</b> ${v}</span>`).join("")+"<span><b>⌫</b> back</span><span><b>← →</b> move</span>";}
async function save(){const it=items[i]; const r=await fetch("/api/tag",{method:"POST",
 body:JSON.stringify({sequence:it.sequence,mount:draft.mount,glass:draft.glass||"",dashboard:draft.dashboard||""})});
 if(!r.ok){alert(await r.text());return;} tags[it.sequence]=await r.json();
 const next=items.findIndex((x,j)=>j>i&&!tags[x.sequence]); i=next<0?Math.min(i+1,items.length-1):next; show();}
document.addEventListener("keydown",e=>{
 if(e.key=="ArrowRight"){i=Math.min(i+1,items.length-1);show();return;}
 if(e.key=="ArrowLeft"){i=Math.max(i-1,0);show();return;}
 if(e.key=="Backspace"){step=Math.max(step-1,0);prompt();return;}
 const s=STEPS[step], v=s.keys[e.key.toLowerCase()]; if(!v)return;
 draft[s.f]=v;
 if(step==0&&v!="windscreen"){save();return;}
 if(step==2){save();return;} step++; prompt();});
load();
</script></body></html>"""


def make_handler(candidates: pd.DataFrame, images_dir: Path, tags_path: Path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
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
                body = {"items": load_sequences(candidates, images_dir), "tags": load_tags(tags_path)}
                self._send(200, json.dumps(body).encode("utf-8"), "application/json")
            elif self.path.startswith("/img/"):
                parts = unquote(self.path[5:]).split("/")
                ok = len(parts) == 2 and all(p and p not in {".", ".."} and "\\" not in p for p in parts)
                path = images_dir / parts[0] / f"{parts[1]}.jpg" if ok else None
                if path is None or not path.is_file():
                    self._send(404, b"not found", "text/plain")
                    return
                self._send(200, path.read_bytes(), "image/jpeg")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            if self.path != "/api/tag":
                self._send(404, b"not found", "text/plain")
                return
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if payload.get("sequence") not in set(candidates.sequence):
                self._send(400, b"unknown sequence", "text/plain")
                return
            try:
                row = record(payload["sequence"], str(payload.get("mount", "")),
                             str(payload.get("glass", "")), str(payload.get("dashboard", "")), tags_path)
            except ValueError as error:
                self._send(400, str(error).encode(), "text/plain")
                return
            self._send(200, json.dumps(row).encode("utf-8"), "application/json")

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--sheets", type=Path, metavar="DIR",
                        help="write contact sheets of untagged sequences to DIR and exit")
    args = parser.parse_args()
    candidates = pd.read_csv(CANDIDATES, dtype=str)
    if args.sheets:
        index = contact_sheets(candidates, args.sheets)
        print(f"{len(index)} sequences on {len(set(index.values()))} sheets in {args.sheets}")
        return 0
    on_disk = len(load_sequences(candidates))
    print(f"{on_disk} sequences with frames on disk, {len(load_tags())} tagged. "
          f"Open http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(candidates, IMAGES_DIR, TAGS_PATH)).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
