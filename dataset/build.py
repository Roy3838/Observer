"""Cuts the crops, writes the review sheets and the coverage report (and later the parquet).

    python3 build.py                  every UI with samples
    python3 build.py ansys_mechanical

Reads out/samples/<ui>.jsonl (from lib/label.ts) and the sweep's screenshots in out/raw/.
Writes:
    out/frames/<ui>/<n>.png      the crops, as the decision model gets them (PNG, like Observer's
                                 crops; 30% went through a JPEG round-trip first, like desktop frames);
                                 a pair row's two crops are <n>.png and <n>b.png
    out/frames/<ui>.jsonl        every sample, with its `frames` paths ([now] or, for a pair row,
                                 [now, one loop before] = <image:1>, <image:2>) and a `dhash` per frame (a 256-bit difference
                                 hash, hex) so training can drop near-duplicates. Nothing is dropped
                                 here: on an agent's loop most frames look alike, and that's the real
                                 share of each state.
    out/review/<ui>.html         contact sheet: crops grouped by state, with every question and answer
    out/coverage.md              counts per UI × state and per question × answer
"""

import collections
import html
import io
import json
import random
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
FORCE = "--force" in sys.argv   # re-cut every UI, even the up-to-date ones
EXCLUDE = ROOT / "exclude.json"   # {"ui": [...], "states": ["ui/state"], "questions": ["ui/qid"]}
PER_STATE_IN_REVIEW = 48


def dhash(img: Image.Image) -> int:
    g = img.convert("L").resize((17, 16), Image.BILINEAR)
    px = list(g.getdata())
    bits = 0
    for y in range(16):
        for x in range(16):
            bits = (bits << 1) | (px[y * 17 + x] > px[y * 17 + x + 1])
    return bits


def answer_text(q: dict, a) -> str:
    if q["type"] == "score":
        return f"level {a}: {q['criteria'][a]}"
    return str(a)


def build_ui(ui: str, exclude: dict) -> dict:
    samples = [json.loads(l) for l in (OUT / "samples" / f"{ui}.jsonl").read_text().splitlines() if l.strip()]
    if ui in exclude.get("ui", []):
        return {}
    # Up to date: the frames were cut after the last label run and exclude.json change.
    built = OUT / "frames" / f"{ui}.jsonl"
    ex = EXCLUDE
    if not FORCE and built.exists() and built.stat().st_mtime > max(
            (OUT / "samples" / f"{ui}.jsonl").stat().st_mtime, ex.stat().st_mtime if ex.exists() else 0):
        kept = [json.loads(l) for l in built.read_text().splitlines() if l.strip()]
        print(f"  {ui}: up to date ({len(kept)} frames)")
        return {"kept": kept}
    bad_states = {s.split("/", 1)[1] for s in exclude.get("states", []) if s.startswith(ui + "/")}
    bad_q = {s.split("/", 1)[1] for s in exclude.get("questions", []) if s.startswith(ui + "/")}

    out_dir = OUT / "frames" / ui
    if out_dir.exists():
        for f in out_dir.iterdir():
            f.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    cache: dict = {}
    kept = []
    for n, s in enumerate(samples):
        if s["state"] in bad_states:
            continue
        s["qa"] = [qa for qa in s["qa"] if qa["qid"] not in bad_q]
        if not s["qa"]:
            continue
        d, c = s["dpr"], s["crop"]
        box = (round(c["x"] * d), round(c["y"] * d), round((c["x"] + c["w"]) * d), round((c["y"] + c["h"]) * d))
        s["frames"], s["dhash"] = [], []
        for j, image in enumerate(s["images"]):
            key = (image, s["jpeg"])
            if key not in cache:
                if len(cache) > 4:   # samples come grouped by screenshot; a pair row needs two
                    cache.pop(next(iter(cache)))
                img = Image.open(OUT / image).convert("RGB")
                if s["jpeg"]:
                    buf = io.BytesIO()
                    img.save(buf, "JPEG", quality=s["jpeg"])
                    img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
                cache[key] = img
            crop = cache[key].crop(box)
            name = f"{len(kept):06d}{'b' * j}.png"
            crop.save(out_dir / name, "PNG", optimize=False)
            s["frames"].append(f"frames/{ui}/{name}")
            s["dhash"].append(f"{dhash(crop):064x}")
        s["size"] = [crop.width, crop.height]
        kept.append(s)

    (OUT / "frames" / f"{ui}.jsonl").write_text("".join(json.dumps(s) + "\n" for s in kept))
    write_review(ui, kept)
    print(f"  {ui}: {len(samples)} samples → {len(kept)} frames")
    return {"kept": kept}


def write_review(ui: str, kept: list):
    by_state = collections.defaultdict(list)
    for s in kept:
        by_state[s["state"]].append(s)
    qcount = collections.defaultdict(collections.Counter)
    qtext = {}
    for s in kept:
        for qa in s["qa"]:
            qcount[qa["qid"]][json.dumps(qa["answer"])] += 1
            if qa["wording"] == 0:
                qtext[qa["qid"]] = qa["question"]["instructions"]

    rnd = random.Random(ui)
    parts = [f"""<!doctype html><meta charset="utf-8"><title>{ui} · review</title>
<style>
 body {{ font: 13px/1.4 -apple-system, system-ui, sans-serif; margin: 24px; color: #1d1d1f; background: #fafafa; }}
 h1 {{ font-size: 20px; }} h2 {{ font-size: 16px; margin-top: 32px; position: sticky; top: 0; background: #fafafa; padding: 6px 0; }}
 table {{ border-collapse: collapse; margin: 8px 0 16px; }} td, th {{ border: 1px solid #ddd; padding: 3px 8px; text-align: left; }}
 .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 14px; }}
 .card {{ background: #fff; border: 1px solid #e2e2e2; border-radius: 6px; padding: 8px; }}
 .card img {{ max-width: 100%; max-height: 260px; display: block; margin: 0 auto 6px; border: 1px solid #eee; }}
 .meta {{ color: #777; font-size: 11px; margin-bottom: 4px; word-break: break-all; }}
 .qa {{ margin: 2px 0; }} .a {{ font-weight: 600; }}
 .yes {{ color: #0a7d2c; }} .no {{ color: #b3261e; }}
</style>
<h1>{ui}: {len(kept)} frames</h1>
<table><tr><th>state</th><th>frames</th></tr>"""]
    for st, ss in sorted(by_state.items()):
        parts.append(f"<tr><td><a href='#{st}'>{st}</a></td><td>{len(ss)}</td></tr>")
    parts.append("</table><table><tr><th>question</th><th>answers</th></tr>")
    for qid, cnt in qcount.items():
        parts.append(f"<tr><td><b>{qid}</b> {html.escape(qtext.get(qid, ''))}</td><td>{html.escape(', '.join(f'{k}: {v}' for k, v in sorted(cnt.items())))}</td></tr>")
    parts.append("</table>")
    for st, ss in sorted(by_state.items()):
        pick = ss if len(ss) <= PER_STATE_IN_REVIEW else rnd.sample(ss, PER_STATE_IN_REVIEW)
        parts.append(f"<h2 id='{st}'>{st} <small>({len(ss)} frames, {len(pick)} shown)</small></h2><div class='grid'>")
        for s in pick:
            qas = "".join(
                f"<div class='qa'>{html.escape(qa['question']['instructions'])} → "
                f"<span class='a {html.escape(str(qa['answer']))}'>{html.escape(answer_text(qa['question'], qa['answer']))}</span></div>"
                for qa in s["qa"])
            imgs = "".join(f"<img loading='lazy' src='../{f}'>" for f in s["frames"])
            parts.append(f"<div class='card'>{imgs}"
                         f"<div class='meta'>{'pair (now, a loop before) · ' if len(s['frames']) > 1 else ''}{html.escape(s['id'])} · {s['band']} · {s['size'][0]}×{s['size'][1]}"
                         f"{' · jpeg ' + str(s['jpeg']) if s['jpeg'] else ''} · {html.escape(json.dumps(s['values']))}</div>{qas}</div>")
        parts.append("</div>")
    (OUT / "review").mkdir(exist_ok=True)
    (OUT / "review" / f"{ui}.html").write_text("".join(parts))


def coverage(results: dict):
    lines = ["# Coverage\n"]
    for ui, r in sorted(results.items()):
        if not r:
            continue
        kept = r["kept"]
        states = collections.Counter(s["state"] for s in kept)
        loop = [s for s in kept if s.get("sampling") == "loop"]
        after = sum(s.get("phase") == "end" for s in loop)
        lines.append(f"## {ui}: {len(kept)} frames ({len(loop)} on the loop, {len(kept) - len(loop)} boosted), "
                     f"{sum(len(s['qa']) for s in kept)} (frame, question) pairs; {after / max(1, len(loop)):.0%} of loop frames after the job ended\n")
        lines.append("| state | frames |\n|---|---|")
        lines += [f"| {k} | {v} |" for k, v in sorted(states.items())]
        q = collections.defaultdict(collections.Counter)
        for s in kept:
            for qa in s["qa"]:
                q[qa["qid"]][json.dumps(qa["answer"])] += 1
        lines.append("\n| question | answers | flag |\n|---|---|---|")
        for qid, cnt in q.items():
            flag = "only one answer" if len(cnt) < 2 else ("imbalanced >5:1" if max(cnt.values()) > 5 * min(cnt.values()) else "")
            lines.append(f"| {qid} | {', '.join(f'{k}: {v}' for k, v in sorted(cnt.items()))} | {flag} |")
        lines.append("")
    (OUT / "coverage.md").write_text("\n".join(lines))


if __name__ == "__main__":
    exclude = json.loads(EXCLUDE.read_text()) if EXCLUDE.exists() else {}
    args = [a for a in sys.argv[1:] if a != "--force"]
    wanted = args or sorted(p.stem for p in (OUT / "samples").glob("*.jsonl"))
    results = {ui: build_ui(ui, exclude) for ui in wanted}
    coverage(results)
    print(f"Review sheets: {OUT / 'review'}  ·  coverage: {OUT / 'coverage.md'}")
