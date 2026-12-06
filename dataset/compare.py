"""How close the dataset is to what decision models see in the MCP e2e suite.

    python3 compare.py [e2e_dir]

e2e_dir: an extracted e2e results folder with results.jsonl and raw/<scenario>_r0.agents.json +
agentN-itK.png (default: out/e2e_ref, extracted from dataset/onejev-*.tar.gz). Compares, for the
UIs both have:

  crops      sizes of the crops (one per e2e agent; one per crop instance here, on the e2e
             suite's 1280×800 DPR 1 screen), as quantiles
  after end  share of an agent's frames that come after the job ended: the e2e suite stops a notify
             agent at its notification and watches a near-miss run 3 min more
  questions  the kind of question (plain noul / choice / score) and how it's worded

Writes out/compare.md.
"""

import collections
import glob
import json
import re
import sys
import tarfile
from datetime import datetime
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"

# e2e scenario id prefix → dataset UI (demo page)
E2E_UI = {
    "ansys": "ansys_mechanical", "ae_": "aftereffects_queue", "colab": "colab_training", "annotation": "dataannotation_runs",
    "comsol": "comsol_study", "unreal": "unreal_render", "maya": "maya_render", "nuke": "nuke_render",
    "ticketmaster": "ticketmaster_queue", "distracted": "focus_session", "steam": "steam_download", "render_fails": "capcut_render",
    "dmv": "dmv_appointments", "restock": "restock", "gmail": "gmail_inbox", "github": "fake_github_workflow",
    "airbnb": "airbnb_inbox", "ebay": "ebay_auction", "btc": "tradingview_btc", "meet": "google_meet",
    "fusion360": "fusion360_assembly", "ubereats": "ubereats_tracking", "claude_code": "claude_code", "drive": "drive_upload",
    "shiny": "pokemon_battle", "valorant": "valorant_queue", "whatsapp": "whatsapp_web", "rust": "cargo_build",
    "linux": "linux_update", "battery": "macos_battery", "site_down": "site_down", "findmy": "findmy_map", "deploy_after": "gitlab_pipeline",
}
DECISION = {"OneJev-0.8B", "clef-flash"}


def ui_of(scenario: str):
    return next((ui for p, ui in E2E_UI.items() if scenario.startswith(p)), None)


def quantiles(xs, ps=(0.1, 0.25, 0.5, 0.75, 0.9)):
    xs = sorted(xs)
    return [xs[int(p * (len(xs) - 1))] for p in ps] if xs else []


def style(text: str) -> dict:
    t = text.strip()
    return {
        "words": len(t.split()),
        "quotes_ui_text": bool(re.search(r"[\"'“‘].+?[\"'”’]", t)),
        "on_screen": "on screen" in t.lower(),
        "carries_context": bool(re.search(r"\b(currently|now shows|is currently|still)\b", t, re.I)),
        "still": bool(re.search(r"\bstill\b|in progress|running", t, re.I)),
    }


def e2e(dir_: Path):
    res = {json.loads(l)["id"].replace(" ", "_"): json.loads(l) for l in (dir_ / "results.jsonl").read_text().splitlines() if l.strip()}
    agents = []
    for f in sorted(glob.glob(str(dir_ / "raw" / "*.agents.json"))):
        scen = Path(f).name.replace("_r0.agents.json", "")
        r = res.get(scen)
        for i, a in enumerate(json.loads(Path(f).read_text())):
            if a["model_name"] not in DECISION or not a["iterations"]:
                continue
            ts = [datetime.fromisoformat(it["startTime"].replace("Z", "+00:00")).timestamp() for it in a["iterations"]]
            trig = ts[-1] - (r["latencyMs"] / 1000 if r and r.get("latencyMs") is not None else 180)
            png = dir_ / "raw" / f"{scen}_r0.agent{i + 1}-it1.png"
            sp = a["system_prompt"].replace("$SCREEN", "").replace("$IMEMORY", "").strip()
            agents.append({
                "scenario": scen, "ui": ui_of(scen), "expect": r["expect"] if r else None,
                "size": Image.open(png).size if png.exists() else None,
                "frames": len(ts), "after": sum(t >= trig for t in ts),
                "kind": "choice" if sp.startswith("{") else "noul",
                "text": json.loads(sp)["questions"] and next(iter(json.loads(sp)["questions"].values()))["instructions"] if sp.startswith("{") else sp,
                "images": a["system_prompt"].count("$SCREEN") + a["system_prompt"].count("$IMEMORY"),
            })
    return agents


def ours():
    frames = []
    for f in sorted((OUT / "frames").glob("*.jsonl")):
        frames += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    return frames


def main():
    ref = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / "e2e_ref"
    if not ref.exists():
        tars = sorted(ROOT.glob("onejev-*.tar.gz"))
        if not tars:
            sys.exit("no e2e results: pass a folder, or put an onejev-*.tar.gz in dataset/")
        with tarfile.open(tars[-1]) as t:
            t.extractall(OUT / "e2e_tmp", filter="data")
        next((OUT / "e2e_tmp").iterdir()).rename(ref)
        (OUT / "e2e_tmp").rmdir()
    A, F = e2e(ref), ours()
    uis = sorted({s["ui"] for s in F})
    moments = {}
    for ui in uis:
        for l in (OUT / "moments" / f"{ui}.jsonl").read_text().splitlines():
            m = json.loads(l)
            moments[m["id"]] = m
    moments_of = lambda s: moments[s["moments"][0]]
    L = ["# Dataset vs e2e\n", f"e2e: {len(A)} decision-model agents from {ref.name}. Dataset: {len(F)} frames over {', '.join(uis)}.\n"]

    # Crops: e2e per agent; ours per crop instance, on the e2e screen (1280×800, DPR 1).
    ec = [a["size"] for a in A if a["size"] and a["images"] == 1]
    inst = {}
    for s in F:
        inst.setdefault(s["crop_id"], s)
    oc = [tuple(s["size"]) for s in inst.values() if s["dpr"] == 1 and moments_of(s)["episode"]["viewport"] == {"w": 1280, "h": 800}]
    L.append("## Crops (px; e2e: one per agent · ours: one per crop instance on a 1280×800, DPR 1 screen)\n")
    L.append("| | n | width q10/q25/q50/q75/q90 | height q10/q25/q50/q75/q90 | area / screen q50 |\n|---|---|---|---|---|")
    for name, c in (("e2e (all UIs)", ec), ("e2e (these UIs)", [a["size"] for a in A if a["size"] and a["ui"] in uis and a["images"] == 1]), ("dataset", oc)):
        if c:
            L.append(f"| {name} | {len(c)} | {quantiles([w for w, h in c])} | {quantiles([h for w, h in c])} | {quantiles([w * h / 1024000 for w, h in c])[2]:.3f} |")

    # After the end.
    L.append("\n## Frames after the job ended (share of an agent's frames)\n")
    L.append("| | notify runs (agent stops at the alert) | near-miss runs (3 min more) |\n|---|---|---|")
    en = [a for a in A if a["expect"] == "notify"]
    es = [a for a in A if a["expect"] == "silent"]
    share = lambda xs: f"{sum(a['after'] for a in xs) / max(1, sum(a['frames'] for a in xs)):.1%} ({sum(a['frames'] for a in xs)} frames)"
    ours_n = [s for s in F if s.get("sampling") == "loop" and len(s["frames"]) == 1 and moments[s["moments"][0]]["episode"]["tailMs"] < 180_000]
    ours_s = [s for s in F if s.get("sampling") == "loop" and len(s["frames"]) == 1 and moments[s["moments"][0]]["episode"]["tailMs"] >= 180_000]
    o = lambda xs: f"{sum(s['phase'] == 'end' for s in xs) / max(1, len(xs)):.1%} ({len(xs)} frames)"
    L.append(f"| e2e | {share(en)} | {share(es)} |")
    L.append(f"| dataset (loop frames) | {o(ours_n)} | {o(ours_s)} |")

    # Questions.
    L.append("\n## Questions\n")
    ek = collections.Counter(a["kind"] for a in A if a["images"] == 1)
    seen = {}
    for s in F:
        for qa in s["qa"]:
            seen[(s["ui"], qa["qid"], qa["wording"])] = qa["question"]
    ok = collections.Counter(q["type"] for q in seen.values())
    tot = lambda c: sum(c.values()) or 1
    L.append("| | noul | choice | score |\n|---|---|---|---|")
    L.append(f"| e2e agents | {ek['noul'] / tot(ek):.0%} | {ek['choice'] / tot(ek):.0%} | 0% |")
    L.append(f"| dataset questions | {ok['noul'] / tot(ok):.0%} | {ok['choice'] / tot(ok):.0%} | {ok['score'] / tot(ok):.0%} |")
    es_ = [style(a["text"]) for a in A if a["kind"] == "noul" and a["images"] == 1]
    os_ = [style(q["instructions"]) for q in seen.values() if q["type"] == "noul"]
    L.append("\n| noul wording | words (median) | quotes the UI's text | says \"on screen\" | asks if it's still going |\n|---|---|---|---|---|")
    for name, st in (("e2e", es_), ("dataset", os_)):
        if st:
            L.append(f"| {name} | {quantiles([x['words'] for x in st])[2]} | {sum(x['quotes_ui_text'] for x in st) / len(st):.0%} | "
                     f"{sum(x['on_screen'] for x in st) / len(st):.0%} | {sum(x['still'] for x in st) / len(st):.0%} |")
    (OUT / "compare.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
