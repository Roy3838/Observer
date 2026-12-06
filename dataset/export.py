"""Exports the built dataset (out/frames/*.jsonl + the crops) to the Hugging Face dataset repo.

    .venv/bin/python export.py --local out/hf      write parquet shards locally (a dry run)
    .venv/bin/python export.py --push              upload to the private HF repo (needs `hf auth login`)
    .venv/bin/python export.py --push ui_a ui_b    only some UIs (testing)

One row per crop (a pair row carries its two crops), with that crop's questions in `qa`. Nothing
is filtered or split here: every row is exported, and these columns let training choose later:

    fold          0–4, per UI (all of a UI's rows share one fold), so a held-out fold is unseen UIs
    sampling      loop (the agent's 10 s screenshots) / boost (a rare state) / extra (extra episodes) / before
    qa.balanced   in the 3:1 per-question cut, capped at 4,000 QA rows per UI (fixed seed)
    qa.weight     the same idea as a loss weight: inverse answer frequency × the per-UI cap
"""

import argparse
import collections
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "out"
REPO = "observer-ui-decisions"
FOLDS = 5
RATIO = 3  # majority:minority answers kept per (ui, question) in `balanced`
UI_CAP = 4000  # QA rows per UI in `balanced`
SEED = 1332

# The second batch of UIs, built from researched evidence (dataset/uis/index.ts, "v2").
V2 = {"bambu_print", "grafana_dashboard", "home_assistant", "comfyui_queue", "lmstudio_download", "nvtop_gpu",
      "slack_mentions", "k9s_pods", "banner_classes", "mercadolibre_envio", "united_flight", "windows_update",
      "explorer_copy", "outlook_inbox"}


def load(uis):
    rows = {}
    for ui in uis:
        rows[ui] = [json.loads(l) for l in (OUT / "frames" / f"{ui}.jsonl").read_text().splitlines() if l.strip()]
    return rows


def viewports(ui):
    """Episode id → (viewport, outcome), from the sweep's moments."""
    eps = {}
    for l in (OUT / "moments" / f"{ui}.jsonl").read_text().splitlines():
        if l.strip():
            e = json.loads(l)["episode"]
            eps[e["id"]] = (e["viewport"], e["outcome"])
    return eps


def assign_folds(rows):
    """Greedy, largest UI first, to the fold with the fewest QA rows: v2 UIs first, so each fold gets
    2–3 of them, then v1. Deterministic."""
    load_ = [0] * FOLDS
    count = [0] * FOLDS
    folds = {}
    size = {ui: sum(len(s["qa"]) for s in r) for ui, r in rows.items()}
    for group in (sorted(u for u in rows if u in V2), sorted(u for u in rows if u not in V2)):
        for ui in sorted(group, key=lambda u: -size[u]):
            f = min(range(FOLDS), key=lambda i: (count[i] if ui in V2 else 0, load_[i], i))
            folds[ui] = f
            load_[f] += size[ui]
            count[f] += 1
    return folds


def balance(rows):
    """(ui, sample index, qa index) → (balanced, weight)."""
    rng = random.Random(SEED)
    out = {}
    for ui, samples in rows.items():
        cells = collections.defaultdict(lambda: collections.defaultdict(list))
        for i, s in enumerate(samples):
            for j, q in enumerate(s["qa"]):
                cells[q["qid"]][str(q["answer"])].append((i, j))
        kept = []
        total = sum(len(v) for by in cells.values() for v in by.values())
        ui_factor = min(1.0, UI_CAP / total)
        for qid, by in cells.items():
            n = sum(len(v) for v in by.values())
            k = len(by)
            low = min(len(v) for v in by.values())
            for ans, keys in by.items():
                w = n / (k * len(keys)) * ui_factor
                for key in keys:
                    out[(ui, *key)] = [False, w]
                if k < 2:
                    continue  # a question with one answer here teaches nothing balanced
                keys = keys[:]
                rng.shuffle(keys)
                kept += keys[: RATIO * low]
        rng.shuffle(kept)
        for key in kept[:UI_CAP]:
            out[(ui, *key)][0] = True
    return out


def generate(rows, folds, bal):
    for ui, samples in rows.items():
        eps = viewports(ui)
        for i, s in enumerate(samples):
            ep = s["moments"][0].split("/")[1]
            vp, outcome = eps[ep]
            before = s.get("before") or {}
            yield {
                "id": s["id"],
                "ui": ui,
                "fold": folds[ui],
                "batch": "v2" if ui in V2 else "v1",
                "episode": ep,
                "outcome": outcome,
                "moments": s["moments"],
                "sampling": s["sampling"],
                "phase": s["phase"],
                "ui_state": s["state"],
                "values": json.dumps(s["values"], ensure_ascii=False),
                "before_state": before.get("state"),
                "before_values": json.dumps(before["values"], ensure_ascii=False) if before else None,
                "crop": {k: float(s["crop"][k]) for k in ("x", "y", "w", "h")},
                "band": s["band"],
                "jpeg": s["jpeg"],
                "dpr": s["dpr"],
                "viewport": {"w": vp["w"], "h": vp["h"]},
                "images": [str(OUT / p) for p in s["frames"]],
                "qa": [
                    {
                        "qid": q["qid"],
                        "type": q["question"]["type"],
                        "instructions": q["question"]["instructions"],
                        "question": json.dumps(q["question"], ensure_ascii=False),
                        "answer": str(q["answer"]),
                        "wording": q["wording"],
                        "balanced": bal[(ui, i, j)][0],
                        "weight": round(bal[(ui, i, j)][1], 5),
                    }
                    for j, q in enumerate(s["qa"])
                ],
            }


def features():
    from datasets import Features, Image, List, Value
    s = lambda: Value("string")
    return Features({
        "id": s(), "ui": s(), "fold": Value("int8"), "batch": s(), "episode": s(), "outcome": s(),
        "moments": List(s()), "sampling": s(), "phase": s(), "ui_state": s(), "values": s(),
        "before_state": s(), "before_values": s(),
        "crop": {k: Value("float32") for k in ("x", "y", "w", "h")},
        "band": s(), "jpeg": Value("int16"), "dpr": Value("int8"), "viewport": {"w": Value("int16"), "h": Value("int16")},
        "images": List(Image()),
        "qa": List({
            "qid": s(), "type": s(), "instructions": s(), "question": s(), "answer": s(),
            "wording": Value("int8"), "balanced": Value("bool"), "weight": Value("float32"),
        }),
    })


def card(rows, folds, bal):
    n_rows = sum(len(r) for r in rows.values())
    n_qa = sum(len(s["qa"]) for r in rows.values() for s in r)
    n_bal = sum(1 for v in bal.values() if v[0])
    by_fold = collections.defaultdict(list)
    for ui, f in folds.items():
        by_fold[f].append(ui)
    fold_lines = "\n".join(
        f"| {f} | {len(by_fold[f])} | {sum(len(rows[u]) for u in by_fold[f]):,} | "
        f"{sum(len(s['qa']) for u in by_fold[f] for s in rows[u]):,} | {', '.join(sorted(by_fold[f]))} |"
        for f in range(FOLDS))
    return f"""---
license: other
pretty_name: Observer UI decisions
task_categories:
- visual-question-answering
size_categories:
- 100K<n<1M
---

# Observer UI decisions

Screen crops of {len(rows)} app UIs, each with yes/no, multiple-choice and score questions an
Observer agent asks while it watches a screen ("Is the export still running?", "What STATUS does the
pod show?"). For training and evaluating small decision models (System One: `noul`, `choice`, `score`).

The UIs are HTML replicas of real apps (Gmail, GitLab, Ansys, k9s, Bambu Studio, …), driven through
their states by a script. Every label is read from the page's DOM at the moment of the screenshot,
so answers match what is on screen. Crops follow the sizes the Observer MCP picks in its end-to-end
tests; some go through a JPEG round-trip first, as on the desktop app.

**{n_rows:,} rows · {n_qa:,} question–answer pairs · {len(rows)} UIs**

## Rows

One row per crop. `images` has one image, or two for a "did it change" pair (`[now, 10 s before]`).

| column | |
|---|---|
| `ui`, `fold`, `batch` | the app; its cross-validation fold (0–4); `v1` / `v2` (the 14 UIs built from researched screenshots) |
| `episode`, `outcome`, `moments` | one scripted run of the UI, how it ends, the screenshot(s) the crop came from |
| `sampling` | `loop`: the agent's regular 10 s screenshots · `boost`: extra screenshots of a rare state · `extra`: from an extra episode · `before`: the screenshot 10 s before a `boost` / `extra` one (a pair's partner, also cropped on its own) |
| `phase` | `hold` (before the job starts), `run`, `end` (after it ends) |
| `ui_state`, `values` | what the UI showed (DOM), and its read-outs (JSON) · `before_*` for pairs |
| `crop`, `band`, `jpeg`, `dpr`, `viewport` | crop box in CSS px, margin band, JPEG quality or null, device pixel ratio, window size |
| `qa[]` | `qid`, `type`, `instructions`, `question` (the System One question object, JSON), `answer`, `wording` (0 = main, ≥1 = paraphrase), `balanced`, `weight` |

`answer` is `yes` / `no` for `noul`, a criteria key for `choice`, and the 0-based index into
`criteria` for `score`.

## Splitting

There is one split. Hold out by `fold`: all rows of a UI share a fold, so a held-out fold is UIs the
model never saw. The folds are balanced by size, and each has 2–3 `v2` UIs.

| fold | UIs | rows | QA | UIs |
|---|---|---|---|---|
{fold_lines}

## Imbalance

Most questions are "still running?" over a long job, so one answer dominates. Every row is kept; two
optional aids:

- `qa.balanced` ({n_bal:,} of {n_qa:,}): per (UI, question), the rarer answer(s) plus at most
  {RATIO}× as many of each other answer, capped at {UI_CAP:,} QA per UI (seed {SEED}).
- `qa.weight`: inverse answer frequency per (UI, question) × the same per-UI cap.

Report balanced accuracy (mean recall per answer): always answering "yes" gets high plain accuracy.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("uis", nargs="*")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--local")
    g.add_argument("--push", action="store_true")
    args = ap.parse_args()

    uis = args.uis or sorted(p.stem for p in (OUT / "frames").glob("*.jsonl"))
    rows = load(uis)
    folds = assign_folds(rows)
    bal = balance(rows)
    print(f"{sum(len(r) for r in rows.values()):,} rows, {len(uis)} UIs; folds:",
          dict(collections.Counter(folds.values())), file=sys.stderr)

    from datasets import Dataset
    ds = Dataset.from_generator(generate, gen_kwargs={"rows": rows, "folds": folds, "bal": bal}, features=features())
    readme = card(rows, folds, bal)

    if args.local:
        dest = Path(args.local)
        dest.mkdir(parents=True, exist_ok=True)
        ds.to_parquet(str(dest / "data.parquet"))  # image paths only: the dry run checks rows, not bytes
        (dest / "README.md").write_text(readme)
        print(f"wrote {dest}", file=sys.stderr)
        return

    from huggingface_hub import HfApi
    api = HfApi()
    repo = f"{api.whoami()['name']}/{REPO}"
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=readme.encode(), path_in_repo="README.md", repo_id=repo, repo_type="dataset")
    ds.push_to_hub(repo, split="train", private=True, max_shard_size="500MB", embed_external_files=True)
    print(f"pushed https://huggingface.co/datasets/{repo}", file=sys.stderr)


if __name__ == "__main__":
    main()
