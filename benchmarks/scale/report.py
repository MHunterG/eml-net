"""Generate a standalone WikiText-2 report, optionally following a live run."""

import argparse
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def snapshot(folder):
    result = folder / "results.json"
    if result.exists():
        return read(result)
    config = read(folder / "config.json")
    rows = []
    for seed in config["seeds"]:
        for name in config["activations"]:
            stem = f"{name}-{seed}"
            final = folder / f"{stem}.json"
            progress = folder / f"{stem}-progress.json"
            if final.exists():
                rows.append(read(final))
            elif progress.exists():
                try:
                    rows.append(read(progress))
                except FileNotFoundError:
                    rows.append(read(final))
    return {"runs": rows, "config": config}


def render(folder, out, watch=False):
    data = snapshot(folder)
    cfg = data["config"]
    rows = data["runs"]
    for seed in cfg["seeds"]:
        match = [r for r in rows if r["seed"] == seed]
        if len({r["init_sha256"] for r in match}) > 1:
            raise ValueError(f"unmatched initialization for seed {seed}")
    done = "mean" in data
    view = {"config": cfg, "runs": rows, "live": watch and not done, "done": done}
    if done:
        spaced = read(folder / "validation.json")["runs"]
        expected = {
            (seed, name) for seed in cfg["seeds"] for name in cfg["activations"]
        }
        if (
            len(rows) != len(expected)
            or {(r["seed"], r["name"]) for r in rows} != expected
        ):
            raise ValueError("incomplete or duplicated results")
        for r in rows:
            scores = {
                v["step"]: v
                for v in spaced
                if v["seed"] == r["seed"] and v["name"] == r["name"]
            }
            if set(scores) != {cfg["steps"] // 4, cfg["decay_end"], cfg["steps"]} - {0}:
                raise ValueError("missing validation checkpoint")
            if scores[cfg["steps"]]["weights_sha256"] != r["weights_sha256"]:
                raise ValueError("test and validation checkpoints differ")
        view["spaced"] = spaced
    payload = json.dumps(view, allow_nan=False).replace("<", "\\u003c")
    marker = "/*SCALE_DATA*/"
    before, _, after = (HERE / "index.html").read_text(encoding="utf-8").split(marker)
    page = marker.join([before, payload, after])
    if not out.exists() or out.read_text(encoding="utf-8") != page:
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(page, encoding="utf-8")
        tmp.replace(out)
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=HERE)
    parser.add_argument("--out", type=Path, default=Path("artifacts/scale/index.html"))
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    print(args.out.resolve(), flush=True)
    while not render(args.folder, args.out, args.watch) and args.watch:
        time.sleep(10)


if __name__ == "__main__":
    main()
