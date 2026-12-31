"""Rebuild the offline comparison from the saved model and timing reports."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pack(results):
    config = results["config"]
    expected = {
        (name, seed) for name in config["activations"] for seed in config["seeds"]
    }
    if {(r["name"], r["seed"]) for r in results["runs"]} != expected or len(
        results["runs"]
    ) != len(expected):
        raise ValueError("missing or repeated model")
    for seed in config["seeds"]:
        if len({r["init_sha256"] for r in results["runs"] if r["seed"] == seed}) != 1:
            raise ValueError("unmatched weights")
    for name, row in results["mean"].items():
        for section in ("test", "without_unk"):
            for metric in ("bpc", "accuracy"):
                pooled = mean(
                    r[section][metric] for r in results["runs"] if r["name"] == name
                )
                if not math.isclose(pooled, row[section][metric]):
                    raise ValueError(f"{name} inconsistent {section} {metric}")
    # Omit hashes and redundant individual counts from the interactive view.
    runs = []
    for row in results["runs"]:
        out = {"name": row["name"], "seed": row["seed"]}
        if "failure" in row:
            out["failure"] = row["failure"]
        else:
            if len(row["history"]) != 4:
                raise ValueError("expected four validation points")
            for section in ("test", "without_unk"):
                count = (
                    results["test_chars"]
                    - 1
                    - (5 * results["test_unk"] if section == "without_unk" else 0)
                )
                if row[section]["targets"] != count or not math.isclose(
                    row[section]["correct"] / count, row[section]["accuracy"]
                ):
                    raise ValueError(f"inconsistent character counts for {section}")
                out[section] = {k: row[section][k] for k in ("bpc", "accuracy")}
            out["curve"] = [r["validation"]["bpc"] for r in row["history"]]
            out["seconds"] = row["history"][-1]["train_s"]
        runs.append(out)
    return {
        "params": results["runs"][0]["params"],
        "train": config["train_chars"],
        "targets": results["test_chars"] - 1,
        "masked": 5 * results["test_unk"],
        "model": config["model"],
        "seeds": config["seeds"],
        "steps": config["steps"],
        "validation": config["validation_targets"],
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE)
    parser.add_argument("--out", type=Path, default=HERE / "index.html")
    args = parser.parse_args()
    big = read(args.data / "results.json")
    small = read(args.data / "control.json")
    for key in ("hashes", "batch", "steps", "seeds", "vocab", "validation_targets"):
        if big["config"][key] != small["config"][key]:
            raise ValueError(f"mismatched {key}")
    if big["config"]["model"]["context"] != small["config"]["model"]["context"]:
        raise ValueError("contexts differ")
    speed = read(args.data / "profile.json")
    data = {"large": pack(big), "small": pack(small), "ms": speed["median_ms"]}
    marker = "/*WIKI_DATA*/"
    before, _, after = (HERE / "index.html").read_text(encoding="utf-8").split(marker)
    payload = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(marker.join([before, payload, after]), encoding="utf-8")


if __name__ == "__main__":
    main()
