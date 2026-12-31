"""Bundle the recorded runs as an offline, interactive HTML report."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def bundle(folder):
    run = read(folder / "search.json")
    cv = read(folder / "cv.json")
    timing = read(folder / "profile.json")
    if run["winner"] != timing["rpn"] or any(
        run[key] != cv[key] for key in ("split_seed", "distinct", "max_k")
    ):
        raise ValueError(f"mismatched reports in {folder}")
    return {
        "profile": timing,
        "rounds": run["rounds"],
        "mean": cv["mean"],
        "folds": [row["evaluation"]["mean"] for row in cv["folds"]],
        "test_size": cv["test_size"],
        "words": [row["winner"] for row in cv["folds"]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE)
    parser.add_argument("--out", type=Path, default=Path("artifacts/report.html"))
    args = parser.parse_args()
    data = {
        "search": bundle(args.data / "search"),
        "distinct": bundle(args.data / "distinct"),
        "Bump": {"profile": read(args.data / "profile-bump.json")},
    }
    template = (HERE / "report.html").read_text(encoding="utf-8")
    marker = "/*EML_DATA*/"
    before, _, after = template.split(marker)
    payload = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(marker.join((before, payload, after)), encoding="utf-8")
    print(args.out.resolve())


if __name__ == "__main__":
    main()
