"""Refresh the static report from the saved experimental records."""

import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def main():
    run = read("results.json")
    profiles = [read(f"profile-{n}.json") for n in (42, 43, 44)]
    extra = read("direct_check.json")
    if run["selection"]["winner"] != "11xx1EEE111E11E1EEEEE" or any(
        p["word"] != run["selection"]["winner"] for p in profiles
    ):
        raise ValueError("This report describes the LogGap experiment only")
    data = {
        "runs": run["runs"],
        "extra": extra["runs"],
        "ms": {
            name: median(p["milliseconds"][name] for p in profiles)
            for name in profiles[0]["milliseconds"]
        },
    }
    page = HERE / "index.html"
    marker = "/*LANGUAGE_DATA*/"
    before, _, after = page.read_text(encoding="utf-8").split(marker)
    payload = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    page.write_text(marker.join([before, payload, after]), encoding="utf-8")


if __name__ == "__main__":
    main()
