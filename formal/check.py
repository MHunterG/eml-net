"""Check the real-valued identities and Python postfix words using a NEMS build."""

import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TERMS = {
    "ADD": "shifted x y",
    "MUL": "prod x y",
    "BUMP": "bump x",
    "AFFINE_BUMP": "affineBump x",
    "NEG_AFFINE_BUMP": "negAffineBump x",
    "LOG_BUMP": "logBump x",
    "LOG_GAP": "logGap x",
    "SIGMOID": "sig x",
    "TANH": "hyperbolic x",
    "SILU": "prod x (sig x)",
}


def claims(build):
    tree_literal = runpy.run_path(str(build / "audit.py"))["tree_literal"]
    words = runpy.run_path(str(ROOT / "eml_net/formulas.py"))
    yield "namespace EmlNet\nopen Nems\nset_option maxRecDepth 8192"
    yield "set_option maxHeartbeats 4000000"
    for name, term in TERMS.items():
        word = words[name]
        if not word or set(word) - set("1xyE"):
            raise ValueError(f"invalid alphabet for {name}")
        yield f"theorem code_{name} : nodes ({term}) = {len(word)} ∧"
        yield f"    ({term}) = {tree_literal(word)} := by"
        yield "  exact ⟨by decide +kernel, rfl⟩"
        yield f"#print axioms {name}\n#print axioms code_{name}"
    yield "end EmlNet"


def main():
    nems = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "nems"
    build = nems.resolve() / "formal"
    if not (build / ".lake/build/lib/lean/NemsReal.olean").is_file():
        sys.exit(f"First run make lean in {nems}")
    source = (ROOT / "formal/Net.lean").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "Check.lean"
        path.write_text(
            source + "\n" + "\n".join(claims(build)) + "\n", encoding="utf-8"
        )
        subprocess.run(
            [
                "sh",
                "-ec",
                '. ./lean-env.sh && lake env lean -DwarningAsError=true "$1"',
                "check",
                str(path),
            ],
            cwd=build,
            check=True,
        )


if __name__ == "__main__":
    main()
