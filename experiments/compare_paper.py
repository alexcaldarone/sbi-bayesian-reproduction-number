"""Optional cross-check against the LaTeX source and PDFs in a matching paper checkout."""

import argparse
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def estimates(source):
    tables = []
    for name in ("paper.tex", "appendix.tex", "tables/horizon_accuracy_revised.tex"):
        text = (source / name).read_text()
        tables.extend(re.findall(r"\\begin{table}.*?\\end{table}", text, re.S))
    result = {}
    for number, table in enumerate(tables[1:], 2):
        rows = []
        for line in table.splitlines():
            if "&" not in line or "cov}_{90}" in line:
                continue
            values = []
            for part in line.split("&")[1 if number in (6, 7) else 2 :]:
                if part.strip().startswith("$") or number == 8:
                    values.extend(re.findall(r"\b\d+(?:\.\d+)?\b", part.replace("{,}", "")))
            if values:
                rows.append(values)
        result[str(number)] = rows
    return result


def compare(source, out):
    if estimates(source) != json.loads(
        (Path(__file__).resolve().with_name("printed.json")).read_text()
    ):
        raise ValueError("The paper's printed values differ from the regression fixture")
    print("Matched the numerical fixture to the manuscript.")
    files = sorted(out.glob("*.pdf"))
    if len(files) != 9:
        raise ValueError("Expected 9 PDFs in a fresh output directory")
    pages = 0
    for new in files:
        (old,) = (source / "figures").rglob(new.name)
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for tag, pdf in (("paper", old), ("new", new)):
                subprocess.run(
                    ["pdftoppm", "-r", "128", str(pdf), str(directory / tag)], check=True
                )
            a, b = [sorted(directory.glob(f"{tag}-*.ppm")) for tag in ("paper", "new")]
            for index, (left, right) in enumerate(zip(a, b, strict=True), 1):
                if left.read_bytes() != right.read_bytes():
                    raise ValueError(f"{new.name} page {index} differs at 128 dpi")
                pages += 1
        print("Matched", new.name)
    if pages != 11:
        raise ValueError(f"Expected 11 pages, got {pages}")
    print("All 11 pages match at 128 dpi.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", type=Path)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parents[1] / "outputs/paper"
    )
    args = parser.parse_args()
    compare(args.paper, args.out)
