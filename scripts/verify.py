"""Offline checks for the public experiment record. No GPU required."""
import ast
import csv
import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
for path in (root / "scripts").glob("*.py"):
    ast.parse(path.read_text())
for path in root.rglob("*.md"):
    for link in re.findall(r"\]\(([^)]+)\)", path.read_text()):
        if not link.startswith("https://"):
            assert (path.parent / link.split("#")[0]).is_file(), link
with (root / "results/observations.csv").open() as stream:
    rows = list(csv.DictReader(stream))
for row in rows:
    assert len(row) == 10 and None not in row and None not in row.values()
    if row["seconds"]:
        rate = int(row["output_tokens"]) / float(row["seconds"])
        assert abs(rate - float(row["tokens_per_s"])) < 0.03, row
    if row["status"] not in ("reported", "measured"):
        assert not row["tokens_per_s"]
print(f"Validated {len(rows)} records, Python syntax and local links")
