
"""Restore original SCATS 4832 configuration structure."""

from pathlib import Path, PurePosixPath
import zipfile
import shutil
import re
import json

ROOT = Path(__file__).resolve().parents[1]

BASE = ROOT / "datasets" / "metadata" / "configurations"

ARCHIVE = BASE / "archives" / "scats_4750_4999.zip"

OUTPUT = BASE / "restored" / "4832"

REPORTS = ROOT / "reports"

OUTPUT.mkdir(parents=True, exist_ok=True)

pattern = re.compile(r"(?<!\d)0*4832(?!\d)")

records = []

with zipfile.ZipFile(ARCHIVE) as archive:

    for member in archive.infolist():

        if member.is_dir():
            continue

        original = member.filename.replace("\\", "/")

        if not pattern.search(original):
            continue

        relative = PurePosixPath(original)

        # Prevent unsafe archive paths.
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or any(":" in part for part in relative.parts)
        ):
            raise ValueError(
                f"Unsafe archive path: {original}"
            )

        destination = OUTPUT.joinpath(*relative.parts)

        destination.resolve().relative_to(
            OUTPUT.resolve()
        )

        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with archive.open(member) as source:
            with destination.open("wb") as target:
                shutil.copyfileobj(source, target)

        if destination.stat().st_size != member.file_size:
            raise ValueError(
                f"File size mismatch: {destination}"
            )

        records.append({
            "original_path": original,
            "restored_path": str(
                destination.relative_to(ROOT)
            ),
            "size_bytes": member.file_size
        })

if not records:
    raise ValueError("No matching configuration files")

html_files = [
    row["restored_path"]
    for row in records
    if row["original_path"].lower().endswith(
        (".htm", ".html")
    )
]

summary = {
    "site_id": 4832,
    "restored_files": len(records),
    "total_bytes": sum(
        row["size_bytes"] for row in records
    ),
    "original_structure_preserved": True,
    "html_files": html_files,
    "html_links_verified": False,
    "configuration_content_verified": False,
    "files": records
}

(REPORTS / "configuration_restoration.json").write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8"
)

print("=" * 60)
print("SCATS 4832 CONFIGURATION RESTORATION")
print("=" * 60)

print("Restored files:", len(records))
print("HTML documents:", len(html_files))
print("Total bytes:", summary["total_bytes"])

print("\nHTML document paths:")

for path in html_files:
    print(path)

print("\nRestoration completed.")
