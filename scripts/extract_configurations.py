
"""EcoTwin selective SCATS configuration extraction."""

from pathlib import Path
import zipfile
import re
import json
import shutil
import hashlib

ROOT = Path(__file__).resolve().parents[1]

BASE = ROOT / "datasets" / "metadata" / "configurations"
ARCHIVES = BASE / "archives"
SELECTED = BASE / "selected"
REPORTS = ROOT / "reports"

SELECTED.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

TARGETS = {
    "scats_2250_2499.zip": [2301, 2302, 2303],
    "scats_4750_4999.zip": [4832]
}


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def extract_archive(filename, site_ids):

    path = ARCHIVES / filename

    if not path.is_file():
        raise FileNotFoundError(path)

    results = []

    with zipfile.ZipFile(path) as archive:

        members = [
            item for item in archive.infolist()
            if not item.is_dir()
        ]

        print(f"\nArchive: {filename}")
        print(f"Total files: {len(members):,}")

        inventory = REPORTS / (
            path.stem + "_inventory.txt"
        )

        inventory.write_text(
            "\n".join(
                item.filename for item in members
            ),
            encoding="utf-8"
        )

        for site in site_ids:

            pattern = re.compile(
                rf"(?<!\d)0*{site}(?!\d)"
            )

            matches = [
                item for item in members
                if pattern.search(item.filename)
            ]

            destination = SELECTED / str(site)

            destination.mkdir(
                parents=True,
                exist_ok=True
            )

            extracted = []

            for index, item in enumerate(
                matches,
                start=1
            ):

                basename = Path(
                    item.filename.replace("\\", "/")
                ).name

                output = destination / (
                    f"{index:03d}_{basename}"
                )

                with archive.open(item) as source:

                    with output.open("wb") as target:

                        shutil.copyfileobj(
                            source,
                            target
                        )

                if output.stat().st_size != item.file_size:

                    raise ValueError(
                        f"File size mismatch: {output}"
                    )

                extracted.append({
                    "archive_member": item.filename,

                    "output": str(
                        output.relative_to(ROOT)
                    ),

                    "size_bytes": item.file_size,

                    "sha256": sha256_file(output)
                })

                print(
                    f"Extracted site {site}: "
                    f"{output.name}"
                )

            results.append({
                "site_id": site,

                "archive": filename,

                "matched_files": len(matches),

                "files": extracted,

                "status": (
                    "candidate_files_extracted"
                    if extracted
                    else "no_filename_match"
                ),

                "content_verified": False
            })

            if not matches:

                print(
                    f"WARNING: No filename match "
                    f"for site {site}"
                )

    return results


def main():

    print("=" * 65)
    print("ECOTWIN - SCATS CONFIGURATION EXTRACTION")
    print("=" * 65)

    results = []

    for filename, sites in TARGETS.items():

        results.extend(
            extract_archive(filename, sites)
        )

    summary = {
        "target_sites": 4,

        "sites_with_candidate_files": sum(
            row["matched_files"] > 0
            for row in results
        ),

        "total_extracted_files": sum(
            row["matched_files"]
            for row in results
        ),

        "total_extracted_bytes": sum(
            item["size_bytes"]
            for row in results
            for item in row["files"]
        ),

        "detector_mapping_verified": False,

        "configuration_content_verified": False,

        "sites": results
    }

    output = (
        REPORTS /
        "configuration_extraction_summary.json"
    )

    output.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    print("\nEXTRACTION SUMMARY")

    print(
        json.dumps(summary, indent=4)
    )

    print("\nConfiguration extraction completed.")


if __name__ == "__main__":
    main()
