"""Download IC50 bioactivity data for one ChEMBL target.

The raw CSV this writes is not tracked by git. Run this script to rebuild it:

    python scripts/download_chembl.py --target CHEMBL203

Filters and why:
  assay_type=B     binding assays only, so functional and ADMET readouts do
                   not end up mixed into the same column
  standard_type    IC50 only: mixing IC50 and Ki would mean modelling two
                   different quantities as if they were one
  pchembl_value    ChEMBL's -log10 of the molar activity, already converted
"""

import argparse
import csv
import sys
import time
from pathlib import Path
from urllib.parse import urlencode

import requests

API = "https://www.ebi.ac.uk/chembl/api/data"
PAGE_SIZE = 1000

FIELDS = [
    "molecule_chembl_id",
    "canonical_smiles",
    "standard_type",
    "standard_relation",
    "standard_value",
    "standard_units",
    "pchembl_value",
    "assay_chembl_id",
    "document_chembl_id",
]


def fetch_activities(target: str, standard_type: str) -> list[dict]:
    """Page through the activity endpoint and return every record.

    ChEMBL serves at most 1000 records per request, so the offset has to
    advance on every iteration. Forgetting that does not raise an error: it
    silently returns the first page over and over.

    Args:
        target: A ChEMBL target identifier, e.g. "CHEMBL203" for EGFR.
        standard_type: The activity type to keep, e.g. "IC50".

    Returns:
        One dict per activity record, with ChEMBL's own field names. Only
        the fields listed in FIELDS are written to the CSV.
    """
    params = {
        "target_chembl_id": target,
        "standard_type": standard_type,
        "assay_type": "B",
        "pchembl_value__isnull": "false",
        "limit": PAGE_SIZE,
        "offset": 0,
        "format": "json",
    }
    rows = []
    while True:
        url = f"{API}/activity.json?{urlencode(params)}"
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        payload = response.json()
        batch = payload["activities"]
        total = payload["page_meta"]["total_count"]
        rows.extend(batch)
        print(f"{len(rows)} / {total} activities", file=sys.stderr)
        if len(batch) < PAGE_SIZE or len(rows) >= total:
            break
        params["offset"] += PAGE_SIZE
        time.sleep(0.2)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", default="CHEMBL203")
    parser.add_argument("--standard-type", default="IC50")
    args = parser.parse_args()

    rows = fetch_activities(args.target, args.standard_type)

    out = Path("data/raw") / f"{args.target.lower()}_{args.standard_type.lower()}_raw.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out}", file=sys.stderr)


if __name__ == "__main__":
    main()