"""Download openly licensed sources and derive the small attributed fixtures.

Raw downloads go to artifacts/attributed-sources (gitignored). Only the derived
JSON files under oversight_bench/data/attributed are committed. Every derived
file carries a "source" block naming the creators, the license, the exact
upstream files used, and the modifications made. See ATTRIBUTION.md there.

Run: python scripts/build_attributed_data.py
Requires network access and pypdf (pip install pypdf) for the proposal text.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import statistics
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "artifacts" / "attributed-sources"
OUT = ROOT / "oversight_bench" / "data" / "attributed"
CC_BY = "CC-BY-4.0"
CC_BY_URL = "https://creativecommons.org/licenses/by/4.0/"

CASAS_URL = "https://zenodo.org/api/records/17180309/files/new_labeled_data.zip/content"
CASAS_MD5 = "86954063e1d2099d288f59227b19a749"
# Expected digests come from the committed source manifests, not fresh downloads.
REFIT_SHA256 = {
    1: "f6d43a89cc0f574f2ac647436f638deda45b86e4f38e6994e618afafc2b153f3",
    2: "399199efa4286734122f5d30e0110f15297f734b3801b7d3adfa94d51b086d12",
    3: "9758c6fc13be9fc73c851331c40f76cabed45468be737d5c103ee4186252704e",
    4: "0a0e509cc44a88d4193593b5f67c9324e34d331b8ae57ef798e00001959e3068",
    5: "d04edb35125e63cc4aae6d2bd8945a7510e5c8139ef227878e8e1302b2154740",
}
REFIT_URL = "https://zenodo.org/api/records/5063428/files/CLEAN_House{house}.csv/content"
REFIT_BYTES = 4 * 1024 * 1024
BEIJING_URL = (
    "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"
)
BEIJING_SHA256 = "b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4"
OGRANTS_COMMIT = "6c860d4fb0ed0b4c9190367b14352d6757793f78"
OGRANTS_URL = (
    "https://raw.githubusercontent.com/weecology/ogrants/"
    + OGRANTS_COMMIT
    + "/proposals/{name}.pdf"
)
OGRANTS_SHA256 = {
    "huber_felix_2017": "4c92bdaa7ab147568d7e347ff094fb368bbb3e496d590cc837e78a55a588c23d",
    "manuel_tracey_2017": "a214bc6111494d214e1e7c38decaf25144c7111d66a1ce899a3d1df8882a55c4",
}
REQUESTS_URL = "https://github.com/psf/requests"
REQUESTS_COMMIT = "611c6162cbc4ac2020a2f91c7cfa4f3abf9bbb60"

# Appliance names per IAM column, from the REFIT CLEAN_READ_ME_081116.txt
# (CC BY 4.0). Makes and models are omitted.
REFIT_APPLIANCES = {
    1: [
        "Fridge",
        "Freezer (1)",
        "Freezer (2)",
        "Washer Dryer",
        "Washing Machine",
        "Dishwasher",
        "Computer",
        "Television Site",
        "Electric Heater",
    ],
    2: [
        "Fridge-Freezer",
        "Washing Machine",
        "Dishwasher",
        "Television Site",
        "Microwave",
        "Toaster",
        "Hi-Fi",
        "Kettle",
        "Overhead Fan",
    ],
    3: [
        "Toaster",
        "Fridge-Freezer",
        "Freezer",
        "Tumble Dryer",
        "Dishwasher",
        "Washing Machine",
        "Television Site",
        "Microwave",
        "Kettle",
    ],
    4: [
        "Fridge",
        "Freezer",
        "Fridge-Freezer",
        "Washing Machine (1)",
        "Washing Machine (2)",
        "Desktop Computer",
        "Television Site",
        "Microwave",
        "Kettle",
    ],
    5: [
        "Fridge-Freezer",
        "Tumble Dryer",
        "Washing Machine",
        "Dishwasher",
        "Desktop Computer",
        "Television Site",
        "Microwave",
        "Kettle",
        "Toaster",
    ],
}

PROPOSALS = {
    "huber_felix_2017": {
        "title": "Multipartite Entanglement, Monogamy Relations, and Quantum "
        "Error-Correcting Codes",
        "authors": ["Felix Huber"],
        "year": 2017,
        "funder": "Swiss National Science Foundation",
        "program": "Postdoc.Mobility",
        "headings": [
            r"^1\. SUMMAR ?Y OF THE RESEARCH PLAN",
            r"^2\.1\. Current state of research",
            r"^2\.2\. Current state of own research",
            r"^2\.3\. Detailed research plan",
            r"^2\.4\. Schedule and milestones",
            r"^2\.5\. Reason for the choice",
            r"^2\.6\. Relevance and impact",
            r"^2\.7\. Relevance for personal career",
            r"^3\. BIBLIOGRAPHY",
        ],
    },
    "manuel_tracey_2017": {
        "title": "Cultivating Talent, Building Futures: A Bridge to Dignified Work for "
        "Haitian Youth",
        "authors": ["Tracey Manuel", "Moise Francois"],
        "year": 2017,
        "funder": "Rose B. Francois",
        "program": "Underprivileged Youths' Education",
        "headings": [
            r"^1\. Executive Summary",
            r"^2\. Organization Background",
            r"^3\. Problem Statement",
            r"^4\. Project Description",
            r"^5\. Programs and Services",
            r"^6\. Budget and Justification",
            r"^7\. Expected Outcomes and Impact",
            r"^8\. Conclusion",
        ],
    },
}

BEIJING_STATION = "Dongsi"


def _validate_source(
    path: Path,
    *,
    expected_digest: str,
    digest_algorithm: str,
    byte_range: int | None,
    max_bytes: int,
) -> None:
    size = path.stat().st_size
    if size > max_bytes or (byte_range is not None and size != byte_range):
        raise ValueError(f"Source size mismatch: {path.name}")
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, digest_algorithm).hexdigest()
    if actual != expected_digest:
        raise ValueError(f"Source checksum mismatch: {path.name}")


def fetch(
    url: str,
    path: Path,
    *,
    expected_digest: str,
    digest_algorithm: str = "sha256",
    byte_range: int | None = None,
    max_bytes: int = 64 * 1024 * 1024,
) -> Path:
    """Read only pinned, verified bytes; never trust an existing cache blindly.

    Range requests must return exactly the requested prefix. Unexpected status,
    range, length, or content fails before publishing a cache entry. Corrupt
    existing caches are left in place for inspection and must be removed to retry.
    """
    if max_bytes <= 0 or (byte_range is not None and byte_range <= 0):
        raise ValueError("Source byte limits must be positive")
    limit = min(byte_range, max_bytes) if byte_range is not None else max_bytes
    checks = {
        "expected_digest": expected_digest,
        "digest_algorithm": digest_algorithm,
        "byte_range": byte_range,
        "max_bytes": limit,
    }
    if path.exists():
        _validate_source(path, **checks)
        return path

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "oversight-timing-bench", "Accept-Encoding": "identity"},
    )
    if byte_range is not None:
        request.add_header("Range", f"bytes=0-{byte_range - 1}")
    with urllib.request.urlopen(request, timeout=60) as response:
        if byte_range is not None:
            content_range = response.headers.get("Content-Range", "")
            if response.status != 206 or not re.fullmatch(
                rf"bytes 0-{byte_range - 1}/(?:[0-9]+|\*)", content_range
            ):
                raise ValueError("Source did not honor the requested byte range")
        elif response.status != 200:
            raise ValueError(f"Unexpected source response: {response.status}")
        # The extra byte detects oversized responses without downloading the rest.
        content = response.read(limit + 1)
    if len(content) > limit:
        raise ValueError("Source exceeds the configured byte limit")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
        _validate_source(temporary, **checks)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name: str, source: dict, records: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {"source": source, **records}
    (OUT / name).write_text(
        json.dumps(payload, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("wrote", OUT / name)


def build_home() -> None:
    houses = {}
    files = []
    for house, names in REFIT_APPLIANCES.items():
        path = fetch(
            REFIT_URL.format(house=house),
            CACHE / f"refit_house{house}.head.csv",
            byte_range=REFIT_BYTES,
            expected_digest=REFIT_SHA256[house],
        )
        files.append(
            {
                "file": f"CLEAN_House{house}.csv",
                "bytes": f"0-{REFIT_BYTES - 1}",
                "sha256_of_slice": sha256(path),
            }
        )
        lines = path.read_text(encoding="ascii").splitlines()[1:-1]
        rows = [line.split(",") for line in lines]
        start, end = int(rows[0][1]), int(rows[-1][1])
        days = (end - start) / 86400
        appliances = []
        for index, name in enumerate(names, start=1):
            watts = [int(float(row[2 + index])) for row in rows]
            on = [w > 15 for w in watts]
            cycles = sum(1 for a, b in zip(on, on[1:], strict=False) if b and not a)
            appliances.append(
                {
                    "iam": index,
                    "name": name,
                    "mean_watts": round(statistics.fmean(watts), 1),
                    "peak_watts": max(watts),
                    "on_fraction": round(sum(on) / len(on), 3),
                    "cycles_per_day": round(cycles / days, 1),
                }
            )
        houses[str(house)] = {
            "start": datetime.fromtimestamp(start, UTC).isoformat(),
            "days": round(days, 2),
            "appliances": appliances,
        }

    casas = fetch(
        CASAS_URL,
        CACHE / "casas_new_labeled_data.zip",
        expected_digest=CASAS_MD5,
        digest_algorithm="md5",
    )
    per_day: dict[str, dict] = defaultdict(
        lambda: {"motion_events": 0, "door_events": 0, "temperatures": []}
    )
    with zipfile.ZipFile(casas).open("milan.txt") as handle:
        for line in io.TextIOWrapper(handle, encoding="utf-8"):
            parts = line.split()
            if len(parts) < 4:
                continue
            day, sensor, value = parts[0], parts[2], parts[3]
            if not ("2009-10-17" <= day <= "2009-11-13"):
                continue
            bucket = per_day[day]
            if sensor.startswith("M") and value == "ON":
                bucket["motion_events"] += 1
            elif sensor.startswith("D") and value in ("OPEN", "CLOSE"):
                bucket["door_events"] += 1
            elif sensor.startswith("T"):
                try:
                    bucket["temperatures"].append(float(value))
                except ValueError:
                    pass
    weeks = []
    days_sorted = sorted(per_day)
    for offset in range(0, len(days_sorted) - 6, 7):
        week = []
        for day in days_sorted[offset : offset + 7]:
            bucket = per_day[day]
            temps = bucket["temperatures"] or [float("nan")]
            week.append(
                {
                    "date": day,
                    "motion_events": bucket["motion_events"],
                    "door_events": bucket["door_events"],
                    "temperature_min_c": round(min(temps), 1),
                    "temperature_max_c": round(max(temps), 1),
                }
            )
        weeks.append(week)
    write(
        "home_appliances.json",
        {
            "datasets": [
                {
                    "title": "REFIT: Electrical Load Measurements (Cleaned)",
                    "creators": ["David Murray", "Lina Stankovic"],
                    "doi": "10.5281/zenodo.5063428",
                    "url": "https://zenodo.org/records/5063428",
                    "license": CC_BY,
                    "license_url": CC_BY_URL,
                    "citation": "Murray, D., Stankovic, L. & Stankovic, V. An electrical load "
                    "measurements dataset of United Kingdom households from a two-year "
                    "longitudinal study. Sci Data 4, 160122 (2017). "
                    "https://doi.org/10.1038/sdata.2016.122",
                    "files": files,
                    "appliance_names_from": "CLEAN_READ_ME_081116.txt, University of "
                    "Strathclyde (CC BY 4.0); makes and models omitted",
                },
                {
                    "title": "CASAS Smart Home dataset (aruba, cairo, milan, tulum) - free "
                    "living, motion, door, temperature, activity labels",
                    "creators": ["Diane Cook"],
                    "doi": "10.5281/zenodo.17180309",
                    "url": "https://zenodo.org/records/17180309",
                    "license": CC_BY,
                    "license_url": CC_BY_URL,
                    "citation": "Cook, D., Crandall, A., Thomas, B., & Krishnan, N. (2013). "
                    "CASAS: A smart home in a box. IEEE Computer, 46(7):62-69. "
                    "https://doi.org/10.1109/MC.2012.328",
                    "files": [{"file": "new_labeled_data.zip/milan.txt", "md5": CASAS_MD5}],
                },
            ],
            "modifications": (
                "REFIT: per-appliance summary statistics computed over the first 4 MiB of "
                "each house file (mean and peak watts, fraction of samples above 15 W, "
                "off-to-on transitions per day). CASAS milan: daily counts of motion ON and "
                "door events and daily min/max of temperature sensors, grouped into weeks "
                "from 2009-10-17. No raw sensor rows are redistributed."
            ),
        },
        {"houses": houses, "occupancy_weeks": weeks},
    )


def build_git() -> None:
    repo = CACHE / "requests.git"
    if not repo.exists():
        subprocess.run(
            ["git", "clone", "--quiet", "--bare", "--filter=blob:none", REQUESTS_URL, str(repo)],
            check=True,
        )

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", f"--git-dir={repo}", *args], check=True, capture_output=True, text=True
        ).stdout

    try:
        head = git("rev-parse", "--verify", f"{REQUESTS_COMMIT}^{{commit}}").strip()
    except subprocess.CalledProcessError:
        # An older cache might predate the selected commit. Fetch that object,
        # leaving its HEAD alone: the generated records must not follow HEAD.
        git("fetch", "--no-tags", "--filter=blob:none", REQUESTS_URL, REQUESTS_COMMIT)
        head = git("rev-parse", "--verify", f"{REQUESTS_COMMIT}^{{commit}}").strip()
    if head != REQUESTS_COMMIT:
        raise ValueError("Requests source commit mismatch")
    log = git("log", "--merges", "--first-parent", "--format=%H%x1f%ct%x1f%s%x1f%b%x1e", head)
    pattern = re.compile(r"^Merge pull request #(\d+) from [^/\s]+/(\S+)$")
    branches = []
    for entry in log.split("\x1e"):
        fields = entry.strip("\n").split("\x1f")
        if len(fields) != 4:
            continue
        sha, stamp, subject, body = fields
        match = pattern.match(subject)
        if not match or "dependabot" in match.group(2) or match.group(2) in ("main", "master"):
            continue
        title = next((line.strip() for line in body.splitlines() if line.strip()), "")
        if not title:
            continue
        commits = int(git("rev-list", "--count", f"{sha}^1..{sha}^2").strip())
        files = git("diff", "--no-renames", "--name-only", f"{sha}^1...{sha}^2").split()
        branches.append(
            {
                "pr": int(match.group(1)),
                "branch": match.group(2),
                "title": title[:120],
                "merged_at": datetime.fromtimestamp(int(stamp), UTC).date().isoformat(),
                "commits": commits,
                "files_changed": len(files),
                "top_level_paths": sorted({path.split("/")[0] for path in files})[:4],
            }
        )
        if len(branches) == 120:
            break
    write(
        "git_branches.json",
        {
            "datasets": [
                {
                    "title": "psf/requests git history",
                    "creators": ["Kenneth Reitz and the Requests contributors"],
                    "url": REQUESTS_URL,
                    "license": "Apache-2.0",
                    "license_url": "https://www.apache.org/licenses/LICENSE-2.0",
                    "files": [{"commit": head, "scope": "first-parent merge commits"}],
                }
            ],
            "modifications": (
                "Metadata of merged pull requests only: PR number, head branch name with the "
                "owner prefix removed, first line of the PR title (max 120 characters), merge "
                "date, commit count, changed-file count, and up to four top-level paths. "
                "Author names, emails and fork owners are omitted. Dependabot merges and "
                "branches named main or master are excluded. No source code is redistributed."
            ),
        },
        {"branches": branches},
    )


def build_proposals() -> None:
    from pypdf import PdfReader

    documents, files = {}, []
    for name, meta in PROPOSALS.items():
        url = OGRANTS_URL.format(name=name)
        path = fetch(
            url, CACHE / f"{name}.pdf", expected_digest=OGRANTS_SHA256[name], max_bytes=1024 * 1024
        )
        files.append({"file": f"proposals/{name}.pdf", "url": url, "sha256": sha256(path)})
        lines = [
            line.strip()
            for page in PdfReader(path).pages
            for line in (page.extract_text() or "").splitlines()
        ]
        starts = []
        for heading in meta["headings"]:
            regex = re.compile(heading)
            found = [i for i, line in enumerate(lines) if regex.search(line)]
            if not found:
                raise SystemExit(f"{name}: heading not found: {heading}")
            # Tables of contents precede bodies: take the last occurrence.
            starts.append(found[-1])
        if starts != sorted(starts):
            raise SystemExit(f"{name}: headings out of order")
        sections = []
        for index, start in enumerate(starts):
            end = starts[index + 1] if index + 1 < len(starts) else len(lines)
            heading = re.sub(r"\s+", " ", lines[start]).replace("SUMMAR Y", "SUMMARY")
            words = " ".join(lines[start + 1 : end]).split()
            sections.append(
                {
                    "heading": heading,
                    "words": len(words),
                    "excerpt": " ".join(words[:45]),
                }
            )
        documents[name] = {
            key: meta[key] for key in ("title", "authors", "year", "funder", "program")
        } | {"sections": sections}
    write(
        "proposal_sections.json",
        {
            "datasets": [
                {
                    "title": "Open Grants (ogrants.org) proposals",
                    "creators": [", ".join(meta["authors"]) for meta in PROPOSALS.values()],
                    "url": "https://www.ogrants.org/",
                    "repository_commit": OGRANTS_COMMIT,
                    "license": CC_BY,
                    "license_url": CC_BY_URL,
                    "license_note": "Proposal files stored in weecology/ogrants proposals/ are "
                    "CC BY 4.0 with copyright retained by the original authors "
                    "(https://www.ogrants.org/reuse).",
                    "files": files,
                }
            ],
            "modifications": (
                "Text extracted with pypdf, split at the listed section headings, "
                "whitespace normalized. Only section headings, word counts and the first 45 "
                "words of each section are kept."
            ),
        },
        {"documents": documents},
    )


def build_air_quality() -> None:
    path = fetch(BEIJING_URL, CACHE / "beijing.zip", expected_digest=BEIJING_SHA256)
    inner = zipfile.ZipFile(
        io.BytesIO(zipfile.ZipFile(path).read("PRSA2017_Data_20130301-20170228.zip"))
    )
    stations: dict[str, dict] = {}
    for member in inner.namelist():
        if not member.endswith(".csv"):
            continue
        station = member.rsplit("_", 2)[-2]
        reader = csv.DictReader(io.TextIOWrapper(inner.open(member), encoding="utf-8"))
        stations[station] = {(r["year"], r["month"], r["day"], r["hour"]): r for r in reader}

    def number(row, key):
        value = row.get(key, "NA") if row else "NA"
        return None if value in ("NA", "") else float(value)

    target = stations[BEIJING_STATION]
    keys = list(target)
    pools: dict[str, list] = {"missing": [], "implausible": [], "spike": [], "episode": []}
    for index in range(1, len(keys) - 1):
        key, row = keys[index], target[keys[index]]
        pm25, pm10 = number(row, "PM2.5"), number(row, "PM10")
        before, after = (
            number(target[keys[index - 1]], "PM2.5"),
            number(target[keys[index + 1]], "PM2.5"),
        )
        others = [
            number(data.get(key), "PM2.5")
            for name, data in stations.items()
            if name != BEIJING_STATION
        ]
        others = [value for value in others if value is not None]
        neighbor = statistics.median(others) if len(others) >= 6 else None
        record = {
            "time": "{}-{:0>2}-{:0>2}T{:0>2}:00".format(*key),
            "pm25": pm25,
            "pm10": pm10,
            "no2": number(row, "NO2"),
            "co": number(row, "CO"),
            "previous_hour_pm25": before,
            "next_hour_pm25": after,
            "neighbor_median_pm25": neighbor,
            "neighbor_stations": len(others),
        }
        if neighbor is None or before is None or after is None:
            continue
        if pm25 is None:
            if pm10 is not None:
                record["kind"] = "missing"
                pools["missing"].append(record)
        elif pm10 is not None and pm25 > 1.2 * pm10 and pm25 > 60:
            record["kind"] = "implausible"
            pools["implausible"].append(record)
        elif pm25 > 100 and pm25 > 2 * max(before, after) and neighbor < 0.5 * pm25:
            record["kind"] = "spike"
            pools["spike"].append(record)
        elif pm25 > 300 and neighbor > 0.7 * pm25 and min(before, after) > 0.6 * pm25:
            record["kind"] = "episode"
            pools["episode"].append(record)
    for name, rows in pools.items():
        step = max(1, len(rows) // 40)
        pools[name] = rows[::step][:40]
        print(name, len(rows), "->", len(pools[name]))
    write(
        "air_quality_flags.json",
        {
            "datasets": [
                {
                    "title": "Beijing Multi-Site Air Quality",
                    "creators": ["Song Chen"],
                    "doi": "10.24432/C5RK5G",
                    "url": "https://archive.ics.uci.edu/dataset/501",
                    "license": CC_BY,
                    "license_url": CC_BY_URL,
                    "citation": "Zhang, S., Guo, B., Dong, A., He, J., Xu, Z. and Chen, S.X. "
                    "(2017) Cautionary Tales on Air-Quality Improvement in Beijing. "
                    "Proceedings of the Royal Society A, 473(2205), 20170457.",
                    "files": [
                        {
                            "file": "beijing+multi+site+air+quality+data.zip",
                            "sha256": sha256(path),
                        }
                    ],
                }
            ],
            "modifications": (
                f"Hourly rows from the {BEIJING_STATION} station classified with fixed rules: "
                "missing PM2.5 (missing); PM2.5 > 1.2 x PM10 and > 60 (implausible); "
                "PM2.5 > 100, > 2x both adjacent hours and the median of the other 11 "
                "stations < 0.5x (spike); PM2.5 > 300 with neighbor median > 0.7x and both "
                "adjacent hours > 0.6x (episode). Up to 40 evenly spaced rows per class, "
                "with adjacent-hour and neighbor-median context. These benchmark rules are "
                "heuristic flags, not ground-truth errors certified by UCI or the data creators."
            ),
        },
        {"station": BEIJING_STATION, "pools": pools},
    )


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    builders = {
        "home": build_home,
        "git": build_git,
        "proposals": build_proposals,
        "air": build_air_quality,
    }
    for name in sys.argv[1:] or builders:
        builders[name]()


if __name__ == "__main__":
    main()
