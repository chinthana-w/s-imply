"""Download public ISCAS85, ISCAS89, and ITC99 .bench files.

ISCAS files come from the Apache-2.0 ISPRAS mirror.
ITC99 files come from the EUPL-1.2 Politecnico di Torino I99T release.
Named/sequential netlists are converted to numeric full-scan BENCH so the
S-Imply parser can read them. Downloaded files stay under gitignored data/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.normalize_itc99_benches import normalize

ISCAS85 = [
    "c17",
    "c432",
    "c499",
    "c880",
    "c1355",
    "c1908",
    "c2670",
    "c3540",
    "c5315",
    "c6288",
    "c7552",
]
ISCAS89 = [
    "s27",
    "s298",
    "s344",
    "s349",
    "s382",
    "s386",
    "s400",
    "s444",
    "s510",
    "s526",
    "s641",
    "s713",
    "s820",
    "s832",
    "s953",
    "s1196",
    "s1238",
    "s1423",
    "s1488",
    "s1494",
    "s5378",
    "s9234",
    "s13207",
    "s15850",
    "s35932",
    "s38417",
    "s38584",
]
ITC99 = [
    "b01",
    "b02",
    "b03",
    "b04",
    "b05",
    "b06",
    "b07",
    "b08",
    "b09",
    "b10",
    "b11",
    "b12",
    "b13",
    "b14",
    "b15",
    "b17",
    "b18",
    "b19",
    "b20",
    "b21",
    "b22",
]

ISCAS85_URL = (
    "https://raw.githubusercontent.com/ispras/hdl-benchmarks/master/iscas85/bench/{name}.bench"
)
ISCAS89_URL = (
    "https://raw.githubusercontent.com/ispras/hdl-benchmarks/master/iscas89/bench/{name}.bench"
)
ITC99_URL = (
    "https://raw.githubusercontent.com/cad-polito-it/I99T/master/i99t/{name}/{name}_C.bench"
)
ITC99_FALLBACK = (
    "https://raw.githubusercontent.com/cad-polito-it/I99T/master/i99t/{name}/{name}_opt_C.bench"
)


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as response:
        dest.write_bytes(response.read())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _try_download(urls: list[str], dest: Path) -> str:
    last_error = None
    for url in urls:
        try:
            _download(url, dest)
            return url
        except Exception as exc:  # noqa: BLE001 - download fallback needs the last error
            last_error = exc
    raise RuntimeError(f"failed to download {dest.name}: {last_error}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/bench")
    parser.add_argument("--manifest", default="docs/benchmark_checksums.json")
    args = parser.parse_args()
    root = Path(args.root)
    raw = root / "_raw"
    records = []

    for name in ISCAS85:
        dest = root / "ISCAS85" / f"{name}.bench"
        url = ISCAS85_URL.format(name=name)
        if name == "c17" and dest.exists():
            records.append(
                {
                    "suite": "ISCAS85",
                    "name": name,
                    "path": str(dest),
                    "source": "repo",
                    "sha256": _sha256(dest),
                }
            )
            continue
        _download(url, dest)
        records.append(
            {
                "suite": "ISCAS85",
                "name": name,
                "path": str(dest),
                "source": url,
                "sha256": _sha256(dest),
            }
        )
        print(f"ISCAS85 {name}", flush=True)

    for name in ISCAS89:
        raw_path = raw / "iscas89" / f"{name}.bench"
        dest = root / "iscas89" / f"{name}.bench"
        url = ISCAS89_URL.format(name=name)
        try:
            _download(url, raw_path)
        except Exception:
            alt = ISCAS89_URL.format(name=f"{name}.1")
            _download(alt, raw_path)
            url = alt
        normalize(raw_path, dest)
        records.append(
            {
                "suite": "ISCAS89",
                "name": name,
                "path": str(dest),
                "source": url,
                "converted": "numeric full-scan",
                "sha256": _sha256(dest),
            }
        )
        print(f"ISCAS89 {name}", flush=True)

    for name in ITC99:
        raw_path = raw / "itc99" / f"{name}_C.bench"
        dest = root / "ITC99" / f"{name}.bench"
        url = _try_download(
            [ITC99_URL.format(name=name), ITC99_FALLBACK.format(name=name)],
            raw_path,
        )
        normalize(raw_path, dest)
        records.append(
            {
                "suite": "ITC99",
                "name": name,
                "path": str(dest),
                "source": url,
                "converted": "numeric combinational (_C)",
                "sha256": _sha256(dest),
            }
        )
        print(f"ITC99 {name}", flush=True)

    manifest = {
        "license_notes": {
            "ISCAS85": "Academic benchmark; mirror Apache-2.0 (ispras/hdl-benchmarks)",
            "ISCAS89": "Academic benchmark; mirror Apache-2.0 (ispras/hdl-benchmarks)",
            "ITC99": "EUPL-1.2 (cad-polito-it/I99T)",
        },
        "files": records,
    }
    Path(args.manifest).write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {args.manifest} ({len(records)} files)")


if __name__ == "__main__":
    main()
