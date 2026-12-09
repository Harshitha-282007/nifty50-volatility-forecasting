"""Download raw NSE / Nifty Indices data into data/raw/.

Series
------
- nifty50_ohlc.csv : Nifty 50 daily OHLC          (niftyindices.com, from 1995-11-03)
- nifty50_tri.csv  : Nifty 50 Total Returns Index (niftyindices.com, from 1999-06-30)
- india_vix.csv    : India VIX daily OHLC         (nseindia.com,     earliest available)

Files are saved exactly as the source returns them: the original column names,
values kept as strings, and no cleaning. Cleaning happens in src/data.py.
Each run updates data/raw/manifest.json with the download time, row count,
date range and SHA-256 hash of each file.

Usage:
    python -m src.download                 # all series
    python -m src.download --series vix    # one series (ohlc | tri | vix)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
MANIFEST = RAW_DIR / "manifest.json"

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "Accept-Language": "en-US,en;q=0.9",
}

NI_BASE = "https://www.niftyindices.com"
NI_PAGE = f"{NI_BASE}/reports/historical-data"
NSE_BASE = "https://www.nseindia.com"
NSE_VIX_PAGE = f"{NSE_BASE}/reports-indices-historical-vix"

SERIES = {
    "ohlc": {"file": "nifty50_ohlc.csv", "start": date(1995, 11, 3), "date_col": "HistoricalDate", "chunk_days": 365},
    "tri": {"file": "nifty50_tri.csv", "start": date(1999, 6, 30), "date_col": "Date", "chunk_days": 365},
    # Sources disagree on VIX's first date (late 2007 / 2008 / Mar 2009). The NSE API
    # returns nothing before 2010-07-19, so start early and keep whatever arrives.
    # It also returns at most 70 rows per request, so use 60-day chunks (~42 trading days).
    "vix": {"file": "india_vix.csv", "start": date(2007, 1, 1), "date_col": "EOD_TIMESTAMP", "chunk_days": 60, "row_cap": 70},
}

PAUSE_SEC = 1.5    # wait between requests to stay polite
RETRIES = 4


# ---------------------------------------------------------------- helpers
def date_chunks(start: date, end: date, days: int):
    cur = start
    while cur <= end:
        stop = min(cur + timedelta(days=days - 1), end)
        yield cur, stop
        cur = stop + timedelta(days=1)


def with_retries(fn, *args, **kwargs):
    for attempt in range(1, RETRIES + 1):
        try:
            return fn(*args, **kwargs)
        except (requests.RequestException, ValueError) as exc:
            if attempt == RETRIES:
                raise
            wait = 5 * attempt
            print(f"    retry {attempt}/{RETRIES - 1} in {wait}s ({exc.__class__.__name__}: {exc})")
            time.sleep(wait)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- sources
class NiftyIndicesClient:
    """niftyindices.com 'Historical Data' page (OHLC and TRI)."""

    ENDPOINTS = {"ohlc": "getHistoricaldatatabletoString", "tri": "getTotalReturnIndexString"}

    def __init__(self, index_name: str = "NIFTY 50"):
        self.index = index_name
        self.s = requests.Session()
        self.s.headers.update(BROWSER_HEADERS)
        self.s.get(NI_PAGE, timeout=30)  # get session cookies

    def fetch(self, kind: str, start: date, end: date) -> list[dict]:
        cinfo = (
            f"{{'name':'{self.index}','startDate':'{start:%d-%b-%Y}',"
            f"'endDate':'{end:%d-%b-%Y}','indexName':'{self.index}'}}"
        )
        r = self.s.post(
            f"{NI_BASE}/BackPage/{self.ENDPOINTS[kind]}",
            data=json.dumps({"cinfo": cinfo}),
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "X-Requested-With": "XMLHttpRequest",
                "Origin": NI_BASE,
                "Referer": NI_PAGE,
            },
            timeout=60,
        )
        r.raise_for_status()
        data = r.json()  # raises ValueError if the server sent HTML
        if isinstance(data, dict):  # some deployments wrap results as {"d": "<json string>"}
            data = data.get("d", [])
            data = json.loads(data) if isinstance(data, str) else data
        # RequestNumber is a per-request ID, not data, so drop it to keep files reproducible
        return [{k: v for k, v in row.items() if k != "RequestNumber"} for row in data or []]


class NSEClient:
    """nseindia.com historical India VIX."""

    def __init__(self):
        self.s = requests.Session()
        self.s.headers.update(BROWSER_HEADERS)
        self.s.get(NSE_VIX_PAGE, timeout=30)  # get session cookies

    def fetch_vix(self, start: date, end: date) -> list[dict]:
        r = self.s.get(
            f"{NSE_BASE}/api/historicalOR/vixhistory",
            params={"from": f"{start:%d-%m-%Y}", "to": f"{end:%d-%m-%Y}"},
            headers={"Referer": NSE_VIX_PAGE},
            timeout=60,
        )
        if r.status_code in (401, 403):  # cookies expired, so refresh them once
            self.s.get(NSE_VIX_PAGE, timeout=30)
            r = self.s.get(r.url, headers={"Referer": NSE_VIX_PAGE}, timeout=60)
        r.raise_for_status()
        return r.json().get("data", [])


# ---------------------------------------------------------------- driver
def parse_date(value: str) -> date:
    for fmt in ("%d %b %Y", "%d-%b-%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(value.strip().title(), fmt).date()
        except ValueError:
            continue
    raise ValueError(f"unrecognised date: {value!r}")


def download(series: str, end: date) -> dict:
    spec = SERIES[series]
    if series == "vix":
        client = NSEClient()
        fetch = client.fetch_vix
    else:
        client = NiftyIndicesClient()
        fetch = lambda a, b: client.fetch(series, a, b)  # noqa: E731

    rows: list[dict] = []
    for a, b in date_chunks(spec["start"], end, spec["chunk_days"]):
        chunk = with_retries(fetch, a, b)
        if "row_cap" in spec and len(chunk) >= spec["row_cap"]:
            raise RuntimeError(f"{series}: {a}->{b} hit the {spec['row_cap']}-row cap; reduce chunk_days")
        print(f"  {series}: {a} -> {b}: {len(chunk)} rows")
        rows.extend(chunk)
        time.sleep(PAUSE_SEC)

    if not rows:
        raise RuntimeError(f"{series}: no data returned")

    # Remove duplicates where chunks overlap, then sort by date (oldest first)
    dcol = spec["date_col"]
    seen, unique = set(), []
    for row in rows:
        if row[dcol] not in seen:
            seen.add(row[dcol])
            unique.append(row)
    unique.sort(key=lambda r: parse_date(r[dcol]))

    fields = list(dict.fromkeys(k for row in unique for k in row))
    path = RAW_DIR / spec["file"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(unique)

    first, last = parse_date(unique[0][dcol]), parse_date(unique[-1][dcol])
    print(f"  -> {path.name}: {len(unique)} rows, {first} to {last}")
    return {
        "file": spec["file"],
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "requested_start": spec["start"].isoformat(),
        "requested_end": end.isoformat(),
        "first_date": first.isoformat(),
        "last_date": last.isoformat(),
        "rows": len(unique),
        "sha256": sha256(path),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--series", choices=list(SERIES), nargs="*", default=list(SERIES))
    p.add_argument("--end", type=date.fromisoformat, default=date.today(), help="YYYY-MM-DD (default: today)")
    args = p.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    for s in args.series:
        print(f"[{s}]")
        manifest[s] = download(s, args.end)
        MANIFEST.write_text(json.dumps(manifest, indent=2))
    print(f"manifest written to {MANIFEST}")


if __name__ == "__main__":
    main()
