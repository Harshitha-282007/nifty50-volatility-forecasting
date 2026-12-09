# Raw data (do not modify)

These are untouched files downloaded by `python -m src.download`. Never edit them in place. All cleaning happens in `notebooks/01_data_audit.ipynb`, which writes its output to `data/processed/`.
`manifest.json` records the exact download time, row count, date range and SHA-256 hash of each file. If you re-download, check those hashes against the old ones and log the change in `LOG.md`.

| File | Series | Source / endpoint | Downloaded | Rows | Date range |
|------|--------|-------------------|------------|------|------------|
| nifty50_ohlc.csv | Nifty 50 daily OHLC | niftyindices.com `BackPage/getHistoricaldatatabletoString` | 2026-12-07 | 7733 | 1995-11-03 to 2026-12-04 |
| nifty50_tri.csv | Nifty 50 Total Returns Index (+ Net TRI) | niftyindices.com `BackPage/getTotalReturnIndexString` | 2026-12-07 | 6824 | 1999-06-30 to 2026-12-04 |
| india_vix.csv | India VIX daily OHLC | nseindia.com `api/historicalOR/vixhistory` | 2026-12-07 | 4063 | 2010-07-19 to 2026-12-04 |

## Known issues (handled in notebooks/01_data_audit.ipynb, not here)
- **nifty50_ohlc.csv**: the 1996-10-30 row has OPEN/HIGH/LOW = `-` (only CLOSE is present). The `Index Name` column is empty; the index name is in the `INDEX_NAME` column instead.
- **nifty50_tri.csv**: `NTR_Value` (Net Total Return) is `-` for the first 129 rows (from 1999 until NTR begins).
- **india_vix.csv**: the NSE API returns nothing before **2010-07-19**, although VIX launched in 2008. Pre-2010 VIX would need another source (e.g. the CSV download on NSE's website, if it offers one). The API also caps responses at 70 rows, so the downloader requests 60-day chunks.
- Date formats differ between files: `03 Nov 1995` (OHLC, TRI) and `19-JUL-2010` (VIX).
