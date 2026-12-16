"""Daily prices for every NSE stock: NSE's own end-of-day files for the live list,
Yahoo for long backtest history (cached so the backtest can re-run offline)."""

from __future__ import annotations

import datetime as dt
import io
import pickle
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from curl_cffi import requests

UNIVERSE_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
BHAVCOPY_URL = "https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{:%Y%m%d}_F_0000.csv.zip"
NSE_HOME = "https://www.nseindia.com/"
BOARD_MEETINGS_URL = ("https://www.nseindia.com/api/corporate-board-meetings?index=equities"
                      "&from_date={:%d-%m-%Y}&to_date={:%d-%m-%Y}")
REFUSED_WAITS = (10, 30, 60, 90)     # seconds before each retry of a refused file, each on a new connection
SERIES = ("EQ", "BE", "BZ")          # the main board; SME and debt series are left out
COMMON_RATIOS = (1 / 100, 1 / 50, 1 / 25, 1 / 20, 1 / 10, 1 / 6, 1 / 5, 1 / 4, 1 / 3, 2 / 5, 1 / 2, 2 / 3,
                 2, 5, 10)           # splits, bonuses (1:1 -> 1/2, 2:1 -> 1/3, 3:2 -> 2/5) and consolidations
DATA_DIR = Path(__file__).parent / "data"
CACHE = DATA_DIR / "bars.pkl"


def load_universe() -> list[str]:
    """Every symbol NSE lists today, all series."""
    r = requests.get(UNIVERSE_URL, impersonate="chrome", timeout=30)
    r.raise_for_status()
    df = pd.read_csv(io.BytesIO(r.content))
    return sorted(df["SYMBOL"].astype(str).str.strip().unique())


def download(symbols: list[str], period: str = "4y", chunk: int = 100,
             min_rows: int = 120) -> dict[str, pd.DataFrame]:
    """Split- and dividend-adjusted daily OHLCV, keyed by NSE symbol."""
    bars: dict[str, pd.DataFrame] = {}
    for n in range(0, len(symbols), chunk):
        batch = symbols[n:n + chunk]
        raw = yf.download(
            [f"{s}.NS" for s in batch], period=period, interval="1d",
            auto_adjust=True, group_by="ticker", threads=True, progress=False,
        )
        for s in batch:
            try:
                df = raw[f"{s}.NS"].dropna(subset=["Open", "High", "Low", "Close"])
            except KeyError:
                continue
            df = df[(df["Volume"] > 0) & (df["Low"] > 0)]
            if len(df) >= min_rows:
                bars[s] = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        print(f"  {min(n + chunk, len(symbols))}/{len(symbols)} symbols, {len(bars)} usable")
    return bars


def nse_session() -> requests.Session:
    """A new connection to NSE, carrying the cookies its home page sets."""
    session = requests.Session(impersonate="chrome")
    try:
        session.get(NSE_HOME, timeout=20)
    except Exception:
        pass                          # the files are usually served without the cookies too
    return session


def board_meetings(since: dt.date, until: dt.date) -> dict[str, set[dt.date]] | None:
    """Every NSE company's board meetings dated `since`..`until` -- results, fund raising,
    dividends and the rest -- from NSE's bulk list (one call for every company), as symbol ->
    dates. None if NSE refuses after the retries -- the full REFUSED_WAITS, as for the price
    files: with only the first two (10s, 30s) NSE's refusal lasted out the retries on 24-25 Nov
    and 14-16 Dec, and the day's drops went out unchecked."""
    session = nse_session()
    for wait in (*REFUSED_WAITS, None):
        try:
            r = session.get(BOARD_MEETINGS_URL.format(since, until), timeout=60)
            r.raise_for_status()
            rows = r.json()
            break
        except Exception as exc:
            if wait is None:
                print(f"  board meetings unavailable ({exc})")
                return None
            time.sleep(wait)
            session = nse_session()
    out: dict[str, set[dt.date]] = {}
    for row in rows:
        try:
            out.setdefault(str(row["bm_symbol"]), set()).add(dt.datetime.strptime(row["bm_date"], "%d-%b-%Y").date())
        except (KeyError, TypeError, ValueError):
            continue
    return out


def trading_days(since: dt.date, until: dt.date) -> set[dt.date] | None:
    """The weekdays NSE traded from `since` to `until`, read from Yahoo's Nifty 50 bars, so
    nse_bars never asks for a holiday's file. NSE answers a refused request with 403 even for
    a file that does not exist: on 12 Nov the holiday 10 Nov was refused five times and failed
    the whole fetch. None when Yahoo can't say (nse_bars then walks every weekday, as before)."""
    try:
        idx = yf.download("^NSEI", start=since, end=until + dt.timedelta(days=1), interval="1d",
                          auto_adjust=False, progress=False)
        close = idx["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        days = {d.date() for d in close.dropna().index if d.weekday() < 5}
    except Exception:
        return None
    return days or None


def bhavcopy(day: dt.date, session: requests.Session,
             waits: tuple[int, ...] = REFUSED_WAITS) -> tuple[pd.DataFrame | None, requests.Session]:
    """NSE's end-of-day file for one session, or None when there is none (a holiday, or not
    published yet -- NSE puts it out in the evening). Also returns the session that worked,
    for the next file.

    NSE refuses Google's servers on about half of form's mornings: 8 of 16 runs, 21 Oct -
    12 Nov, fell back to Yahoo, which at 08:45 lacks the previous session (on 12 Nov it had
    prices only to 9 Nov, so the first gauge-ON morning was WATCH ONLY). The old retry asked
    three times in 15 seconds on the same connection, and every refused morning was refused
    all three times. So a refused file is retried over about three minutes, each time on a
    new connection with fresh cookies -- a new connection can leave from a different Google
    address. NSE has also refused a whole morning (21 Oct, 10:00 and 14:00), which no retry
    fixes; then form still falls back to Yahoo and marks the prices late. `waits=()` asks once."""
    for wait in (*waits, None):
        try:
            r = session.get(BHAVCOPY_URL.format(day), timeout=30)
            if r.status_code == 404:
                return None, session
            r.raise_for_status()
            break
        except Exception as exc:
            if wait is None:
                raise
            print(f"  NSE refused {day:%d %b} ({exc}); retrying in {wait}s on a new connection")
            time.sleep(wait)
            session = nse_session()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        df = pd.read_csv(z.open(z.namelist()[0]))
    df = df[df.SctySrs.isin(SERIES)].drop_duplicates("TckrSymb")
    return pd.DataFrame({"symbol": df.TckrSymb, "Open": df.OpnPric, "High": df.HghPric, "Low": df.LwPric,
                         "Close": df.ClsPric, "Volume": df.TtlTradgVol,
                         "date": pd.Timestamp(day)}), session


def split_ratio(gap: float) -> float:
    """A split or bonus from the opening gap: NSE's files carry raw prices (the previous close is
    NOT adjusted), but price bands stop any stock opening 30% away from its last close without a
    corporate action. The gap is snapped to the nearest common ratio (10:1 split -> 0.1, 1:1 bonus
    -> 0.5, 3:2 bonus -> 0.4, ...), or used as it is when none is close."""
    if 0.7 <= gap <= 1.45:
        return 1.0
    nearest = min(COMMON_RATIOS, key=lambda r: abs(np.log(gap / r)))
    return nearest if abs(np.log(gap / nearest)) < 0.12 else gap


def nse_bars(symbols: list[str], sessions: int, until: dt.date) -> dict[str, pd.DataFrame]:
    """The last `sessions` sessions up to `until`, straight from NSE's end-of-day files,
    adjusted for splits and bonuses (see split_ratio) the way Yahoo adjusts them."""
    since = until - dt.timedelta(days=sessions * 2 + 20)
    known = trading_days(since, until)
    newest = max(known) if known else None
    session, days, day = nse_session(), [], until
    while len(days) < sessions and day > since:
        if day.weekday() < 5 and not (known and day < newest and day not in known):    # skip holidays
            # After the index's newest bar a day is unknown: a holiday, or not published yet.
            # Ask once and move on if refused; a missing traded day then shows up as late prices.
            unsure = known is not None and day > newest
            try:
                b, session = bhavcopy(day, session, waits=() if unsure else REFUSED_WAITS)
            except Exception:
                if not unsure:
                    raise
                b = None
            if b is not None:
                days.append(b)
        day -= dt.timedelta(days=1)
    if not days:
        return {}
    wanted = set(symbols)
    panel = pd.concat(days)
    bars = {}
    for sym, df in panel[panel.symbol.isin(wanted)].groupby("symbol"):
        df = df.set_index("date").sort_index()
        df = df[(df.Volume > 0) & (df.Low > 0)]
        ratio = (df.Open / df.Close.shift()).fillna(1.0).map(split_ratio)
        scale = ratio[::-1].cumprod()[::-1].shift(-1, fill_value=1.0)   # product of every later ratio
        out = df[["Open", "High", "Low", "Close"]].mul(scale, axis=0)
        out["Volume"] = df.Volume / scale
        out.index.name = "Date"
        bars[sym] = out
    print(f"  NSE files: {len(days)} sessions, {panel.date.min():%d %b} to {panel.date.max():%d %b}, {len(bars)} stocks")
    return bars


def dividend_adjusted(bars: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """The same bars with every price before an ex-dividend date scaled by 1 - dividend /
    previous close, the way Yahoo adjusts them. NSE's files are not adjusted for dividends,
    so an ex-date drop reads as a pullback: on 12 Nov SANOFI's ~Rs 75 dividend turned a 2.8%
    pullback into 4.9% and made it READY, while form was tested on Yahoo's adjusted prices.
    Dividends come from Yahoo; a stock with none, or that Yahoo lacks, is returned as it is.
    Volume is left alone, as Yahoo leaves it."""
    if not bars:
        return {}
    start = min(df.index[0] for df in bars.values()).date()
    raw = yf.download([f"{s}.NS" for s in bars], start=start, interval="1d", actions=True,
                      auto_adjust=False, group_by="ticker", threads=True, progress=False)
    out = {}
    for s, df in bars.items():
        try:
            frame = raw[f"{s}.NS"] if isinstance(raw.columns, pd.MultiIndex) else raw
            paid = frame["Dividends"].dropna()
        except KeyError:
            out[s] = df
            continue
        factor = pd.Series(1.0, index=df.index)
        for ex, amount in paid[paid > 0].items():
            before = df.index < pd.Timestamp(ex).tz_localize(None).normalize()
            if before.any() and not before.all():
                prev = df.Close[before].iloc[-1]
                if prev > amount:
                    factor[before] *= 1 - amount / prev
        out[s] = df.assign(**{k: df[k] * factor for k in ("Open", "High", "Low", "Close")})
    return out


def load_bars(refresh: bool = False) -> dict[str, pd.DataFrame]:
    if CACHE.exists() and not refresh:
        with CACHE.open("rb") as f:
            return pickle.load(f)
    print("Downloading the NSE universe...")
    bars = download(load_universe())
    DATA_DIR.mkdir(exist_ok=True)
    with CACHE.open("wb") as f:
        pickle.dump(bars, f)
    return bars
