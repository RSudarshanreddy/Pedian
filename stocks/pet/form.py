"""Movers in form, entered on a healthy pullback. The rules are in README.md; change them there first.

Scans every NSE stock using only its last 25 sessions:
  find the active leg -> judge its form -> keep the persistent movers
  -> READY: those in a healthy 4-7% pullback (up to 10 names, best leg first).

SINCE 2026-10-28 (README, "October 28"): READY only, behind the market gauge, with
its exit plan in the message -- sell at the leg's peak (GTT), sell on a close
below halfway, and sell by 10 sessions at the latest. Tested with rules fixed
first, Dec-Sep, entry the day a stock first turns READY:
    gauge ON   260 trades  +1.21% a trade  67% won  5.6 sessions held  every split positive
    gauge OFF   94 trades  -0.73%          47% won
Live 9-28 Oct, all on gauge-OFF days, READY lost 3.7% a trade on this plan.
The gauge is the share of every stock in momentum.py's price/liquidity range above
its 50-day average, read from the latest momentum run; below 50% READY is WATCH ONLY.
WATCH (now momentum.py's job) and MOMENTUM DIPS (built on the retired Expected_Move
top 20; 8% of its live picks made money) were removed. It shares no trades with
swings.py, which buys deeper (12%+) dips.

    python form.py        # downloads ~3 months for every NSE stock (a few minutes)

Prices come from NSE's own end-of-day files (data.nse_bars), out the same evening.
Yahoo was a day or two late -- on 9 Oct it still lacked 8 Oct, which changed 7 of
the 10 names -- so it is only the fallback, and the message then says so.

Deployed as the `form` Cloud Run service, called at 19:00 IST on weekdays (since
2026-11-12; 08:45 from 2026-10-28, and 10:00 and 14:00 before that), on that day's
close from NSE's evening files, so the list is in hand well before the next
morning's 9:00-9:08 pre-open order window: READY names bought at the opening price
did 0.26-0.40 a trade better than at any later time (ICICI 5-minute bars, all four
halves). The owner's call: the 08:45 list was the same close, delivered in a rush,
and NSE refused the 08:45 download on 8 of 16 mornings. It sends the list to the
same Telegram chat as the momentum scanner.
A bar for today is never used before the close -- the list is always judged on
complete sessions, as in the test -- and the message names the close it is on.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import urllib.request
from typing import Any

import numpy as np
import pandas as pd

import data

WINDOW = 25
SESSIONS = WINDOW + 5                 # fetched from NSE, so a stock missing a few days still fills the window
# 100 -> 300 on 2026-10-29 (owner's decision, after a test with rules fixed first;
# research/README.md, sector_wide.py): gauge-ON, Dec-Sep, READY names priced
# 100-300 made -0.19% a trade against +1.37% above 300, worse on all four halves.
MIN_PRICE = 300.0
MIN_TRADED_CR = 10.0
MAX_SHOWN = 30
LIST_SIZE = 10
PROJECT = "sudarshan-442212"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
CLOSE_DONE = dt.time(15, 45)         # after this a bar for today is a complete session
GAUGE_MIN = 50.0                     # market gauge: below this READY is WATCH ONLY
HOLD_SESSIONS = 10                   # the plan's latest exit
GAUGE_MAX_AGE_DAYS = 4               # an older stored gauge counts as unavailable (a weekend is 3)
BQ_TABLE = f"{PROJECT}.data_options.form_signals"
BQ_SCHEMA = (("run_date", "DATE"), ("run_timestamp", "TIMESTAMP"), ("prices_to", "DATE"), ("status", "STRING"),
             ("position", "INTEGER"), ("symbol", "STRING"), ("price", "FLOAT"), ("leg_pct", "FLOAT"),
             ("leg_days", "INTEGER"), ("up_days_pct", "FLOAT"), ("pullback_pct", "FLOAT"), ("target", "FLOAT"),
             ("exit_below", "FLOAT"), ("momentum_rank", "INTEGER"), ("day_change_pct", "FLOAT"),
             ("slot", "STRING"), ("source", "STRING"), ("day1", "BOOL"), ("gauge_pct", "FLOAT"),
             ("listed_days", "INTEGER"))
# DROPS, a paper test riding on this run (owner, 2026-11-16; see drops() below).
DROP_BAND = (-10.0, -7.0)            # the day's fall, %: more than 7, less than 10
DROP_MAX_VOLX = 3.0                  # the day's volume under 3x its prior 20-day average
DROP_MIN_PRICE = 250.0               # the scanners' universe: previous close > 250, >= MIN_TRADED_CR
DROP_TARGET = 0.03                   # paper GTT at +3% ...
DROP_DAYS = 5                        # ... on any of the next 5 sessions, else sell at the 5th close
DROP_COST = 0.25                     # round trip, % -- as in the test
DROP_TABLE = f"{PROJECT}.data_options.drop_signals"
DROP_COLUMNS = ["close", "change_pct", "vol_x", "prev_session"]   # so a day with no drops still has them
DROP_SCHEMA = (("run_date", "DATE"), ("run_timestamp", "TIMESTAMP"), ("prices_to", "DATE"), ("symbol", "STRING"),
               ("close", "FLOAT"), ("change_pct", "FLOAT"), ("vol_x", "FLOAT"), ("event_checked", "BOOL"),
               ("target", "FLOAT"), ("sell_by", "DATE"), ("source", "STRING"))
# NSE's board-meeting list, kept from every run that gets it, so a run NSE refuses can still
# check (owner, 17 Dec 2026, from the 16 Dec review: refused on 5 of the first 13 drop days).
MEETINGS_TABLE = f"{PROJECT}.data_options.board_meetings"
MEETINGS_SCHEMA = (("symbol", "STRING"), ("meeting_date", "DATE"), ("fetched_on", "DATE"), ("fetched_at", "TIMESTAMP"))
MEETINGS_AHEAD = 45                  # days of announced meetings each fetch keeps
MEETINGS_FRESH = 2                   # weekdays: companies must announce a board meeting at least two working
                                     # days ahead (SEBI LODR reg. 29), so a list this recent holds the day's
                                     # meetings even if it was fetched before some of them were announced


def analyse(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray) -> dict:
    """The leg, its form and the pullback since its peak, from one WINDOW of sessions (oldest first)."""
    p = int(np.argmax(c))
    if p == 0:
        return {"form": "noise"}
    s = int(np.argmin(c[:p + 1]))
    size = c[p] / c[s] - 1
    length = p - s
    m = {"start": c[s], "peak": c[p], "halfway": c[s] + (c[p] - c[s]) / 2, "size": size, "length": length}
    if size <= 0 or length == 0:
        return {**m, "form": "noise"}

    r = c[s + 1:p + 1] / c[s:p] - 1
    total = np.log(c[p] / c[s])
    m["persistence"] = float(np.mean(r > 0))
    m["biggest_day"] = float(np.max(np.log1p(r)) / total)
    m["gap_share"] = float(np.sum(np.maximum(0.0, np.log(o[s + 1:p + 1] / c[s:p]))) / total)
    leg = c[s:p + 1]
    m["inner_dip"] = float(np.min(leg / np.maximum.accumulate(leg)) - 1)
    m["volume"] = float(np.mean(v[s + 1:p + 1]) / np.mean(v)) if np.mean(v) > 0 else np.nan
    mid = s + length // 2
    m["acceleration"] = float((c[p] / c[mid] - 1) - (c[mid] / c[s] - 1)) if length >= 2 else np.nan

    pb_days = len(c) - 1 - p
    m["pullback"] = c[-1] / c[p] - 1
    m["pullback_days"] = pb_days
    if pb_days:
        m["pullback_worst_day"] = float(np.min(c[p + 1:] / c[p:-1] - 1))
        leg_vol = np.mean(v[s + 1:p + 1])
        m["pullback_volume"] = float(np.mean(v[p + 1:]) / leg_vol) if leg_vol > 0 else np.nan
        m["below_halfway"] = bool(np.any(c[p + 1:] <= m["halfway"]))
    else:
        m.update(pullback_worst_day=0.0, pullback_volume=np.nan, below_halfway=False)

    if size < 0.10:
        form = "noise"
    elif length < 5 or m["biggest_day"] >= 0.5 or m["gap_share"] >= 0.5:
        form = "burst"
    elif m["pullback"] < -0.12 or pb_days > 10 or m["below_halfway"]:
        form = "exhausted"
    elif size < 0.15:
        form = "emerging"
    elif (m["persistence"] >= 0.55 and m["biggest_day"] < 0.4 and m["gap_share"] < 0.4
          and m["inner_dip"] > -0.10 and m["volume"] >= 1.0):
        form = "persistent"
    else:
        form = "burst"
    m["form"] = form
    m["healthy_pullback"] = healthy_pullback(m)
    m["candidate"] = form == "persistent" and m["healthy_pullback"]
    m["score"] = size * m["persistence"]
    return m


def healthy_pullback(m: dict) -> bool:
    return (-0.07 <= m["pullback"] <= -0.04 and 1 <= m["pullback_days"] <= 5
            and m["pullback_worst_day"] > -0.05 and m["pullback_volume"] < 1.0 and not m["below_halfway"])


def in_universe(c: np.ndarray, v: np.ndarray) -> bool:
    return c[-1] >= MIN_PRICE and np.mean(c[-20:] * v[-20:]) / 1e7 >= MIN_TRADED_CR


def scan(bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Every stock's form as of its latest bar."""
    latest = max(df.index[-1] for df in bars.values())
    rows = {}
    for sym, df in bars.items():
        if len(df) < WINDOW or df.index[-1] < latest - pd.Timedelta(days=4):
            continue
        w = df.iloc[-WINDOW:]
        o, h, l, c, v = (w[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
        if not in_universe(c, v):
            continue
        rows[sym] = {"date": w.index[-1].date(), "price": c[-1], **analyse(o, h, l, c, v)}
    return pd.DataFrame(rows).T


def rejudge_for_dividends(bars: dict[str, pd.DataFrame], t: pd.DataFrame) -> pd.DataFrame:
    """The persistent stocks judged again on dividend-adjusted prices (data.dividend_adjusted).
    NSE's files are raw, so a dividend inside the window reads as part of the pullback -- on
    12 Nov SANOFI was READY on a 4.9% "pullback" that was 2.8% after its ~Rs 75 dividend --
    while form was tested on Yahoo's adjusted prices. Only persistent stocks can be READY,
    so only they are re-judged. If Yahoo can't say, the unadjusted judgement stands."""
    if t.empty or "form" not in t:
        return t
    syms = [s for s in t.index[t.form.eq("persistent")] if s in bars]
    try:
        again = scan(data.dividend_adjusted({s: bars[s] for s in syms}))
    except Exception as exc:
        print(f"dividend check unavailable ({exc}); judged on unadjusted NSE prices")
        return t
    if again.empty:
        return t
    was, now = t.candidate.eq(True), again.candidate.eq(True)
    flips = [f"{s} {'READY -> not' if was.get(s) else 'not -> READY'}" for s in again.index if was.get(s) != now[s]]
    print("after dividends: " + (", ".join(flips) if flips else "no change"))
    return pd.concat([t.drop(index=again.index), again])


def shortlist(t: pd.DataFrame, days: dict[str, int] | None = None, n: int = LIST_SIZE) -> pd.DataFrame:
    """READY names, best leg (size x persistence) first, with how many run days in a
    row each has been READY (None when the history could not be read)."""
    if t.empty:
        return t
    ready = t[t.candidate.eq(True)].sort_values("score", ascending=False).assign(status="READY").head(n)
    ready["listed_days"] = [None if days is None else days.get(sym) for sym in ready.index]
    return ready


def listed_days(symbols: list[str], today: dt.date) -> dict[str, int]:
    """How many run days in a row each READY name has been READY, today included
    (1 = new today), over the run days in form_signals. Shown and stored; NOT a BUY
    gate: tested 2026-10-28 with rules fixed first, buying on a name's first READY day
    was no better than on later days (+0.02 difference, mixed across halves).
    Raises if the history cannot be read."""
    from google.cloud import bigquery
    rows = list(bigquery.Client(project=PROJECT).query(f"""
        WITH cal AS (SELECT DISTINCT run_date AS d FROM `{BQ_TABLE}`
                     WHERE run_date < @today ORDER BY d DESC LIMIT 40)
        SELECT 'cal' AS k, '' AS symbol, d FROM cal
        UNION DISTINCT
        SELECT 'on', symbol, run_date FROM `{BQ_TABLE}`
          WHERE run_date IN (SELECT d FROM cal) AND status = 'READY'""",
        job_config=bigquery.QueryJobConfig(query_parameters=[
            bigquery.ScalarQueryParameter("today", "DATE", today)])).result())
    days = sorted((r.d for r in rows if r.k == "cal"), reverse=True)
    seen = {(r.symbol, r.d) for r in rows if r.k == "on"}
    out: dict[str, int] = {}
    for sym in symbols:
        k = 1
        for d in days:
            if (sym, d) not in seen:
                break
            k += 1
        out[sym] = k
    return out


def digest(s: pd.DataFrame, prices_to: dt.date) -> str:
    """Plain text: Telegram's Markdown parser chokes on stray underscores in data."""
    lines = [f"form.py -- {dt.datetime.now(IST):%d %b %Y} (prices to {prices_to:%d %b})", ""]
    for status, title in (("READY", "READY -- in a healthy 4-7% pullback"),):
        rows = s[s.status == status]
        if not len(rows):
            continue
        lines.append(f"{title}:")
        for sym, r in rows.iterrows():
            head = f"{sym} {r.price:,.1f} | leg +{r['size'] * 100:.0f}% in {int(r.length)}d"
            if status == "READY":
                lines.append(f"{head} | {r.pullback * 100:+.1f}% from peak | target {r.peak:,.1f} | "
                             f"exit below {r.halfway:,.1f}")
            else:
                lines.append(f"{head} | buy zone {r.peak * 0.93:,.1f}-{r.peak * 0.96:,.1f}")
        lines.append("")
    if not len(s):
        lines.append("No persistent movers today.")
    lines.append("Check live prices in Kite before acting.")
    return "\n".join(lines)


def universe() -> list[str]:
    """NSE's equity list; NSE often refuses cloud servers, so fall back to the
    copy the momentum scanner keeps in BigQuery."""
    try:
        return data.load_universe()
    except Exception:
        from google.cloud import bigquery
        rows = bigquery.Client(project=PROJECT).query(
            f"SELECT Ticker FROM `{PROJECT}.data_options.nse_ticker_cache`").result()
        return sorted({r.Ticker.removesuffix(".NS") for r in rows})


def complete_sessions_only(bars: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    now = dt.datetime.now(IST)
    if now.time() >= CLOSE_DONE:
        return bars
    return {s: df[df.index.date < now.date()] for s, df in bars.items()}


def prices() -> tuple[dict[str, pd.DataFrame], str]:
    """Every stock's recent sessions, from NSE's end-of-day files; Yahoo only if NSE can't be reached."""
    symbols = universe()
    try:
        bars = data.nse_bars(symbols, SESSIONS, dt.datetime.now(IST).date())
        source = "nse"
    except Exception as exc:
        print(f"NSE files unavailable ({exc}); falling back to Yahoo")
        bars = {}
    if len({d for df in bars.values() for d in df.index}) < WINDOW:
        bars, source = data.download(symbols, period="3mo", min_rows=WINDOW), "yahoo"
    bars = complete_sessions_only(bars)
    return {s: df for s, df in bars.items() if len(df) >= WINDOW}, source


def send_telegram(text: str) -> None:
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("Telegram skipped: TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set.")
        return
    req = urllib.request.Request(f"https://api.telegram.org/bot{token}/sendMessage",
                                 data=json.dumps({"chat_id": chat, "text": text}).encode(),
                                 headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=15).read()


def last_session(bars: dict[str, pd.DataFrame]) -> pd.Timestamp:
    """The latest session MOST stocks have. Yahoo publishes some stocks a day or two ahead
    of the rest, so the newest date of any single stock would make the rest look stale."""
    return pd.Series([df.index[-1] for df in bars.values()]).mode().iloc[0]


def market_gauge() -> tuple[float, dt.date] | None:
    """The market gauge from the latest momentum run: the share of every stock in its
    price/liquidity range above its own 50-day average. form's own bars are 30 sessions,
    too short for a 50-day average, so it reads the value momentum.py stores. At the
    19:00 run that is the same day's 09:30 reading; the message says which day."""
    from google.cloud import bigquery
    rows = list(bigquery.Client(project=PROJECT).query(f"""
        SELECT Market_Breadth_Pct AS pct, Run_Date AS day FROM `{PROJECT}.data_options.momentum`
        WHERE Market_Breadth_Pct IS NOT NULL ORDER BY Run_Timestamp DESC LIMIT 1""").result())
    return (float(rows[0].pct), rows[0].day) if rows else None


def gauge_5_back() -> float | None:
    """The gauge 5 sessions before momentum's latest bar (the day's highest reading, as
    the evening routine reads it), for the direction DROPS needs on a WATCH day. None
    when momentum has not stored 6 sessions in the last 30 days."""
    from google.cloud import bigquery
    rows = list(bigquery.Client(project=PROJECT).query(f"""
        SELECT Bar_Date, MAX(Market_Breadth_Pct) AS v FROM `{PROJECT}.data_options.momentum`
        WHERE Market_Breadth_Pct IS NOT NULL
          AND Bar_Date >= DATE_SUB(CURRENT_DATE('Asia/Kolkata'), INTERVAL 30 DAY)
        GROUP BY Bar_Date ORDER BY Bar_Date DESC LIMIT 6""").result())
    return float(rows[5].v) if len(rows) == 6 else None


def expected_session() -> dt.date | None:
    """The newest session the market has certainly traded and closed: the bar date of
    momentum.py's latest run (it runs at 09:30 on the day's own bar) -- today's run once
    the close is done, else the latest earlier one. If form's prices end before this,
    they are a session or more behind -- see run(). Counting today's run after the close
    matters since form moved to the evening (2026-11-12): otherwise a Yahoo fallback a
    day behind would pass as current."""
    from google.cloud import bigquery
    now = dt.datetime.now(IST)
    last = now.date() if now.time() >= CLOSE_DONE else now.date() - dt.timedelta(days=1)
    rows = list(bigquery.Client(project=PROJECT).query(f"""
        SELECT MAX(Bar_Date) AS d FROM `{PROJECT}.data_options.momentum` WHERE Run_Date <= @last""",
        job_config=bigquery.QueryJobConfig(query_parameters=[
            bigquery.ScalarQueryParameter("last", "DATE", last)])).result())
    return rows[0].d if rows and rows[0].d else None


def sell_by(prices_to: dt.date) -> dt.date:
    """HOLD_SESSIONS weekdays after the last close used. NSE holidays are not known here,
    so around a holiday this lands a session early, never late."""
    return np.busday_offset(np.datetime64(prices_to, "D"), HOLD_SESSIONS, roll="forward").astype(dt.date)


def day_state(gauge: tuple[float, dt.date] | None, prices_to: dt.date, late: bool) -> tuple[bool, str]:
    """Whether the day is a BUY day, and the header's words for it -- shared by FORM and DROPS."""
    age = (dt.datetime.now(IST).date() - gauge[1]).days if gauge is not None else None
    if gauge is None:
        # Conservative: the gauge comes from another service's table, so "unknown" is
        # a real state here (e.g. before momentum.py's first run that stores it).
        buy, market = False, "market gauge unavailable"
    elif age > GAUGE_MAX_AGE_DAYS:
        # Stale: momentum.py has not stored a reading for days (outside review,
        # 2026-10-28). An old reading must not keep saying BUY.
        buy, market = False, f"market gauge {age} days old"
    else:
        pct, day = gauge
        buy = pct >= GAUGE_MIN and not late
        market = f"market {pct:.0f}%" + (f" on {day:%d %b}" if day != prices_to else "")
    return buy, (f"BUY DAY ({market})" if buy else f"WATCH ONLY ({market}), no buys")


def drop_day_state(gauge: tuple[float, dt.date] | None, prices_to: dt.date, late: bool,
                   back5: float | None = None) -> tuple[bool, str]:
    """DROPS buys on WATCH days too (owner, 17 Dec 2026, from the 16 Dec review): over five years
    its WATCH-day picks beat its BUY-day picks in both halves -- +3% within 10 sessions 93% / 84%
    against 82% / 77%, +0.540 / +0.120 a session held against +0.144 / +0.032, and fewer stuck
    60+ sessions (2% / 4% against 6% / 10%). A fall on a weak day is mostly market selling.
    FORM, SWINGS and MOVING still buy on BUY days only.

    Narrowed the same night: on a WATCH day only while the gauge FALLS (below its value 5
    sessions earlier). WATCH-day DROPS on a rising gauge scored -30.0 / -26.6 race points
    (+5% first minus -5% first) against +28.0 / +5.8 on a falling one. Unknown direction
    or a stale gauge fails closed: no WATCH-day buy."""
    buy, state = day_state(gauge, prices_to, late)
    if buy or late:
        return buy, state
    fresh = gauge is not None and (dt.datetime.now(IST).date() - gauge[1]).days <= GAUGE_MAX_AGE_DAYS
    if fresh and back5 is not None and gauge[0] < back5:
        return True, (f"WATCH DAY (market {gauge[0]:.0f}%, down from {back5:.0f}% 5 sessions ago): "
                      "DROPS still buy, the other lists don't")
    if fresh and back5 is not None:
        return False, (f"WATCH ONLY (market {gauge[0]:.0f}%, up from {back5:.0f}% 5 sessions ago), no buys: "
                       "DROPS buys on a WATCH day only while the gauge falls")
    return False, state


def names_only(s: pd.DataFrame, gauge: tuple[float, dt.date] | None, prices_to: dt.date, source: str,
               expected: dt.date | None = None) -> str:
    """The Telegram message, laid out like momentum.py's and swings.py's (the owner's,
    2026-11-12, "more readable"): the day's state and plan once at the top, then one
    short line per READY stock -- price, GTT and exit line on a BUY day, days listed.
    It replaced "Stock | Score | Action". The order is still form's own score (leg
    size x share of up days); the number is no longer printed.

    `expected` is the newest session already traded (expected_session). Prices that
    end before it are late -- NSE refused the cloud and Yahoo lagged -- and a READY
    judged on them is a different list, so nothing is marked BUY."""
    late = expected is not None and prices_to < expected
    notes = []
    if late:
        notes.append(f"Prices are late: {expected:%d %b} has traded but is missing.")
    buy, state = day_state(gauge, prices_to, late)
    lines = [f"FORM | {prices_to:%d %b} close | {state}"]
    if buy and len(s):
        # "at the open": ICICI 5-minute bars, 2026-10-28 -- form names bought at
        # 09:20 or any later time did 0.26-0.40 a trade worse than at the opening
        # (pre-open) price, on all four halves. Hence the list goes out before the open:
        # 08:45 from 28 Oct, the evening before (19:00) since 12 Nov 2026.
        # The gap rule (outside review, 2026-10-28): a stock that opens at or above
        # its peak has no upside left (the GTT would fire at once), and one that
        # opens at or below halfway has already broken its setup. Rare -- 3 of 250
        # gauge-ON trades -- so it changes the average by +0.02, but it stops a
        # pointless or broken trade at no cost.
        lines.append(f"Buy at the next open (9:00-9:08 pre-open), same amount each. Sell at the GTT, "
                     f"on a close below the exit, or on {sell_by(prices_to):%d %b}.")
        lines.append("Skip a stock if its pre-open price is above its GTT or below its exit.")
    lines += notes
    lines.append(f"Prices: close of {prices_to:%d %b}" + (" (Yahoo)" if source == "yahoo" else "")
                 + f" | run {dt.datetime.now(IST):%H:%M} IST")
    lines.append("")
    if not len(s):
        lines.append("No names today.")
        return "\n".join(lines)
    for sym, r in s.iterrows():
        line = f"{sym} {float(r.price):,.0f}"
        if buy:
            line += f" -> GTT {r.peak:,.0f} | exit below {r.halfway:,.0f}"
        k = r.get("listed_days")
        if k is not None and pd.notna(k):
            line += " (new)" if int(k) == 1 else f" (day {int(k)})"
        lines.append(line)
    lines.append("")
    lines.append(f"{len(s)} READY (a healthy 4-7% pullback in a steady rise), best leg first.")
    return "\n".join(lines)


def record(s: pd.DataFrame, prices_to: dt.date, source: str, gauge_pct: float | None = None) -> None:
    """Keep what was sent, for the end-of-October and December reviews. Re-running in the same
    slot (morning, afternoon, or evening after the close) replaces that slot's rows. A load job, not
    streaming, so the DELETE always works."""
    from google.cloud import bigquery
    client = bigquery.Client(project=PROJECT)
    schema = [bigquery.SchemaField(n, t) for n, t in BQ_SCHEMA]
    client.create_table(bigquery.Table(BQ_TABLE, schema=schema), exists_ok=True)
    now = dt.datetime.now(IST)
    slot = "morning" if now.hour < 12 else "afternoon" if now.time() < CLOSE_DONE else "evening"
    base = {"run_date": now.date().isoformat(), "run_timestamp": now.isoformat(), "prices_to": prices_to.isoformat(),
            "slot": slot, "source": source}
    rows = [{**base, "status": r.status, "position": i, "symbol": sym, "price": float(r.price),
             "leg_pct": float(r["size"]) * 100, "leg_days": int(r.length), "up_days_pct": float(r.persistence) * 100,
             "pullback_pct": float(r.pullback) * 100, "target": float(r.peak), "exit_below": float(r.halfway),
             "day1": (None if pd.isna(r.get("listed_days")) else int(r.get("listed_days")) == 1),
             "listed_days": (None if pd.isna(r.get("listed_days")) else int(r.get("listed_days"))),
             "gauge_pct": gauge_pct}
            for i, (sym, r) in enumerate(s.iterrows(), 1)]
    client.query(f"DELETE FROM `{BQ_TABLE}` WHERE run_date = @d AND slot = @slot", job_config=bigquery.QueryJobConfig(
        query_parameters=[bigquery.ScalarQueryParameter("d", "DATE", now.date()),
                          bigquery.ScalarQueryParameter("slot", "STRING", slot)])).result()
    if rows:
        client.load_table_from_json(rows, BQ_TABLE, job_config=bigquery.LoadJobConfig(
            schema=schema, write_disposition="WRITE_APPEND",
            schema_update_options=[bigquery.SchemaUpdateOption.ALLOW_FIELD_ADDITION])).result()
    print(f"recorded {len(rows)} rows in {BQ_TABLE} for {now.date()} {slot}")


def drops(bars: dict[str, pd.DataFrame], prices_to: dt.date, source: str,
          meetings: dict[str, set[dt.date]] | None) -> pd.DataFrame:
    """The day's drop signals (owner, 2026-11-16; traded live since 19 Nov, the owner's call,
    under the Pedian Trading Plan: AMO at the next open, GTT +3%; BUY days only until 17 Dec,
    every day since -- see drop_day_state()).

    Rule, fixed before testing: a stock that closed 7-10% down on the day, on under 3x its
    usual volume, with no NSE board meeting (results, fund raising, dividend...) from the
    previous session to the day. Tested (research/README.md) on never-seen 2022-24 and again
    on 2025-26, each against random stocks given the same exit (+3% within 5 sessions, else
    the 5th close):
        bought at the day's close (drop7_5d.py)   2022-24 +1.62, 88% touched  2025-26 +0.83, 75%
        bought at the next open (drop_open.py)    2022-24 +1.40, 86% won      2025-26 +0.47, 77%
    Fading, and an average loser is about -7% (worst -38.6%); the message keeps a running
    score on the next-open convention so the hit rate can be watched live.

    `meetings` is NSE's board-meeting list from board_meetings_today() -- None when there is
    none at all, and the names then go out unfiltered."""
    rows = {}
    for sym, df in bars.items():
        if len(df) < 21 or df.index[-1].date() != prices_to:
            continue
        c, v = df.Close.to_numpy(float), df.Volume.to_numpy(float)
        if c[-2] <= DROP_MIN_PRICE or np.mean(c[-21:-1] * v[-21:-1]) / 1e7 < MIN_TRADED_CR or np.mean(v[-21:-1]) <= 0:
            continue
        chg, volx = (c[-1] / c[-2] - 1) * 100, v[-1] / np.mean(v[-21:-1])
        if DROP_BAND[0] < chg <= DROP_BAND[1] and volx < DROP_MAX_VOLX:
            rows[sym] = {"close": c[-1], "change_pct": chg, "vol_x": volx, "prev_session": df.index[-2].date()}
    d = pd.DataFrame.from_dict(rows, orient="index", columns=DROP_COLUMNS)
    if d.empty:
        return d
    if source == "nse":               # an ex-dividend drop is not a fall: judge on adjusted prices, like the test
        try:
            adj = data.dividend_adjusted({s: bars[s] for s in d.index})
            keep = [s for s in d.index if DROP_BAND[0] < (adj[s].Close.iloc[-1] / adj[s].Close.iloc[-2] - 1) * 100 <= DROP_BAND[1]]
            d = d.loc[keep]
        except Exception as exc:
            print(f"drops: dividend check unavailable ({exc})")
    if meetings is None:
        return d
    hit = [s for s in d.index if any(d.at[s, "prev_session"] <= m <= prices_to for m in meetings.get(s, ()))]
    if hit:
        print(f"drops: left out for a board meeting: {', '.join(hit)}")
    return d.drop(index=hit)


def board_meetings_today(prices_to: dt.date) -> dict:
    """NSE's board meetings for the drop check: "list" (symbol -> dates, or None), "checked"
    (whether the list covers the day), "note" (a line for the message when NSE refused) and
    "live"/"window" (a fresh list, for meetings_record() to keep).

    Fetched every run, drops or not, a week back to MEETINGS_AHEAD days forward, so each list
    NSE gives also holds the meetings already announced. When NSE refuses, the last list kept
    is used: checked if it is at most MEETINGS_FRESH weekdays older than the day, else still
    applied (it removes the meetings it knows) but the names are marked unchecked."""
    since, until = prices_to - dt.timedelta(days=7), prices_to + dt.timedelta(days=MEETINGS_AHEAD)
    live = data.board_meetings(since, until)
    if live:                          # an empty answer is not a list: there are always meetings ahead
        return {"list": live, "checked": True, "note": "", "live": live, "window": (since, until)}
    try:
        stored, fetched_on = meetings_stored(since, prices_to)
    except Exception as exc:
        print(f"stored board meetings unavailable: {exc}")
        stored, fetched_on = None, None
    if stored is None:
        return {"list": None, "checked": False, "live": None, "window": (since, until),
                "note": "Board meetings could not be checked today (NSE refused, no list kept): "
                        "names below are UNCHECKED."}
    oldest = np.busday_offset(np.datetime64(prices_to, "D"), -MEETINGS_FRESH, roll="backward").astype(dt.date)
    if fetched_on >= oldest:
        note = f"Board meetings: NSE refused today; checked against its list kept on {fetched_on:%d %b}."
    else:
        note = (f"Board meetings: NSE refused today and its last list kept is from {fetched_on:%d %b}, too old "
                "for meetings announced since: names below are UNCHECKED.")
    print(note)
    return {"list": stored, "checked": fetched_on >= oldest, "note": note, "live": None, "window": (since, until)}


def meetings_stored(since: dt.date, until: dt.date) -> tuple[dict[str, set[dt.date]] | None, dt.date | None]:
    """The kept board meetings dated `since`..`until`, and the day the newest list was fetched."""
    from google.cloud import bigquery
    client = bigquery.Client(project=PROJECT)
    newest = list(client.query(f"SELECT MAX(fetched_on) AS d FROM `{MEETINGS_TABLE}`").result())[0].d
    if newest is None:
        return None, None
    rows = client.query(
        f"SELECT DISTINCT symbol, meeting_date FROM `{MEETINGS_TABLE}` WHERE meeting_date BETWEEN @a AND @b",
        job_config=bigquery.QueryJobConfig(query_parameters=[
            bigquery.ScalarQueryParameter("a", "DATE", since),
            bigquery.ScalarQueryParameter("b", "DATE", until)])).result()
    out: dict[str, set[dt.date]] = {}
    for r in rows:
        out.setdefault(r.symbol, set()).add(r.meeting_date)
    return out, newest


def meetings_record(meet: dict) -> None:
    """Keep a fresh list in place of the kept one over its window: load the new rows first,
    then delete the older rows in that window, so a failed load leaves the old list whole."""
    from google.cloud import bigquery
    client = bigquery.Client(project=PROJECT)
    schema = [bigquery.SchemaField(n, t) for n, t in MEETINGS_SCHEMA]
    client.create_table(bigquery.Table(MEETINGS_TABLE, schema=schema), exists_ok=True)
    since, until = meet["window"]
    now = dt.datetime.now(IST)
    rows = [{"symbol": s, "meeting_date": m.isoformat(), "fetched_on": now.date().isoformat(),
             "fetched_at": now.isoformat()} for s, ms in meet["live"].items() for m in sorted(ms)]
    client.load_table_from_json(rows, MEETINGS_TABLE, job_config=bigquery.LoadJobConfig(
        schema=schema, write_disposition="WRITE_APPEND")).result()
    client.query(f"DELETE FROM `{MEETINGS_TABLE}` WHERE meeting_date BETWEEN @a AND @b AND fetched_at < @t",
                 job_config=bigquery.QueryJobConfig(query_parameters=[
                     bigquery.ScalarQueryParameter("a", "DATE", since),
                     bigquery.ScalarQueryParameter("b", "DATE", until),
                     bigquery.ScalarQueryParameter("t", "TIMESTAMP", now)])).result()
    print(f"kept {len(rows)} board meetings ({since} to {until}) in {MEETINGS_TABLE}")


def drop_score(bars: dict[str, pd.DataFrame], past: pd.DataFrame) -> dict:
    """Live results of earlier drop signals, from the same bars, as they are traded: each
    bought at the NEXT open, sold at +3% of that price from the entry day on (at the open if
    a later day opens above), within DROP_DAYS sessions, else at the last of them -- the
    yardstick drop_open.py tested (2025-26: 77% won). Trades still inside their 5 sessions,
    or not yet bought, are counted as open."""
    done, hits, rets, open_ = 0, 0, [], 0
    for r in past.itertuples():
        df = bars.get(r.symbol)
        if df is None:
            continue
        dates = [x.date() for x in df.index]
        if r.prices_to not in dates:
            continue
        k = dates.index(r.prices_to)
        after = df.iloc[k + 1:k + 1 + DROP_DAYS]           # the entry day and the 4 after it
        if after.empty:
            open_ += 1
            continue
        entry = after.Open.iloc[0]
        target = entry * (1 + DROP_TARGET)
        out = None
        for i, (_, b) in enumerate(after.iterrows()):
            if i > 0 and b.Open >= target:
                out = b.Open
            elif b.High >= target:
                out = target
            if out is not None:
                hits += 1
                break
        if out is None and len(after) == DROP_DAYS:
            out = after.Close.iloc[-1]
        if out is None:
            open_ += 1
            continue
        done += 1
        rets.append((out / entry - 1) * 100 - DROP_COST)
    return {"closed": done, "hit": hits, "avg": float(np.mean(rets)) if rets else None, "open": open_}


def drop_message(d: pd.DataFrame, note: str, prices_to: dt.date, score: dict | None, late: bool,
                 buy: bool, state: str) -> str:
    """Laid out like the other three: the day's state and plan once, then one line a stock.
    `buy`/`state` come from day_state(), so DROPS follows the same gauge as FORM."""
    lines = [f"DROPS | {prices_to:%d %b} close | {state}"]
    if buy and not d.empty:
        lines.append("Fell 7-10% today, no board meeting, normal volume. Buy at the next open (9:00-9:08 "
                     "pre-open), same amount each. GTT sell at your fill + 3%.")
    if score is None:
        lines.append("Record: unavailable this run.")
    elif score["closed"]:
        lines.append(f"Record (next-open buys): {score['closed']} closed, {score['hit']} hit +3% "
                     f"({score['hit'] / score['closed']:.0%}), {score['avg']:+.1f}% a trade; {score['open']} open. "
                     "Tested: about 77%.")
    else:
        lines.append(f"Record (next-open buys): none closed yet; {score['open']} open. Tested: about 77% hit +3%.")
    if late:
        lines.append("Prices are late -- no new drops recorded today.")
    elif note and not d.empty:
        lines.append(note)
    lines.append(f"Prices: close of {prices_to:%d %b} | run {dt.datetime.now(IST):%H:%M} IST")
    lines.append("")
    if late or d.empty:
        lines.append("No new drops today.")
    for sym, r in d.sort_values("change_pct").iterrows():
        lines.append(f"{sym} {float(r.close):,.0f} ({float(r.change_pct):+.1f}% today)")
    return "\n".join(lines)


def drop_sell_by(prices_to: dt.date) -> dt.date:
    return np.busday_offset(np.datetime64(prices_to, "D"), DROP_DAYS, roll="forward").astype(dt.date)


def drop_past() -> pd.DataFrame:
    """Earlier paper signals, one row per stock and day (none before the first recorded run)."""
    from google.cloud import bigquery
    client = bigquery.Client(project=PROJECT)
    try:
        client.get_table(DROP_TABLE)
    except Exception:
        return pd.DataFrame(columns=["symbol", "prices_to"])
    # Rows, not to_dataframe(): that needs the db-dtypes package, which this image does not
    # ship -- it is what broke the score on 17 Nov.
    rows = client.query(f"SELECT DISTINCT symbol, prices_to FROM `{DROP_TABLE}`").result()
    return pd.DataFrame([{"symbol": r.symbol, "prices_to": r.prices_to} for r in rows], columns=["symbol", "prices_to"])


def drop_record(d: pd.DataFrame, checked: bool, prices_to: dt.date, source: str) -> None:
    """Keep the day's paper signals; a re-run on the same day replaces them."""
    from google.cloud import bigquery
    client = bigquery.Client(project=PROJECT)
    schema = [bigquery.SchemaField(n, t) for n, t in DROP_SCHEMA]
    client.create_table(bigquery.Table(DROP_TABLE, schema=schema), exists_ok=True)
    now = dt.datetime.now(IST)
    rows = [{"run_date": now.date().isoformat(), "run_timestamp": now.isoformat(), "prices_to": prices_to.isoformat(),
             "symbol": sym, "close": float(r.close), "change_pct": float(r.change_pct), "vol_x": float(r.vol_x),
             "event_checked": checked, "target": float(r.close) * (1 + DROP_TARGET),
             "sell_by": drop_sell_by(prices_to).isoformat(), "source": source} for sym, r in d.iterrows()]
    client.query(f"DELETE FROM `{DROP_TABLE}` WHERE prices_to = @d", job_config=bigquery.QueryJobConfig(
        query_parameters=[bigquery.ScalarQueryParameter("d", "DATE", prices_to)])).result()
    if rows:
        client.load_table_from_json(rows, DROP_TABLE, job_config=bigquery.LoadJobConfig(
            schema=schema, write_disposition="WRITE_APPEND")).result()
    print(f"recorded {len(rows)} drop signals in {DROP_TABLE} for {prices_to}")


def run() -> dict:
    """The day's list: details for the log, the names-only message, and what to record."""
    bars, source = prices()
    t = scan(bars)
    if source == "nse":               # Yahoo's prices are already adjusted
        t = rejudge_for_dividends(bars, t)
    prices_to = last_session(bars).date()
    print(f"prices from {source} to {prices_to}; {len(t)} liquid stocks priced Rs {MIN_PRICE:.0f}+; "
          f"form: {t.form.value_counts().to_dict()}")
    ready = list(t.index[t.candidate.eq(True)]) if not t.empty else []
    try:
        days = listed_days(ready, dt.datetime.now(IST).date())
        print(f"listed days: {sum(v == 1 for v in days.values())} of {len(ready)} READY names new today")
    except Exception as exc:          # the list still goes out, just without day counts
        print(f"listed-days history unavailable: {exc}")
        days = None
    s = shortlist(t, days)
    try:
        gauge = market_gauge()
    except Exception as exc:          # the list still goes out if BigQuery is unreachable
        print(f"market gauge unavailable: {exc}")
        gauge = None
    print(f"market gauge: {gauge}")
    try:
        back5 = gauge_5_back()
    except Exception as exc:
        print(f"gauge 5 sessions back unavailable: {exc}")
        back5 = None
    print(f"market gauge 5 sessions back: {back5}")
    try:
        expected = expected_session()
    except Exception as exc:
        print(f"expected session unavailable: {exc}")
        expected = None
    late = expected is not None and prices_to < expected
    if late:
        print(f"PRICES LATE: to {prices_to}, but {expected} has traded -- no BUY marks")
    # The drop paper test must never stop form's own list. On 17 Nov it did: a day with no
    # drops reached drop_message() outside any guard and failed the whole 19:00 run.
    empty = pd.DataFrame(columns=DROP_COLUMNS)
    meet = {"list": None, "checked": True, "note": "", "live": None, "window": None}
    try:
        if not late:
            meet = board_meetings_today(prices_to)
        dd = empty if late else drops(bars, prices_to, source, meet["list"])
    except Exception as exc:
        print(f"drops unavailable: {exc}")
        dd = empty
    checked = dd.empty or meet["checked"]
    try:
        past = drop_past()
        score = drop_score(bars, past[past.prices_to < prices_to])
    except Exception as exc:
        print(f"drop score unavailable: {exc}")
        score = None
    try:
        drop_text = drop_message(dd, meet["note"], prices_to, score, late, *drop_day_state(gauge, prices_to, late, back5))
    except Exception as exc:
        print(f"drop message unavailable: {exc}")
        drop_text = f"DROPS (paper test) | {prices_to:%d %b} close\nUnavailable this run."
    print(f"drops: {len(dd)} today ({'board meetings checked' if checked else 'UNCHECKED'}); score {score}")
    return {"details": digest(s, prices_to), "names": names_only(s, gauge, prices_to, source, expected),
            "shortlist": s, "late": late, "drops": dd, "drops_checked": checked, "drop_text": drop_text,
            "meetings": meet,
            "prices_to": prices_to, "source": source, "gauge_pct": gauge[0] if gauge else None}


def main(request: Any = None):
    """Cloud Run entry point (functions-framework) and command line. Only HTTP runs record
    to BigQuery; a request body of {"no_telegram": true} skips the message and
    {"no_bq": true} the recording, as in momentum.py and swings.py (for tests)."""
    out = run()
    print(out["details"])
    print(out["drop_text"])
    if request is None:
        return None
    body = request.get_json(silent=True) or {}
    try:
        if not body.get("no_bq"):
            record(out["shortlist"], out["prices_to"], out["source"], out["gauge_pct"])
    except Exception as exc:          # recording must never stop the message
        print(f"recording failed: {exc}")
    try:
        if not body.get("no_bq") and not out["late"]:
            drop_record(out["drops"], out["drops_checked"], out["prices_to"], out["source"])
    except Exception as exc:
        print(f"drop recording failed: {exc}")
    try:
        if not body.get("no_bq") and out["meetings"]["live"]:
            meetings_record(out["meetings"])
    except Exception as exc:
        print(f"board meetings not kept: {exc}")
    if not body.get("no_telegram"):
        send_telegram(out["names"])
        try:
            send_telegram(out["drop_text"])
        except Exception as exc:      # form's own message has gone; the paper list must not fail the run
            print(f"drop message failed: {exc}")
    return out["names"] + "\n\n" + out["drop_text"], 200


if __name__ == "__main__":
    main()
