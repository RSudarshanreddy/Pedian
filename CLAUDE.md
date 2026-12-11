# CLAUDE.md — Pedian

Pedian is an NSE stock scanner (Cloud Run jobs on GCP project `sudarshan-442212`, results in BigQuery
dataset `data_options`). The owner trades its four lists live through Zerodha Kite. Read `STATE.md`
(where things stand, what was tested and rejected) and `ARCHITECTURE.md` (how the scanner works)
before changing code.

## Standing rules

- **Git:** `master` is frozen and protected. Work only on `feature/restructure-project`. Commit or
  push only when the owner asks.
- **No new files** in the repo (owner, 27 Oct 2026). Put new logic in the file that uses it.
  Throwaway analysis scripts go in the session scratchpad. This CLAUDE.md is the one agreed exception.
- **Scanner rules are frozen until the 16 Dec 2026 review.** Bug fixes only; any deploy needs the
  owner's OK. New ideas are written down as tests for the review, not tried live.
- **Kite:** read-only by default and light use (a few calls per session). Place, change or cancel
  orders only when the owner asks, with `approval_method=browser`. The owner places AMOs and GTTs
  in the app; Claude checks them in Kite afterwards.
- **People:** refer to the owner as they/them. Keep their email and account details out of anything
  sent outside.

## Daily routine

### "orders" (evening, after the 18:30 and 19:05 IST runs)

1. **Gauge:** `MAX(Market_Breadth_Pct)` from `momentum` for the day. **50 or above = BUY day.**
   Below 50 = no buys.
2. **Lists** for the day (`prices_to` / `Bar_Date` = today):
   - DROPS: `drop_signals`, biggest fall first (`change_pct` ascending). `event_checked = TRUE`
     means the board-meeting check ran and passed.
   - SWINGS: `swings`. Every row is a buy (`Action` is always BUY; the `Reason` text is a legacy
     label). The exit uses `Plan_Target` (the old high).
   - FORM: `form_signals`, `status = 'READY'`, by `position`.
   - MOVING: `momentum`, `Now_State = 'MOVING' AND Action = 'BUY'` (never WATCH), by `Score`.
3. **Cash:** Kite `live_balance`. Money from a stock sold the day after it was bought arrives the
   next morning, not the same evening.
4. **Picks:** go in rounds, **DROPS → SWINGS → FORM → MOVING**. Take the first name from each
   list, skipping stocks already held. A second name from any list comes only in round 2.
   Put all free cash into slots of about ₹37–46k each, never over ₹50k per stock.
5. **AMO limits (CNC, LIMIT):**
   - DROPS, FORM, SWINGS: previous close × 1.007, rounded down to ₹0.05.
   - MOVING: the previous close.
   - If Kite rejects one for funds at night, the owner places it again after 8 AM (AMOs are
     accepted until 8:59).
6. **Give the exit GTT levels** at the limit prices with the orders. Once the owner places the AMOs,
   check them in Kite and add rows to the trade log with "fill pending".

### "filled" (morning)

1. Check the fills in Kite. Work out the GTTs from the **actual** fill price:
   - Trigger = fill × target, **rounded up to a whole rupee**.
   - Sell limit about 0.3–0.4% below the trigger, as a whole rupee.
2. **Exit targets:**
   - DROPS and FORM: +3%.
   - SWINGS: half at +3%, half at the old high.
   - MOVING: +5%.
3. The owner places the GTTs by about 9:20 and then leaves them alone until 15:30. Any change idea
   waits for the evening. Check the GTTs in Kite and log the placement times.

### On every sale

Fill in the trade log: Sold, Sell price, Result (₹ and %), Days (a sale on the buy day = 1). Then
update the booked total and the "Still open" list under the table.

## Exits and owner decisions

- **Never sell at a loss** (owner's choice, 2 Dec). After 20 sessions, lower the GTT to
  fill × 1.005, rounded up to ₹0.05. Review a trade together at 40 sessions.
- **Owner changes** (raised GTTs, sales by hand, splits): show the trade-off once, without scolding.
  Ask why, then log it as "owner raise" or "owner choice" with their reason.
- **Never cite "your rule"** or the owner's philosophy to justify a sale or a loss.
- **The 16 Dec review grades three things separately:**
  - Our trade log, scored at the plan's exit levels.
  - The scanner itself: every name each list marked as a buy, bought or not.
  - The owner's changes, as their own "+₹ / −₹" line.

## Trading Plan doc (Claude Docs)

- Link: https://claude.ai/artifact/SJHBMAk6LRhJohBqzoV2MA
- Project `ccde14b5-1c94-429c-aefe-90d38ebaa495`, prose node `b43ee201-d18d`.
- **Trade log table:** `mwv2a6eg0x0.13434`. Row 0 is the header. Columns 0–9: Bought | List |
  Stock | Shares | Fill price | Exit order | Sold | Sell price | Result | Days.
- **Editing:**
  - Read the project, then the node, to get the current rev and IDs.
  - Change cells with `replace` on `{"kind":"cell","table":...,"row":r,"col":c}` with `ifRev`.
  - Change prose with `replace` on `{"kind":"find","text":...}`.
  - Add rows with `insert` at `side: "end"` of the table.
- The booked total and "Still open" paragraph sits under the table. The Review section holds the
  16 Dec pass marks.
