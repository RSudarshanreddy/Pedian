# CLAUDE.md — Pedian

Pedian is an NSE stock scanner (Cloud Run jobs on GCP project `sudarshan-442212`, results in BigQuery
dataset `data_options`). The owner trades its four lists live through Zerodha Kite. Read `STATE.md`
(where things stand, what was tested and rejected) and `ARCHITECTURE.md` (how the scanner works)
before changing code.

## Standing rules

- **Git:** `master` is frozen and protected. `feature/restructure-project` is frozen too, as the
  16 Dec scanner (tag `scanner-16dec-2026`, owner, 19 Dec). New fixes go only on
  `feature/fixes-after-16dec`. Commit or push only when the owner asks.
- **No new files** in the repo (owner, 27 Oct 2026). Put new logic in the file that uses it.
  Throwaway analysis scripts go in the session scratchpad. This CLAUDE.md is the one agreed exception.
- **Scanner rules are frozen until the 16 Jan 2027 review** (owner, 17 Dec, after the 16 Dec review
  and its fixes; MOVING stays as it is). Bug fixes only; any deploy needs the owner's OK. New ideas
  are written down as tests for the review, not tried live.
- **Kite:** read-only by default and light use (a few calls per session). Place, change or cancel
  orders only when the owner asks, with `approval_method=browser`. The owner places AMOs and GTTs
  in the app; Claude checks them in Kite afterwards.
- **People:** refer to the owner as they/them. Keep their email and account details out of anything
  sent outside.

## Daily routine

### "orders" (evening, after the 18:30 and 19:05 IST runs)

1. **Gauge:** `MAX(Market_Breadth_Pct)` from `momentum` for the day, and its **direction**: the
   same value 5 sessions earlier (the 6th latest `Bar_Date`). **50 or above = BUY day.** Which
   lists buy (owner, 17 Dec, from five-year tests; the 18:30 and 19:00 messages say the same):
   - FORM and MOVING: BUY days.
   - SWINGS: BUY days with the gauge **below** its value 5 sessions earlier.
   - DROPS: BUY days, and WATCH days with the gauge below its value 5 sessions earlier.
2. **Lists** for the day (`prices_to` / `Bar_Date` = today):
   - DROPS: `drop_signals`, biggest fall first (`change_pct` ascending). `event_checked = TRUE`
     means the board-meeting check ran and passed.
   - SWINGS: `swings`. Every row is a buy (`Action` is always BUY; the `Reason` text is a legacy
     label). The exit is +6% (step "filled" 2); `Plan_Target` (the old high) is no longer used.
   - FORM: `form_signals`, `status = 'READY'`, by `position`.
   - MOVING: `momentum`, `Now_State = 'MOVING' AND Action = 'BUY'` (never WATCH), by `Score`.
3. **Cash:** Kite `live_balance`. Money from a stock sold the day after it was bought arrives the
   next morning, not the same evening.
   - **Step-down (owner, 17 Dec, with the decision to grow the pot):** pot = Kite cash + the plan's
     open positions at the day's close. Keep its highest evening value in the doc's "Decisions,
     17 Dec 2026" list. 5% or more below that peak = no new buys until we review together.
4. **Picks:** go in rounds, **DROPS → SWINGS → FORM → MOVING** (only the lists step 1 allows today). Take
   the first name from each list, skipping stocks already held. A second name from any list comes only in round 2.
   Put all free cash into slots of about ₹37–46k each, one slot per stock on the first buy.
   - **SWINGS at half a slot (owner, 17 Dec):** the first buy is about ₹20–23k a name until the
     January review, held once 10 SWINGS names have a full 10-session window.
   - **Averaging (owner, 17 Dec; passed the five-year test for SWINGS and MOVING only):** if a SWINGS
     or MOVING position closes its fill day below the fill without touching its target, place one
     more AMO for the next open, before any new pick: SWINGS the second half slot, MOVING a second
     equal slot. Limits as in step 5. Once per position; never for DROPS or FORM; the step-down stops
     it like any buy. The owner lifted the ₹50k-per-stock cap for this ("the cap was for discipline").
   - **Lower-band skip (owner, 17 Dec):** skip a pick whose signal day closed locked at its lower
     band: close within 0.05% of the day's low, and the day's fall within 0.3 points of 5%, 10% or
     20%. One Kite quote for all picks shows it. Take the next name from that list and note the skip.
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
   After an averaging buy fills, replace the position's GTTs from the **average** price (it stands
   in for "fill" everywhere below, including the 20-session floor).
2. **Exit targets:**
   - DROPS: +3%.
   - FORM: +4% (owner, 17 Dec: "we had seen an edge"), for fills from 18 Dec; open FORM positions
     keep their GTTs. Five years: more per trade every year but 2022; per session better in 2023 and
     2025, worse in 2022, 2024 and 2026 (+0.124 against +0.133); live 30 Nov–17 Dec +0.33 against
     +0.29. **Pass mark, 16 Jan:** on FORM buys 18 Dec–15 Jan, +4% must earn at least as much per
     session as +3% would have on the same buys (open trades at the 16 Jan close); if not, back to +3%.
   - SWINGS: +6%, the whole position (owner, 17 Dec; five-year test, per session +0.230 / +0.124
     against +0.201 / +0.123 for half at +3% and half at the old high, worst month −57 against −83).
     Positions bought before 17 Dec keep the GTTs they have.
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
- **Each review grades three things separately** (16 Dec done; next 16 Jan 2027, its measures and
  pass marks in the doc's "Review, 16 Jan" tab):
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
- Other tabs: "Scanner review" (body `ef1cf387-6a42`, the 16 Dec end-to-end review) and
  "Review, 16 Jan" (body `35877ac8-de53`: fixes, open gaps, the 16 Jan measures and pass marks).
