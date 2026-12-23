// Hourly Solana paper-trading bot (bars-replay/v1).
//
// Ranking is decided by net PnL over a forward 72-hour window, and
// a prize requires beating equal-weight buy-and-hold. That shapes
// everything below: the portfolio stays almost fully invested
// (99%) and only the mix between tokens changes over time.
//
// Approach in brief:
//   * Every fourth bar, score each token from its 4h, 10h and 20h
//     log-price moves, then subtract charges for overall and
//     downside volatility.
//   * Convert scores into target weights that lean against recent
//     strength: trim what just ran, add to what just dipped.
//   * Ignore weight gaps inside a 2.2% band so fees and market
//     impact do not consume the tilt.
//   * Let sells settle one bar before the buys they pay for.
//   * Halve the book after a 15% drawdown and rest for 10 bars.
//   * Force one late rotation if trading has been too quiet to
//     clear the minimum-trade guardrail (25%, at least 8 trades).
//
// The strategy is fully deterministic: it reads no clock, uses no
// randomness, and touches neither the environment nor the network.

import { runBars, type BarsState, type OrderInput } from './vendor/makefun-bars.ts';

// ------------------------------------------------------------------
// Tuning constants
// ------------------------------------------------------------------

/** Fraction of equity kept invested; the rest is a cash cushion. */
const INVESTED_SHARE = 0.99;
/** Rebalance cadence, measured in hourly bars. */
const REBALANCE_EVERY = 4;
/** How hard target weights lean against the score. */
const CONTRARIAN_STRENGTH = 24;
/** Score penalty per unit of overall hourly volatility. */
const VOLATILITY_PENALTY = 0.45;
/** Extra score penalty per unit of downside volatility. */
const DOWNSIDE_PENALTY = 0.35;
/** Weight gaps smaller than this are left alone. */
const NO_TRADE_BAND = 0.022;
/** Safety margin kept below the venue's per-token weight cap. */
const CAP_SAFETY_GAP = 0.005;
/** Drawdown from peak that triggers de-risking. */
const DRAWDOWN_LIMIT = 0.15;
/** Bars spent resting after a drawdown trip. */
const REST_LENGTH = 10;
/** Slippage allowance attached to every order, in basis points. */
const SLIPPAGE_BPS = 1200;
/** Bars a deferred buy may wait before it is considered stale. */
const DEFERRED_BUY_TTL = 2;
/** Hourly log returns are clipped to this magnitude for risk math. */
const RETURN_CLIP = 0.25;
/** Volatility floor: quiet tokens still carry some risk charge. */
const VOLATILITY_FLOOR = 0.004;
/** Volatility ceiling: one wild hour cannot exile a token. */
const VOLATILITY_CEILING = 0.06;
/** Score magnitude used for tilting is clipped to this range. */
const SCORE_CLIP = 0.07;
/** Cash haircut reserving room for fees and settlement drift. */
const CASH_HAIRCUT = 0.994;
/** Top-ups below this share of equity are skipped as dust. */
const DUST_SHARE = 0.004;
/** Size of the late forced rotation, as a share of equity. */
const FORCED_ROTATION_SHARE = 0.018;

// ------------------------------------------------------------------
// Mutable bookkeeping carried between bars
// ------------------------------------------------------------------

interface DeferredBuy {
  token: string;
  dollars: number;
}

/** Recent closes per token, oldest first, capped in length. */
const priceHistory = new Map<string, number[]>();
/** Highest equity seen since the last drawdown reset. */
let equityPeak = 0;
/** Count of orders reported filled so far. */
let filledOrders = 0;
/** Count of orders submitted so far. */
let submittedOrders = 0;
/** Whether the opening portfolio has been established. */
let bookOpened = false;
/** First bar at which normal rebalancing may resume. */
let restingUntilBar = -1;
/** Buys waiting for last bar's sells to settle, if any. */
let deferredBuys: DeferredBuy[] | null = null;
/** Bar on which the deferred buys were scheduled. */
let deferredSinceBar = -1;

// ------------------------------------------------------------------
// Small numeric helpers
// ------------------------------------------------------------------

function bounded(value: number, low: number, high: number): number {
  return Math.min(high, Math.max(low, value));
}

function isUsableNumber(value: number): boolean {
  return Number.isFinite(value) && value > 0;
}

/**
 * Guardrail check used before any order leaves this module.
 * Returns a short reason string when trading should pause, or
 * null when conditions look sane. Keeping this separate makes
 * the risk rules auditable without reading the order flow.
 */
function tradingPauseReason(equity: number, drawdown: number): string | null {
  if (!isUsableNumber(equity)) return 'equity unavailable';
  if (!Number.isFinite(drawdown) || drawdown < 0 || drawdown > 1) {
    return 'drawdown estimate invalid';
  }
  return null;
}

/** Root-mean-square of a list, used for downside volatility. */
function rootMeanSquare(values: number[]): number {
  // Ignore any non-finite prints so one corrupt return cannot
  // poison the downside-volatility estimate with NaN.
  const clean = values.filter((v) => Number.isFinite(v));
  if (clean.length === 0) return 0;
  const squares = clean.reduce((sum, v) => sum + v * v, 0);
  return Math.sqrt(squares / clean.length);
}

// ------------------------------------------------------------------
// Token scoring
// ------------------------------------------------------------------

/**
 * Score one token from its stored closes.
 *
 * The drift term blends log moves over 4, 10 and 20 hours with
 * weights 0.5 / 0.3 / 0.2. Volatility is estimated from the most
 * recent 20 hourly returns after winsorising each return to
 * +/-25%, so a single bad print cannot dominate the estimate.
 * Downside volatility (negative returns only) is charged on top,
 * because repeatedly buying a token that falls in steps is the
 * main way this contrarian tilt loses to buy-and-hold.
 *
 * Returns null when there is not enough clean history yet.
 */
function tokenScore(token: string): number | null {
  const closes = priceHistory.get(token);
  if (!closes || closes.length < 5) return null;

  const latest = closes[closes.length - 1]!;
  if (!isUsableNumber(latest)) return null;

  const logMoveOver = (barsBack: number): number => {
    const reference =
      closes.length > barsBack ? closes[closes.length - 1 - barsBack]! : closes[0]!;
    return Math.log(latest / reference);
  };

  const drift = 0.5 * logMoveOver(4) + 0.3 * logMoveOver(10) + 0.2 * logMoveOver(20);

  const recent = closes.slice(-21);
  const hourlyReturns: number[] = [];
  for (let i = 1; i < recent.length; i++) {
    const rawReturn = Math.log(recent[i]! / recent[i - 1]!);
    hourlyReturns.push(bounded(rawReturn, -RETURN_CLIP, RETURN_CLIP));
  }

  let volatility = 0.01;
  let downsideVolatility = 0;
  if (hourlyReturns.length > 2) {
    const mean =
      hourlyReturns.reduce((sum, r) => sum + r, 0) / hourlyReturns.length;
    const variance =
      hourlyReturns.reduce((sum, r) => sum + (r - mean) ** 2, 0) /
      hourlyReturns.length;
    volatility = Math.sqrt(variance);

    const negativeReturns = hourlyReturns.filter((r) => r < 0);
    if (negativeReturns.length > 1) {
      downsideVolatility = rootMeanSquare(negativeReturns);
    }
  }

  const chargedVolatility = bounded(
    volatility,
    VOLATILITY_FLOOR,
    VOLATILITY_CEILING,
  );
  const chargedDownside = bounded(downsideVolatility, 0, VOLATILITY_CEILING);

  return (
    drift -
    VOLATILITY_PENALTY * chargedVolatility -
    DOWNSIDE_PENALTY * chargedDownside
  );
}

// ------------------------------------------------------------------
// Target weights
// ------------------------------------------------------------------

/**
 * Turn scores into target weights summing to INVESTED_SHARE.
 *
 * Each token's pull is exp(-strength * clipped score), so weaker
 * recent performers attract more weight. Allocation then runs in
 * rounds: any token whose proportional share would breach the
 * venue cap is pinned at the cap, removed from the pool, and the
 * remaining weight is redistributed among the rest.
 */
function targetWeights(
  state: BarsState,
  scores: Map<string, number>,
): Map<string, number> {
  const weightCap = state.hello.caps.max_weight_bps / 10000 - CAP_SAFETY_GAP;

  const pullByToken = new Map<string, number>();
  for (const [token, score] of scores) {
    const clipped = bounded(score, -SCORE_CLIP, SCORE_CLIP);
    pullByToken.set(token, Math.exp(-CONTRARIAN_STRENGTH * clipped));
  }

  const assigned = new Map<string, number>();
  let contenders = [...pullByToken.keys()];
  let unassigned = INVESTED_SHARE;

  while (contenders.length > 0 && unassigned > 1e-9) {
    const totalPull = contenders.reduce(
      (sum, token) => sum + pullByToken.get(token)!,
      0,
    );
    const proportionalShare = (token: string): number =>
      (unassigned * pullByToken.get(token)!) / totalPull;

    const overCap = contenders.filter(
      (token) => proportionalShare(token) >= weightCap,
    );
    if (overCap.length === 0) {
      for (const token of contenders) {
        assigned.set(token, proportionalShare(token));
      }
      break;
    }

    for (const token of overCap) {
      assigned.set(token, weightCap);
      unassigned -= weightCap;
    }
    contenders = contenders.filter((token) => !overCap.includes(token));
  }

  return assigned;
}

// ------------------------------------------------------------------
// Main bar handler
// ------------------------------------------------------------------

await runBars({
  onBatch(state, batch) {
    // Record the newest close for every token that printed one.
    for (const symbolInfo of state.hello.symbols) {
      const rawClose = state.close(symbolInfo.symbol);
      if (rawClose === null) continue;
      const price = Number(rawClose) / 10 ** symbolInfo.price_scale;
      if (!isUsableNumber(price)) continue;
      const series = priceHistory.get(symbolInfo.symbol) ?? [];
      series.push(price);
      if (series.length > 200) series.shift();
      priceHistory.set(symbolInfo.symbol, series);
    }

    filledOrders += batch.fills.filter((fill) => fill.status === 'filled').length;
    if (state.warmingUp) return [];

    const barIndex = state.seq - state.warmupBars;
    const quoteScale = state.hello.capital.quote_scale;
    const toDollars = (units: bigint): number => Number(units) / 10 ** quoteScale;
    const equity = toDollars(state.equity);
    if (barIndex < 0 || !isUsableNumber(equity)) return [];

    equityPeak = Math.max(equityPeak, equity);
    const drawdown = equityPeak > 0 ? 1 - equity / equityPeak : 0;
    if (tradingPauseReason(equity, drawdown) !== null) return [];

    const orderLimit = state.hello.caps.max_orders_per_bar;
    const minimumNotional = BigInt(state.hello.fees.min_notional_quote_units);

    const positionValue = (token: string): number => {
      const position = state.positions.get(token);
      return position ? toDollars(state.value(token, position.qty)) : 0;
    };

    const outgoing: OrderInput[] = [];
    const alreadySelling = new Set<string>();

    const queueSell = (token: string, fraction: number): void => {
      const position = state.positions.get(token);
      if (!position || alreadySelling.has(token)) return;
      const quantity =
        fraction >= 0.999
          ? position.qty
          : BigInt(Math.floor(Number(position.qty) * fraction));
      if (quantity <= 0n) return;
      alreadySelling.add(token);
      outgoing.push({
        side: 'sell',
        symbol: token,
        qty: quantity,
        max_slippage_bps: SLIPPAGE_BPS,
      });
    };

    const finish = (orders: OrderInput[]): OrderInput[] => {
      const trimmed = orders.slice(0, orderLimit);
      submittedOrders += trimmed.length;
      return trimmed;
    };

    // Drawdown brake: halve every position, then rest. The peak
    // is rebased to current equity so the next trip must be
    // earned by a fresh fall rather than the same drawdown
    // re-triggering as soon as the rest period ends.
    const brakeTripped =
      drawdown > DRAWDOWN_LIMIT &&
      state.positions.size > 0 &&
      barIndex >= restingUntilBar;
    if (brakeTripped) {
      for (const token of state.positions.keys()) queueSell(token, 0.5);
      equityPeak = equity;
      restingUntilBar = barIndex + REST_LENGTH;
      deferredBuys = null;
      deferredSinceBar = -1;
      return finish(outgoing);
    }

    const pricedTokens = state.hello.symbols
      .map((info) => info.symbol)
      .filter((token) => state.close(token) !== null);

    const gatherScores = (): Map<string, number> => {
      const collected = new Map<string, number>();
      for (const token of pricedTokens) {
        const score = tokenScore(token);
        if (score !== null) collected.set(token, score);
      }
      return collected;
    };

    let plannedBuys: DeferredBuy[] = [];

    if (!bookOpened) {
      // Opening book: use scored weights when every priced token
      // has a score, otherwise fall back to equal weights.
      bookOpened = true;
      const scores = gatherScores();
      const weights =
        pricedTokens.length > 0 && scores.size === pricedTokens.length
          ? targetWeights(state, scores)
          : new Map(
              pricedTokens.map((token) => [
                token,
                INVESTED_SHARE / Math.max(1, pricedTokens.length),
              ]),
            );
      plannedBuys = [...weights].map(([token, weight]) => ({
        token,
        dollars: weight * equity,
      }));
    } else if (deferredBuys !== null) {
      // Yesterday's sells funded these buys. If they waited past
      // the TTL, the prices behind them are stale: drop them and
      // let the next scheduled rebalance decide afresh.
      if (barIndex - deferredSinceBar <= DEFERRED_BUY_TTL) {
        plannedBuys = deferredBuys;
      }
      deferredBuys = null;
      deferredSinceBar = -1;
    } else if (
      barIndex >= restingUntilBar &&
      barIndex >= REBALANCE_EVERY &&
      barIndex % REBALANCE_EVERY === 0
    ) {
      const scores = gatherScores();
      if (scores.size > 0) {
        const desired = targetWeights(state, scores);

        // Exit anything no longer in the target set.
        for (const token of state.positions.keys()) {
          if (!desired.has(token)) queueSell(token, 1);
        }

        // Move toward targets, but only outside the no-trade band.
        for (const [token, target] of desired) {
          const currentShare = positionValue(token) / equity;
          const gap = target - currentShare;
          if (gap > NO_TRADE_BAND) {
            plannedBuys.push({ token, dollars: gap * equity });
          } else if (gap < -NO_TRADE_BAND && currentShare > 0) {
            queueSell(token, Math.min(0.95, -gap / currentShare));
          }
        }

        // Late forced rotation: if the band kept the book quiet
        // and the trade floor is at risk, rotate a small slice
        // from the strongest token into the weakest.
        const tradeFloorAtRisk =
          barIndex >= 44 &&
          filledOrders + submittedOrders < 8 &&
          plannedBuys.length === 0 &&
          outgoing.length === 0;
        if (tradeFloorAtRisk) {
          const ranking = [...scores].sort((a, b) => a[1] - b[1]);
          const weakest = ranking[0]?.[0];
          const strongest = ranking[ranking.length - 1]?.[0];
          if (weakest && strongest && weakest !== strongest) {
            plannedBuys = [
              { token: weakest, dollars: FORCED_ROTATION_SHARE * equity },
            ];
            const strongestShare = positionValue(strongest) / equity;
            if (strongestShare > 0.03) {
              queueSell(strongest, FORCED_ROTATION_SHARE / strongestShare);
            }
          }
        }

        // Sells settle first; buys they fund wait one bar.
        if (outgoing.length > 0 && plannedBuys.length > 0) {
          deferredBuys = plannedBuys;
          deferredSinceBar = barIndex;
          plannedBuys = [];
        }
      }
    }

    // Size buys against haircut cash so the final order in a
    // batch is not planned against money settlement will shrink.
    let spendableCash = toDollars(state.cash) * CASH_HAIRCUT;
    const weightCap = state.hello.caps.max_weight_bps / 10000 - CAP_SAFETY_GAP;
    const totalPlanned = plannedBuys.reduce(
      (sum, buy) => sum + Math.max(0, buy.dollars),
      0,
    );
    const shrinkFactor =
      totalPlanned > spendableCash && totalPlanned > 0
        ? spendableCash / totalPlanned
        : 1;

    for (const buy of plannedBuys) {
      if (outgoing.length >= orderLimit) break;
      if (alreadySelling.has(buy.token)) continue;

      const capRoom = weightCap * equity - positionValue(buy.token);
      const spend = Math.min(buy.dollars * shrinkFactor, spendableCash, capRoom);
      if (!isUsableNumber(spend)) continue;

      // Dust guard: once the book exists, skip tiny top-ups whose
      // fee plus impact would cost more than the tilt they buy.
      if (state.positions.size > 0 && spend < DUST_SHARE * equity) continue;

      const notionalUnits = BigInt(Math.floor(spend * 10 ** quoteScale));
      if (notionalUnits < minimumNotional) continue;

      outgoing.push({
        side: 'buy',
        symbol: buy.token,
        notional_quote_units: notionalUnits,
        max_slippage_bps: SLIPPAGE_BPS,
      });
      spendableCash -= toDollars(notionalUnits);
    }

    return finish(outgoing);
  },
});
