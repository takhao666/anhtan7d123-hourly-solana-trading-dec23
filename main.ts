// Hourly Solana paper bot, Dec 23 edition (bars-replay/v1). Net PnL
// over a forward 72h window decides the rank and a prize needs beating
// equal-weight buy-and-hold, so the book stays ~99% invested and only
// the weights move. Every 4 bars each token is scored on its 4h/10h/20h
// log moves less a volatility charge; target weights lean against that
// score (trim what just ran, feed what just dipped), capped under the
// venue limit. A 2.5% no-trade band keeps fees and impact from eating
// the tilt, sells settle a bar before the buys they fund, a 15%
// drawdown halves the book for 10 bars (guardrail: 25%, >=8 trades),
// and a late forced rotation covers the trade floor if the band kept
// the book quiet. Deterministic: no clock, random, env or network.

import { runBars, type BarsState, type OrderInput } from './vendor/makefun-bars.ts';

const EXPOSURE = 0.99;
const EVERY = 4;
const TILT = 26;
const VOL_CHARGE = 0.45;
const BAND = 0.025;
const CAP_GAP = 0.005;
const DD_TRIP = 0.15;
const REST_BARS = 10;
const SLIP_BPS = 1200;

const history = new Map<string, number[]>();
let peak = 0;
let filled = 0;
let sent = 0;
let started = false;
let restUntil = -1;
let pendingBuys: { symbol: string; usd: number }[] | null = null;

function score(symbol: string): number | null {
  const s = history.get(symbol);
  if (!s || s.length < 5) return null;
  const last = s[s.length - 1]!;
  const move = (n: number) => Math.log(last / (s.length > n ? s[s.length - 1 - n]! : s[0]!));
  const drift = 0.5 * move(4) + 0.3 * move(10) + 0.2 * move(20);
  const tail = s.slice(-21);
  const rets: number[] = [];
  for (let i = 1; i < tail.length; i++) rets.push(Math.log(tail[i]! / tail[i - 1]!));
  let vol = 0.01;
  if (rets.length > 2) {
    const m = rets.reduce((a, r) => a + r, 0) / rets.length;
    vol = Math.sqrt(rets.reduce((a, r) => a + (r - m) ** 2, 0) / rets.length);
  }
  return drift - VOL_CHARGE * vol;
}

function targets(state: BarsState, scores: Map<string, number>): Map<string, number> {
  const cap = state.hello.caps.max_weight_bps / 10000 - CAP_GAP;
  const pull = new Map<string, number>();
  for (const [sym, sc] of scores) {
    pull.set(sym, Math.exp(-TILT * Math.max(-0.07, Math.min(0.07, sc))));
  }
  const out = new Map<string, number>();
  let open = [...pull.keys()];
  let left = EXPOSURE;
  while (open.length && left > 1e-9) {
    const total = open.reduce((a, s) => a + pull.get(s)!, 0);
    const share = (s: string) => (left * pull.get(s)!) / total;
    const capped = open.filter((s) => share(s) >= cap);
    if (!capped.length) {
      for (const s of open) out.set(s, share(s));
      break;
    }
    for (const s of capped) { out.set(s, cap); left -= cap; }
    open = open.filter((s) => !capped.includes(s));
  }
  return out;
}

await runBars({
  onBatch(state, batch) {
    for (const { symbol, price_scale } of state.hello.symbols) {
      const raw = state.close(symbol);
      if (raw === null) continue;
      const px = Number(raw) / 10 ** price_scale;
      if (!(px > 0)) continue;
      const s = history.get(symbol) ?? [];
      s.push(px);
      if (s.length > 200) s.shift();
      history.set(symbol, s);
    }
    filled += batch.fills.filter((f) => f.status === 'filled').length;
    if (state.warmingUp) return [];
    const bar = state.seq - state.warmupBars;
    const scale = state.hello.capital.quote_scale;
    const usd = (u: bigint) => Number(u) / 10 ** scale;
    const equity = usd(state.equity);
    if (bar < 0 || !(equity > 0)) return [];
    peak = Math.max(peak, equity);
    const dd = peak > 0 ? 1 - equity / peak : 0;
    const maxOrders = state.hello.caps.max_orders_per_bar;
    const minNotional = BigInt(state.hello.fees.min_notional_quote_units);
    const held = (sym: string) => {
      const p = state.positions.get(sym);
      return p ? usd(state.value(sym, p.qty)) : 0;
    };
    const orders: OrderInput[] = [];
    const selling = new Set<string>();
    const sell = (sym: string, frac: number) => {
      const p = state.positions.get(sym);
      if (!p || selling.has(sym)) return;
      const qty = frac >= 0.999 ? p.qty : BigInt(Math.floor(Number(p.qty) * frac));
      if (qty <= 0n) return;
      selling.add(sym);
      orders.push({ side: 'sell', symbol: sym, qty, max_slippage_bps: SLIP_BPS });
    };
    const done = (list: OrderInput[]) => {
      const cut = list.slice(0, maxOrders);
      sent += cut.length;
      return cut;
    };

    if (dd > DD_TRIP && state.positions.size > 0 && bar >= restUntil) {
      for (const sym of state.positions.keys()) sell(sym, 0.5);
      restUntil = bar + REST_BARS;
      pendingBuys = null;
      return done(orders);
    }

    const priced = state.hello.symbols.map((s) => s.symbol).filter((s) => state.close(s) !== null);
    const collect = () => {
      const m = new Map<string, number>();
      for (const s of priced) { const v = score(s); if (v !== null) m.set(s, v); }
      return m;
    };

    let buys: { symbol: string; usd: number }[] = [];
    if (!started) {
      started = true;
      const scores = collect();
      const w = priced.length && scores.size === priced.length
        ? targets(state, scores)
        : new Map(priced.map((s) => [s, EXPOSURE / Math.max(1, priced.length)]));
      buys = [...w].map(([symbol, weight]) => ({ symbol, usd: weight * equity }));
    } else if (pendingBuys) {
      buys = pendingBuys;
      pendingBuys = null;
    } else if (bar >= restUntil && bar >= EVERY && bar % EVERY === 0) {
      const scores = collect();
      if (scores.size) {
        const want = targets(state, scores);
        for (const sym of state.positions.keys()) if (!want.has(sym)) sell(sym, 1);
        for (const [sym, target] of want) {
          const cur = held(sym) / equity;
          const gap = target - cur;
          if (gap > BAND) buys.push({ symbol: sym, usd: gap * equity });
          else if (gap < -BAND && cur > 0) sell(sym, Math.min(0.95, -gap / cur));
        }
        if (bar >= 48 && filled + sent < 8 && !buys.length && !orders.length) {
          const ranked = [...scores].sort((a, b) => a[1] - b[1]);
          const weak = ranked[0]?.[0];
          const strong = ranked[ranked.length - 1]?.[0];
          if (weak && strong && weak !== strong) {
            buys = [{ symbol: weak, usd: 0.02 * equity }];
            const sw = held(strong) / equity;
            if (sw > 0.03) sell(strong, 0.02 / sw);
          }
        }
        if (orders.length && buys.length) { pendingBuys = buys; buys = []; }
      }
    }

    let cash = usd(state.cash) * 0.995;
    const capW = state.hello.caps.max_weight_bps / 10000 - CAP_GAP;
    const planned = buys.reduce((a, b) => a + Math.max(0, b.usd), 0);
    const shrink = planned > cash && planned > 0 ? cash / planned : 1;
    for (const b of buys) {
      if (orders.length >= maxOrders || selling.has(b.symbol)) continue;
      const room = capW * equity - held(b.symbol);
      const spend = Math.min(b.usd * shrink, cash, room);
      if (!(spend > 0)) continue;
      // Dust guard: after the opening book, skip sub-0.4% top-ups whose
      // fee + impact would cost more than the tilt they buy.
      if (state.positions.size && spend < 0.004 * equity) continue;
      const units = BigInt(Math.floor(spend * 10 ** scale));
      if (units < minNotional) continue;
      orders.push({ side: 'buy', symbol: b.symbol, notional_quote_units: units, max_slippage_bps: SLIP_BPS });
      cash -= usd(units);
    }
    return done(orders);
  },
});
