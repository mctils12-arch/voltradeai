import { useState, useEffect, useRef, type FormEvent } from "react";
import { getActiveTicker, setActiveTicker } from "@/lib/activeTicker";
import { extractErrorMessage } from "@/lib/errorText";
import { apiRequest } from "@/lib/queryClient";
import { headlineTarget, planProblem, priceWords as usd, taxShare, type PlanTarget } from "@/lib/tradePlan";
import { priceLine } from "@/lib/insightWords";
import { stripPictographs } from "@/lib/tradeWords";
import { Button, Explain, Figure, Group, Notice, Row, Segmented } from "@/components/house";
import "@/house.calc.css";

interface TradePlan {
  ticker: string; direction: string; entry: number; stop: number; stop_pct: number;
  per_share_risk: number; risk_amount: number; risk_pct: number; shares: number;
  position_value: number; account_pct: number; reward_risk: number | null;
  daily_vol_pct: number | null; targets: PlanTarget[]; notes: string[]; warnings: string[];
  live_price: number | null; live_price_day?: string | null;
}

const usd0 = (n: number) => n.toLocaleString("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 });
const pct = (n: number) => `${(n * 100).toFixed(1)}%`;
/** planner.py's notes and warnings, with its dashes read as full stops: "A — b" is "A. B". */
const sentence = (t: string) => stripPictographs(t).replace(/\s+\u2014\s+(\S)/g, (_, c: string) => `. ${c.toUpperCase()}`);

const DIRECTIONS = [{ id: "long", label: "Long (buy)" }, { id: "short", label: "Short (sell)" }] as const;

// Body
// 2026-10-29: the form is its own component so the cockpit can place it in a
// panel. With a `ticker` from the host (the cockpit's one look-up box) the
// form has no ticker field; with null it falls back to its own field, seeded
// from the Trade world's active symbol (lib/activeTicker). Either way a built
// plan writes the symbol back, so the cockpit's panels follow it.
export function PlannerBody({ ticker }: { ticker: string | null }) {
  const [ownTicker, setOwnTicker] = useState(() => getActiveTicker() ?? "");
  const symbol = ticker ?? ownTicker;
  const [account, setAccount] = useState("25000");
  const [riskPct, setRiskPct] = useState("1");
  const [entry, setEntry] = useState("");
  const [stop, setStop] = useState("");
  const [stopMult, setStopMult] = useState("2");
  const [direction, setDirection] = useState("long");
  const [targetPrice, setTargetPrice] = useState("");
  const [taxRate, setTaxRate] = useState("24");
  const [plan, setPlan] = useState<TradePlan | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // A new symbol from the host makes the plan and the per-share prices of the
  // old one wrong; account-level settings (size, risk, direction) carry over.
  useEffect(() => {
    setPlan(null); setError(null);
    setEntry(""); setStop(""); setTargetPrice("");
  }, [ticker]);

  // An answer still on its way for another symbol is dropped when it lands.
  const chosen = symbol.trim().toUpperCase();
  const asked = useRef(0);
  useEffect(() => {
    asked.current += 1;
    setPlan(null); setError(null); setBusy(false);
  }, [chosen]);

  async function buildPlan(e: FormEvent) {
    e.preventDefault();
    const t = chosen;
    const problem = t ? planProblem({ account, riskPct, entry, stop, stopMult, targetPrice, direction }) : "Enter a ticker.";
    if (problem) { setPlan(null); setError(problem); return; }
    setActiveTicker(t);
    const mine = (asked.current += 1);
    setBusy(true); setError(null);
    try {
      const payload: Record<string, string | number> = {
        ticker: t,
        account_value: parseFloat(account),
        risk_pct: parseFloat(riskPct) / 100,
        direction,
        stop_atr_mult: parseFloat(stopMult) || 2,
      };
      if (entry) payload.entry = parseFloat(entry);
      if (stop) payload.stop = parseFloat(stop);
      if (targetPrice) payload.target_price = parseFloat(targetPrice);
      const res = await apiRequest("POST", "/api/plan", payload);
      const data: TradePlan = await res.json();
      if (mine !== asked.current) return;
      setPlan(data);
    } catch (e) {
      if (mine !== asked.current) return;
      setPlan(null);
      setError(extractErrorMessage(e, "The plan could not be worked out right now. Try again in a moment."));
    }
    setBusy(false);
  }

  const rate = taxShare(taxRate);
  const main = plan ? headlineTarget(plan.targets) : null;

  return (
    <div className="vt-h-work">
      <Group>
        <form noValidate onSubmit={buildPlan}>
          <div className="vt-h-form vt-h-calc" data-cols="4">
            {ticker === null && (
              <label className="vt-h-field">Ticker
                <input className="vt-h-input" placeholder="AAPL" value={ownTicker}
                  onChange={e => setOwnTicker(e.target.value.toUpperCase())} />
              </label>
            )}
            <div className="vt-h-field vt-h-span">
              <span>Direction</span>
              <Segmented<string> label="Direction" value={direction} onChange={setDirection} items={DIRECTIONS} />
            </div>
            <label className="vt-h-field">Account value ($)
              <input className="vt-h-input" type="number" value={account} onChange={e => setAccount(e.target.value)} />
            </label>
            <label className="vt-h-field">Risk per trade (%)
              <input className="vt-h-input" type="number" step="0.25" value={riskPct} onChange={e => setRiskPct(e.target.value)} />
            </label>
            <label className="vt-h-field">Entry ($), blank for live
              <input className="vt-h-input" type="number" placeholder="Last price" value={entry} onChange={e => setEntry(e.target.value)} />
            </label>
            <label className="vt-h-field">Stop ($), blank for auto
              <input className="vt-h-input" type="number" placeholder="From volatility" value={stop} onChange={e => setStop(e.target.value)} />
            </label>
            <label className="vt-h-field">Auto stop, in daily moves
              <input className="vt-h-input" type="number" step="0.5" value={stopMult} onChange={e => setStopMult(e.target.value)} />
            </label>
            <label className="vt-h-field">Target ($), optional
              <input className="vt-h-input" type="number" placeholder="Or 1R, 2R, 3R" value={targetPrice} onChange={e => setTargetPrice(e.target.value)} />
            </label>
          </div>
          <div className="vt-h-bar vt-h-act">
            <Button kind="primary" type="submit" disabled={busy}>
              {busy ? "Planning…" : ticker ? `Build ${ticker} trade plan` : "Build trade plan"}
            </Button>
          </div>
        </form>
        {error && <Notice tone="bad" title="No plan was built">{error}</Notice>}
      </Group>

      {plan && (
        <>
          <Group title="Your plan">
            {plan.warnings.length > 0 && (
              <Notice tone="warn" title={plan.warnings.length > 1 ? "Warnings" : "Warning"}>
                {plan.warnings.map((w, i) => <div key={i}>{sentence(w)}</div>)}
              </Notice>
            )}
            <p className="vt-h-lead" style={{ marginTop: 0 }}>
              {plan.direction === "long" ? "Buy" : "Short"} {plan.shares} {plan.ticker} at about {usd(plan.entry)}, with
              a stop at {usd(plan.stop)}{main ? <> and {main.own ? "your" : "a"} target of {usd(main.price)} ({main.r}R)</> : null}.
            </p>
            <p className="vt-h-note" style={{ marginTop: 4 }}>
              Place this yourself with your broker. This page only plans and never places trades.
            </p>
            <div className="vt-h-ledger vt-h-after">
              <Row label="Last trade" value={plan.live_price == null ? "Not available" : priceLine(plan.live_price, plan.live_price_day)} />
              <Row label="Entry" value={usd(plan.entry)} />
              <Row label="Stop-loss" value={`${usd(plan.stop)} (${pct(plan.stop_pct)})`} />
              <Row label="Shares" value={plan.shares} />
              <Row label="Position, share of account" value={`${usd0(plan.position_value)} (${pct(plan.account_pct)})`} />
              <Row label="Risk if stopped" value={usd(plan.risk_amount)} />
            </div>
          </Group>

          {main && <Group title="Price targets">
            <div className="vt-h-scroll">
              <table className="vt-h-table">
                <thead>
                  <tr><th>Target</th><th>Price</th><th>Move</th><th>Gain</th><th>After tax{rate == null ? "" : ` (${taxRate}%)`}</th></tr>
                </thead>
                <tbody>
                  {plan.targets.map((t, i) => (
                    <tr key={i}>
                      <td>{t.own ? `Yours, ${t.r}R` : `${t.r}R`}</td>
                      <td>{usd(t.price)}</td>
                      <td>{pct(t.gain_pct)}</td>
                      <td><Figure tone={t.total_gain > 0 ? "good" : undefined}>{usd0(t.total_gain)}</Figure></td>
                      <td>{rate == null ? "–" : usd0(t.total_gain * (1 - rate))}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="vt-h-bar vt-h-act">
              <label className="vt-h-field">Estimated tax rate on gains (%)
                <input className="vt-h-input vt-h-short" type="number" value={taxRate} onChange={e => setTaxRate(e.target.value)} />
              </label>
              <span className="vt-h-note vt-h-grow">
                {rate == null ? "Enter a rate from 0 to 100 to see the gain after tax." : "Enter your real rate here. The Taxes tab can estimate it."}
              </span>
            </div>
            {plan.reward_risk != null && (
              <div className="vt-h-ledger vt-h-after">
                <Row label="Reward to risk at the primary target" value={`about ${plan.reward_risk}:1`} />
                {plan.daily_vol_pct != null && <Row label="Daily volatility" value={`about ${(plan.daily_vol_pct * 100).toFixed(1)}%`} />}
              </div>
            )}
            <Explain>
              <p><b>R</b> is the distance from the entry to the stop. A 2R target is twice that distance on the winning side.</p>
              <p><b>Primary target</b> is the target you entered, or 2R when you left it blank.</p>
            </Explain>
          </Group>}

          {plan.notes.length > 0 && (
            <div className="vt-h-legal">
              {plan.notes.map((n, i) => <div key={i}>{sentence(n)}</div>)}
            </div>
          )}
        </>
      )}
    </div>
  );
}

// Page
export default function PlannerPage() {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16, maxWidth: 1000 }}>
      <div>
        <h2 className="vt-h-title" style={{ fontSize: 18 }}>Trade planner</h2>
        <p className="vt-h-body">
          Plan a trade before you buy. It suggests a stop from volatility, sizes the position to your risk
          and lays out price targets. You place the trade yourself: this never executes anything.
        </p>
      </div>
      <PlannerBody ticker={null} />
    </div>
  );
}
