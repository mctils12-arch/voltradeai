import { useState } from "react";
import { Plus, Trash2 } from "lucide-react";
import { apiRequest } from "@/lib/queryClient";
import { extractErrorMessage } from "@/lib/errorText";
import { STATES, STATE_RATES_AS_OF, stateListWord, stateNote } from "@/lib/stateTax";
import { countedTrades, incomeToFix, tradesToFix, uncertainTrades } from "@/lib/taxTrades";
import { stripPictographs } from "@/lib/tradeWords";
import { Button, Group, Notice, Row } from "@/components/house";
import "@/house.calc.css";

// Types
type Account =
  | "taxable" | "roth_ira" | "traditional_ira" | "roth_401k"
  | "traditional_401k" | "hsa";

interface TradeRow {
  symbol: string;
  account: Account;
  buy_date: string;
  sell_date: string;
  proceeds: string;
  cost_basis: string;
}

interface TaxResult {
  tax_year: number;
  filing_status: string;
  ordinary_income: number;
  taxable_ordinary_income: number;
  marginal_rate: number;
  short_term_gain: number;
  long_term_gain: number;
  sheltered_gain: number;
  wash_sale_disallowed: number;
  federal_st_tax: number;
  federal_lt_tax: number;
  niit: number;
  state_tax: number;
  se_tax: number;
  total_tax: number;
  effective_rate_on_gains: number;
  after_tax_gain: number;
  notes: string[];
  flags: string[];
}

const FILING = [
  { id: "single", label: "Single" },
  { id: "mfj", label: "Married filing jointly" },
  { id: "hoh", label: "Head of household" },
  { id: "mfs", label: "Married filing separately" },
];

const ACCOUNTS: { id: Account; label: string; sheltered: boolean }[] = [
  { id: "taxable", label: "Taxable", sheltered: false },
  { id: "roth_ira", label: "Roth IRA", sheltered: true },
  { id: "traditional_ira", label: "Traditional IRA", sheltered: true },
  { id: "roth_401k", label: "Roth 401(k)", sheltered: true },
  { id: "traditional_401k", label: "Traditional 401(k)", sheltered: true },
  { id: "hsa", label: "HSA", sheltered: true },
];

const usd = (n: number) =>
  n.toLocaleString("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 });
const pct = (n: number) => `${(n * 100).toFixed(1)}%`;

const emptyTrade = (): TradeRow => ({
  symbol: "", account: "taxable", buy_date: "", sell_date: "", proceeds: "", cost_basis: "",
});

// Body
// 2026-10-29: the estimator (profile, trades, result) is its own component so
// a cockpit panel can mount it without the page header; the page below is
// header + body. The 1000px cap belongs to the page — the host sizes a body.
export function TaxesBody() {
  const [status, setStatus] = useState("single");
  const [state, setState] = useState("");
  const [stateRate, setStateRate] = useState("0");
  const [stateQuery, setStateQuery] = useState("");
  const [showStates, setShowStates] = useState(false);

  const stateMatches = (() => {
    const q = stateQuery.trim().toLowerCase();
    const list = !q
      ? STATES
      : STATES.filter(s => s.code.toLowerCase().startsWith(q) || s.name.toLowerCase().includes(q));
    return list.slice(0, 8);
  })();
  const pickState = (s: { code: string; name: string; rate: number }) => {
    setState(s.code);
    setStateQuery(s.code);
    setStateRate(String(s.rate));
    setShowStates(false);
  };
  const [w2, setW2] = useState("");
  const [inc1099, setInc1099] = useState("");
  const [other, setOther] = useState("");
  const [trades, setTrades] = useState<TradeRow[]>([emptyTrade()]);
  const [result, setResult] = useState<TaxResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [uncertain, setUncertain] = useState<string | null>(null);
  // The figures shown belong to these inputs; anything changed since is said.
  const inputs = JSON.stringify([status, state, stateRate, w2, inc1099, other, trades]);
  const [resultFor, setResultFor] = useState("");

  const setTrade = (i: number, patch: Partial<TradeRow>) =>
    setTrades(ts => ts.map((t, idx) => (idx === i ? { ...t, ...patch } : t)));
  const addTrade = () => setTrades(ts => [...ts, emptyTrade()]);
  const removeTrade = (i: number) => setTrades(ts => ts.filter((_, idx) => idx !== i));

  async function calculate() {
    setError(null);
    const toFix = incomeToFix({ w2, inc1099, stateRate }) ?? tradesToFix(trades);
    if (toFix) { setResult(null); setError(toFix); return; }
    setBusy(true);
    try {
      const payload = {
        profile: {
          filing_status: status,
          state,
          state_rate: (parseFloat(stateRate) || 0) / 100,
          w2_income: parseFloat(w2) || 0,
          income_1099: parseFloat(inc1099) || 0,
          other_income: parseFloat(other) || 0,
        },
        trades: countedTrades(trades)
          .map(t => ({
            symbol: t.symbol.trim(),
            account: t.account,
            buy_date: t.buy_date,
            sell_date: t.sell_date,
            proceeds: parseFloat(t.proceeds) || 0,
            cost_basis: parseFloat(t.cost_basis) || 0,
          })),
      };
      const res = await apiRequest("POST", "/api/tax/estimate", payload);
      setResult(await res.json());
      setResultFor(inputs);
      setUncertain(uncertainTrades(trades));
    } catch (e) {
      setResult(null); // the figures below would be for the inputs before this change
      setError(extractErrorMessage(e, "The estimate could not be worked out. Try again in a moment."));
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className="vt-h-work" noValidate onSubmit={e => { e.preventDefault(); if (!busy) void calculate(); }}>
      <Group title="Your profile">
        <div className="vt-h-form vt-h-calc">
          <label className="vt-h-field vt-h-span">Filing status
            <select className="vt-h-input" value={status} onChange={e => setStatus(e.target.value)}>
              {FILING.map(f => <option key={f.id} value={f.id}>{f.label}</option>)}
            </select>
          </label>
          {/* the list sits outside the label: a press inside a label would focus the field and open the list again */}
          <div className="vt-h-combo">
            <label className="vt-h-field">State
              <input
                className="vt-h-input"
                placeholder="Type a state…"
                value={stateQuery}
                onChange={e => {
                  const v = e.target.value;
                  setStateQuery(v);
                  setShowStates(true);
                  // Exact code/name match auto-fills the rate as you type.
                  const hit = STATES.find(s => s.code.toLowerCase() === v.trim().toLowerCase()
                    || s.name.toLowerCase() === v.trim().toLowerCase());
                  if (hit) { setState(hit.code); setStateRate(String(hit.rate)); }
                  else if (state) { setState(""); setStateRate("0"); } // half a name is no state, and the rate belonged to the one just cleared
                }}
                onFocus={() => setShowStates(true)}
                onBlur={() => setTimeout(() => setShowStates(false), 150)}
              />
            </label>
            {showStates && stateMatches.length > 0 && (
              <div className="vt-h-combo-list">
                {stateMatches.map(s => (
                  <div key={s.code} onMouseDown={() => pickState(s)}>
                    <span>{s.name} ({s.code})</span>
                    <span>{stateListWord(s)}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
          <label className="vt-h-field">State rate (%)
            <input className="vt-h-input" type="number" value={stateRate} onChange={e => setStateRate(e.target.value)} />
          </label>
          <label className="vt-h-field">W-2 income ($)
            <input className="vt-h-input" type="number" placeholder="0" value={w2} onChange={e => setW2(e.target.value)} />
          </label>
          <label className="vt-h-field">1099, self-employed ($)
            <input className="vt-h-input" type="number" placeholder="0" value={inc1099} onChange={e => setInc1099(e.target.value)} />
          </label>
          <label className="vt-h-field">Other income ($)
            <input className="vt-h-input" type="number" placeholder="0" value={other} onChange={e => setOther(e.target.value)} />
          </label>
        </div>
        <p className="vt-h-note vt-h-after">Your income decides the rate on your gains, so fill it in. Picking a state fills in its top rate as of {STATE_RATES_AS_OF}. Most people pay less than the top rate, so change it if you know yours.</p>
        {stateNote(state) && <Notice>{stateNote(state)}</Notice>}
      </Group>

      <Group title="Realized trades">
        <table className="vt-h-table vt-h-trades">
          <thead>
            <tr><th>Symbol</th><th>Account</th><th>Buy date</th><th>Sell date</th><th>Proceeds</th><th>Cost basis</th><th></th></tr>
          </thead>
          <tbody>
            {trades.map((t, i) => {
              const name = (field: string) => `${field}, trade ${i + 1}`;
              return (
                <tr key={i}>
                  <td data-label="Symbol"><input className="vt-h-input" aria-label={name("Symbol")} value={t.symbol} onChange={e => setTrade(i, { symbol: e.target.value.toUpperCase() })} /></td>
                  <td data-label="Account">
                    <select className="vt-h-input" aria-label={name("Account")} value={t.account} onChange={e => setTrade(i, { account: e.target.value as Account })}>
                      {ACCOUNTS.map(a => <option key={a.id} value={a.id}>{a.label}</option>)}
                    </select>
                  </td>
                  <td data-label="Buy date"><input className="vt-h-input" type="date" aria-label={name("Buy date")} value={t.buy_date} onChange={e => setTrade(i, { buy_date: e.target.value })} /></td>
                  <td data-label="Sell date"><input className="vt-h-input" type="date" aria-label={name("Sell date")} value={t.sell_date} onChange={e => setTrade(i, { sell_date: e.target.value })} /></td>
                  <td data-label="Proceeds"><input className="vt-h-input" type="number" placeholder="0" aria-label={name("Proceeds")} value={t.proceeds} onChange={e => setTrade(i, { proceeds: e.target.value })} /></td>
                  <td data-label="Cost basis"><input className="vt-h-input" type="number" placeholder="0" aria-label={name("Cost basis")} value={t.cost_basis} onChange={e => setTrade(i, { cost_basis: e.target.value })} /></td>
                  <td className="vt-h-remove">
                    {trades.length > 1 && (
                      <Button kind="bare" onClick={() => removeTrade(i)} aria-label={`Remove trade ${i + 1}`}>
                        <Trash2 size={14} strokeWidth={1.75} aria-hidden="true" /><span className="vt-h-remove-word">Remove</span>
                      </Button>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
        <p className="vt-h-note vt-h-after">
          Only sales in 2026 count. Held more than a year is long-term, at a lower rate. Gains in a Roth, IRA or HSA are not taxed now.
          If you sold at a loss and bought the same stock within 30 days before or after, add that purchase too. For shares you still hold,
          enter the symbol, account and buy date, and leave the rest empty.
        </p>
        <div className="vt-h-bar vt-h-act">
          <Button kind="primary" type="submit" disabled={busy}>{busy ? "Calculating…" : "Estimate my taxes"}</Button>
          <Button onClick={addTrade}><Plus size={14} strokeWidth={1.75} aria-hidden="true" />Add trade</Button>
        </div>
        {error && <Notice tone="bad" title="No estimate was made">{error}</Notice>}
      </Group>

      {result && (
        <>
          <Group title="Estimated tax on gains">
            <div className="vt-h-verdict">{usd(result.total_tax)}</div>
            <div className="vt-h-ledger vt-h-after">
              <Row label="After-tax gain" value={usd(result.after_tax_gain)} tone={result.after_tax_gain > 0 ? "good" : result.after_tax_gain < 0 ? "bad" : undefined} />
              <Row label="Effective rate on gains" value={pct(result.effective_rate_on_gains)} />
            </div>
            {resultFor !== inputs && <Notice tone="warn">You changed something since this estimate. Press Estimate my taxes again.</Notice>}
            {uncertain && <Notice tone="warn">{uncertain}</Notice>}
            {result.flags.length > 0 && (
              <Notice tone="warn" title={result.flags.length > 1 ? "Warnings" : "Warning"}>
                {result.flags.map((f, i) => <div key={i}>{stripPictographs(f)}</div>)}
              </Notice>
            )}
          </Group>

          <Group title="Breakdown">
            <div className="vt-h-ledger">
              <Row label={`Short-term gain (top bracket reached: ${pct(result.marginal_rate)})`} value={usd(result.short_term_gain)} />
              <Row label="Federal tax on short-term" value={usd(result.federal_st_tax)} />
              <Row label="Long-term gain (0, 15 or 20%)" value={usd(result.long_term_gain)} />
              <Row label="Federal tax on long-term" value={usd(result.federal_lt_tax)} />
              <Row label="NIIT (3.8% surtax)" value={usd(result.niit)} />
              <Row label="State tax" value={usd(result.state_tax)} />
              {result.sheltered_gain !== 0 && <Row label="Sheltered in Roth, IRA or HSA (untaxed)" value={usd(result.sheltered_gain)} tone={result.sheltered_gain > 0 ? "good" : undefined} />}
              {result.se_tax !== 0 && <Row label="Self-employment tax (1099, estimated)" value={usd(result.se_tax)} />}
              {result.wash_sale_disallowed !== 0 && <Row label="Wash-sale losses not counted when sold" value={usd(result.wash_sale_disallowed)} />}
            </div>
          </Group>

          <div className="vt-h-legal">
            {result.notes.map((n, i) => <div key={i}>{stripPictographs(n)}</div>)}
          </div>
        </>
      )}
    </form>
  );
}

// Page
export default function TaxesPage() {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16, maxWidth: 1000 }}>
      <div>
        <h2 className="vt-h-title" style={{ fontSize: 18 }}>Tax estimator</h2>
        <p className="vt-h-body">
          Estimate the tax on your realized trades: short-term and long-term gains, NIIT, state tax, wash sales, and which
          gains are sheltered in a Roth, IRA or HSA. It uses 2026 federal brackets. This is an estimate for planning, not tax advice.
        </p>
      </div>
      <TaxesBody />
    </div>
  );
}
