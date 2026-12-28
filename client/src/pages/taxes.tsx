import { useState } from "react";
import { Plus, Trash2 } from "lucide-react";
import { apiRequest } from "@/lib/queryClient";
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

// State individual income tax — top marginal rate (2025 est.).
// Most states tax capital gains as ordinary income; user can override. No-income-
// tax states are 0. Estimates — verify for your situation.
const STATES: { code: string; name: string; rate: number }[] = [
  { code: "AL", name: "Alabama", rate: 5.0 }, { code: "AK", name: "Alaska", rate: 0 },
  { code: "AZ", name: "Arizona", rate: 2.5 }, { code: "AR", name: "Arkansas", rate: 3.9 },
  { code: "CA", name: "California", rate: 13.3 }, { code: "CO", name: "Colorado", rate: 4.4 },
  { code: "CT", name: "Connecticut", rate: 6.99 }, { code: "DE", name: "Delaware", rate: 6.6 },
  { code: "DC", name: "District of Columbia", rate: 10.75 }, { code: "FL", name: "Florida", rate: 0 },
  { code: "GA", name: "Georgia", rate: 5.39 }, { code: "HI", name: "Hawaii", rate: 11.0 },
  { code: "ID", name: "Idaho", rate: 5.8 }, { code: "IL", name: "Illinois", rate: 4.95 },
  { code: "IN", name: "Indiana", rate: 3.05 }, { code: "IA", name: "Iowa", rate: 3.8 },
  { code: "KS", name: "Kansas", rate: 5.7 }, { code: "KY", name: "Kentucky", rate: 4.0 },
  { code: "LA", name: "Louisiana", rate: 3.0 }, { code: "ME", name: "Maine", rate: 7.15 },
  { code: "MD", name: "Maryland", rate: 5.75 }, { code: "MA", name: "Massachusetts", rate: 5.0 },
  { code: "MI", name: "Michigan", rate: 4.25 }, { code: "MN", name: "Minnesota", rate: 9.85 },
  { code: "MS", name: "Mississippi", rate: 4.7 }, { code: "MO", name: "Missouri", rate: 4.8 },
  { code: "MT", name: "Montana", rate: 5.9 }, { code: "NE", name: "Nebraska", rate: 5.84 },
  { code: "NV", name: "Nevada", rate: 0 }, { code: "NH", name: "New Hampshire", rate: 0 },
  { code: "NJ", name: "New Jersey", rate: 10.75 }, { code: "NM", name: "New Mexico", rate: 5.9 },
  { code: "NY", name: "New York", rate: 10.9 }, { code: "NC", name: "North Carolina", rate: 4.5 },
  { code: "ND", name: "North Dakota", rate: 2.5 }, { code: "OH", name: "Ohio", rate: 3.5 },
  { code: "OK", name: "Oklahoma", rate: 4.75 }, { code: "OR", name: "Oregon", rate: 9.9 },
  { code: "PA", name: "Pennsylvania", rate: 3.07 }, { code: "RI", name: "Rhode Island", rate: 5.99 },
  { code: "SC", name: "South Carolina", rate: 6.4 }, { code: "SD", name: "South Dakota", rate: 0 },
  { code: "TN", name: "Tennessee", rate: 0 }, { code: "TX", name: "Texas", rate: 0 },
  { code: "UT", name: "Utah", rate: 4.55 }, { code: "VT", name: "Vermont", rate: 8.75 },
  { code: "VA", name: "Virginia", rate: 5.75 }, { code: "WA", name: "Washington", rate: 0 },
  { code: "WV", name: "West Virginia", rate: 4.82 }, { code: "WI", name: "Wisconsin", rate: 7.65 },
  { code: "WY", name: "Wyoming", rate: 0 },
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

  const setTrade = (i: number, patch: Partial<TradeRow>) =>
    setTrades(ts => ts.map((t, idx) => (idx === i ? { ...t, ...patch } : t)));
  const addTrade = () => setTrades(ts => [...ts, emptyTrade()]);
  const removeTrade = (i: number) => setTrades(ts => ts.filter((_, idx) => idx !== i));

  async function calculate() {
    setBusy(true);
    setError(null);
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
        trades: trades
          .filter(t => t.sell_date && (t.proceeds || t.cost_basis))
          .map(t => ({
            symbol: t.symbol || "—",
            account: t.account,
            buy_date: t.buy_date,
            sell_date: t.sell_date,
            proceeds: parseFloat(t.proceeds) || 0,
            cost_basis: parseFloat(t.cost_basis) || 0,
          })),
      };
      const res = await apiRequest("POST", "/api/tax/estimate", payload);
      setResult(await res.json());
    } catch (e: any) {
      setError(e?.message || "Calculation failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="vt-h-work">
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
                    <span>{s.rate === 0 ? "no tax" : `${s.rate}%`}</span>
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
        <p className="vt-h-note vt-h-after">Picking a state fills in its top rate. That rate is used until you change it.</p>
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
          Enter a sell date for a trade to be counted. Held more than 365 days is long-term, at a lower rate.
          Gains in a Roth, IRA or HSA are sheltered.
        </p>
        <div className="vt-h-bar vt-h-act">
          <Button kind="primary" onClick={calculate} disabled={busy}>{busy ? "Calculating…" : "Estimate my taxes"}</Button>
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
            {result.flags.length > 0 && (
              <Notice tone="warn" title={result.flags.length > 1 ? "Warnings" : "Warning"}>
                {result.flags.map((f, i) => <div key={i}>{stripPictographs(f)}</div>)}
              </Notice>
            )}
          </Group>

          <Group title="Breakdown">
            <div className="vt-h-ledger">
              <Row label={`Short-term gain (taxed at ${pct(result.marginal_rate)})`} value={usd(result.short_term_gain)} />
              <Row label="Federal tax on short-term" value={usd(result.federal_st_tax)} />
              <Row label="Long-term gain (0, 15 or 20%)" value={usd(result.long_term_gain)} />
              <Row label="Federal tax on long-term" value={usd(result.federal_lt_tax)} />
              <Row label="NIIT (3.8% surtax)" value={usd(result.niit)} />
              <Row label="State tax" value={usd(result.state_tax)} />
              {result.sheltered_gain !== 0 && <Row label="Sheltered in Roth, IRA or HSA (untaxed)" value={usd(result.sheltered_gain)} tone={result.sheltered_gain > 0 ? "good" : undefined} />}
              {result.se_tax !== 0 && <Row label="Self-employment tax (1099, estimated)" value={usd(result.se_tax)} />}
              {result.wash_sale_disallowed !== 0 && <Row label="Wash-sale losses disallowed" value={usd(result.wash_sale_disallowed)} />}
            </div>
          </Group>

          <div className="vt-h-legal">
            {result.notes.map((n, i) => <div key={i}>{stripPictographs(n)}</div>)}
          </div>
        </>
      )}
    </div>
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
