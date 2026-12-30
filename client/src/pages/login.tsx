import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { queryClient } from "@/lib/queryClient";
import { NAME_MAX, newPasswordProblem, PASSWORD_MIN } from "@/lib/account";
import { surfacePixelRatio } from "@/lib/deviceTier";
import { resetAnswer } from "@/lib/signInWords";
import { coverRect, lampLight, NARROW, WIDE, windowDark, type CityPicture } from "@/lib/nightCity";
import wideCity from "@/assets/night-city-wide.webp";
import narrowCity from "@/assets/night-city-narrow.webp";
import "../signin.css";

interface LoginProps {
  onLogin?: () => void;
  /** Shown above the form, e.g. "Your session expired — sign in again". */
  notice?: string | null;
  /** One line under the heading: why a visitor who opened the map is here. */
  intro?: string | null;
  /** Open on "Create an account" (the front page's button). */
  create?: boolean;
}

const WIDE_FROM = 900; // px, the same step as signin.css

/** The city's own small movements, drawn four times a second over the still picture. */
function CityLights() {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current, ctx = canvas?.getContext("2d");
    if (!canvas || !ctx || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    let w = 0, h = 0, pic: CityPicture = WIDE, at = coverRect({ w: 1, h: 1 }, WIDE, 1, 1);
    const fit = () => {
      const dpr = surfacePixelRatio(), box = canvas.getBoundingClientRect(), wide = window.innerWidth >= WIDE_FROM;
      w = box.width; h = box.height; pic = wide ? WIDE : NARROW;
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      at = coverRect({ w, h }, pic, wide ? 1 : 0.5, wide ? 1 : 0); // object-position in signin.css
    };
    const draw = () => {
      if (document.hidden) return;
      const t = performance.now() / 1000;
      ctx.clearRect(0, 0, w, h);
      pic.windows.forEach(([x, y, ww, wh, dark], i) => {
        const d = windowDark(i, t);
        if (!d) return;
        ctx.globalAlpha = d; ctx.fillStyle = dark;
        ctx.fillRect(at.x + (x / 1e4) * at.w, at.y + (y / 1e4) * at.h, (ww / 1e4) * at.w, (wh / 1e4) * at.h);
      });
      pic.lamps.forEach(([x, y], i) => {
        const b = lampLight(i, t), px = at.x + (x / 1e4) * at.w, py = at.y + (y / 1e4) * at.h, r = Math.max(4, at.h * 0.009);
        if (!b) return;
        const g = ctx.createRadialGradient(px, py, 0, px, py, r);
        g.addColorStop(0, "rgba(255,120,110,1)"); g.addColorStop(0.22, "rgba(255,70,64,0.8)"); g.addColorStop(1, "rgba(255,50,50,0)");
        ctx.globalAlpha = b; ctx.fillStyle = g;
        ctx.fillRect(px - r, py - r, r * 2, r * 2);
      });
      ctx.globalAlpha = 1;
    };
    fit(); draw();
    const seen = new ResizeObserver(() => { fit(); draw(); });
    seen.observe(canvas);
    const timer = window.setInterval(draw, 120);
    return () => { window.clearInterval(timer); seen.disconnect(); };
  }, []);
  return <canvas ref={ref} />;
}

function Field({ label, aside, ...input }: { label: string; aside?: ReactNode } & React.InputHTMLAttributes<HTMLInputElement>) {
  const [shown, setShown] = useState(false);
  const secret = input.type === "password";
  return (
    <div className="vt-signin-field">
      <div><label htmlFor={`signin-${input.name}`}>{label}</label>{aside}</div>
      <div className="vt-signin-box">
        <input id={`signin-${input.name}`} required {...input} type={secret && shown ? "text" : input.type} />
        {secret && <button type="button" aria-pressed={shown} aria-label={shown ? "Hide password" : "Show password"} onClick={() => setShown(!shown)}>{shown ? "Hide" : "Show"}</button>}
      </div>
    </div>
  );
}

const TITLES = { login: "Sign in", signup: "Create your account", reset: "Reset your password", "reset-confirm": "Choose a new password" } as const;

export default function LoginPage({ onLogin, notice, intro, create }: LoginProps) {
  const [name, setName] = useState("");
  const [keep, setKeep] = useState(true); // "Keep me signed in": 30 days on this device (server/accountSession.ts)
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [resetSent, setResetSent] = useState(false);
  const [signupSuccess, setSignupSuccess] = useState(false);
  const [resetComplete, setResetComplete] = useState(false);

  // Check if URL has a reset token (Bug 18: move to state)
  const urlParams = new URLSearchParams(window.location.search);
  const [resetToken, setResetToken] = useState<string | null>(urlParams.get("token"));
  const [mode, setMode] = useState<"login" | "reset" | "signup" | "reset-confirm">(resetToken ? "reset-confirm" : create ? "signup" : "login");

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      const res = await fetch("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email, password, keep }),
        credentials: "include",
      });
      const data = await res.json();
      if (data.ok) {
        queryClient.invalidateQueries({ queryKey: ["/api/auth/me"] });
        onLogin?.();
      } else {
        setError(!data.error || data.error === "Invalid credentials" ? "That email and password don't match an account." : data.error);
      }
    } catch {
      setError("Connection failed");
    }
    setLoading(false);
  };

  const handleReset = async (e: FormEvent) => {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      const res = await fetch("/api/auth/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email }),
        credentials: "include",
      });
      const answer = resetAnswer(res.ok, await res.json());
      if (answer.sent) {
        setResetSent(true);
      } else {
        setError(answer.error);
      }
    } catch {
      setError("Reset failed");
    }
    setLoading(false);
  };

  const handleSignup = async (e: FormEvent) => {
    e.preventDefault();
    setError("");
    const bad = newPasswordProblem(password, password);
    if (bad) { setError(bad); return; }
    setLoading(true);
    try {
      const res = await fetch("/api/auth/register", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email, password, name }),
        credentials: "include",
      });
      const data = await res.json();
      if (data.ok) {
        // Auto-login after registration
        const loginRes = await fetch("/api/auth/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email, password, keep }),
          credentials: "include",
        });
        const loginData = await loginRes.json();
        if (loginData.ok) {
          queryClient.invalidateQueries({ queryKey: ["/api/auth/me"] });
          onLogin?.();
        } else {
          setSignupSuccess(true);
          setMode("login");
        }
      } else {
        setError(data.error || "Registration failed");
      }
    } catch {
      setError("Connection failed");
    }
    setLoading(false);
  };

  const handleResetConfirm = async (e: FormEvent) => {
    e.preventDefault();
    setError("");
    const bad = newPasswordProblem(newPassword, newPassword);
    if (bad) { setError(bad); return; }
    setLoading(true);
    try {
      const res = await fetch("/api/auth/reset-confirm", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ token: resetToken, newPassword }),
        credentials: "include",
      });
      const data = await res.json();
      if (data.ok) {
        setResetComplete(true);
        // Clear the token from URL
        window.history.replaceState({}, "", window.location.pathname);
        setResetToken(null);
      } else {
        setError(data.error || "This link may have expired. Ask for a new one.");
      }
    } catch {
      setError("Connection failed");
    }
    setLoading(false);
  };

  const go = (to: typeof mode) => { setMode(to); setError(""); setResetSent(false); setPassword(""); };
  const wide = <source media={`(min-width: ${WIDE_FROM}px)`} srcSet={wideCity} width={WIDE.width} height={WIDE.height} />;
  const emailField = <Field label="Email" name="email" type="email" autoComplete="email" inputMode="email" value={email} onChange={(e) => setEmail(e.target.value)} />;
  const keepRow = (
    <label className="vt-signin-keep">
      <input type="checkbox" checked={keep} onChange={(e) => setKeep(e.target.checked)} />
      Keep me signed in on this device
    </label>
  );
  const problem = error && <p className="vt-signin-bad" role="alert">{error}</p>;
  const send = (idle: string, busy: string) => <button type="submit" className="vt-signin-go" disabled={loading}>{loading ? busy : idle}</button>;
  const done = mode === "reset" ? resetSent : mode === "reset-confirm" && resetComplete;

  return (
    <div className="vt-signin" data-mode={mode}>
      <div className="vt-signin-city" aria-hidden="true">
        <picture>{wide}<img src={narrowCity} width={NARROW.width} height={NARROW.height} alt="" decoding="async" /></picture>
        <CityLights />
      </div>
      <header><a href="/" aria-label="VolTradeAI front page">vol<span>trade</span><span>/AI</span></a></header>
      <main>
        <h1>{done && mode === "reset" ? "Check your email" : done ? "Password changed" : TITLES[mode]}</h1>
        {notice && mode === "login" && <p className="vt-signin-notice" role="status" data-vt-session-expired>{notice}</p>}
        {intro && !notice && (mode === "login" || mode === "signup") && <p>{intro}</p>}
        {signupSuccess && mode === "login" && <p className="vt-signin-ok" role="status">Your account is ready. Sign in below.</p>}

        {mode === "login" && (
          <form onSubmit={handleSubmit}>
            {emailField}
            <Field label="Password" name="password" type="password" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)}
              aside={<button type="button" onClick={() => go("reset")}>Forgot password?</button>} />
            {keepRow}
            {problem}
            {send("Sign in", "Signing in")}
          </form>
        )}
        {mode === "signup" && (
          <form onSubmit={handleSignup}>
            <Field label="Name" name="name" type="text" autoComplete="name" maxLength={NAME_MAX} value={name} onChange={(e) => setName(e.target.value)} />
            {emailField}
            <Field label="Password" name="new-password" type="password" autoComplete="new-password" value={password} onChange={(e) => setPassword(e.target.value)}
              aside={<span>{PASSWORD_MIN} characters or more</span>} />
            {keepRow}
            {problem}
            {send("Create account", "Creating your account")}
            <p className="vt-signin-small">By creating an account you agree to the <a href="/terms" target="_blank" rel="noreferrer">Terms</a>.</p>
          </form>
        )}
        {mode === "reset" && (resetSent
          ? <p>If {email} has an account, a link to choose a new password is on its way.</p>
          : (
            <form onSubmit={handleReset}>
              <p>We'll email you a link to choose a new one.</p>
              {emailField}
              {problem}
              {send("Send the link", "Sending")}
            </form>
          ))}
        {mode === "reset-confirm" && (resetComplete
          ? <button type="button" className="vt-signin-go" onClick={() => { go("login"); setResetComplete(false); setNewPassword(""); }}>Sign in</button>
          : (
            <form onSubmit={handleResetConfirm}>
              <Field label="New password" name="new-password" type="password" autoComplete="new-password" value={newPassword} onChange={(e) => setNewPassword(e.target.value)}
                aside={<span>{PASSWORD_MIN} characters or more</span>} />
              {problem}
              {send("Save new password", "Saving")}
            </form>
          ))}

        <p className="vt-signin-other">
          {mode === "login" ? <>New here? <button type="button" onClick={() => go("signup")}>Create an account</button></>
            : mode === "signup" ? <>Already have an account? <button type="button" onClick={() => go("login")}>Sign in</button></>
            : !done || mode === "reset" ? <button type="button" onClick={() => go("login")}>Back to sign in</button> : null}
        </p>
      </main>
      <small>Uptown Charlotte, from our 3D map</small>
    </div>
  );
}
