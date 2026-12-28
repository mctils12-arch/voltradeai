import { useState } from "react";
import MarketingPage from "./_MarketingPage";

const CONTACT_EMAIL = "hello@voltradeai.com";

export default function ContactPage() {
  const [submitted, setSubmitted] = useState(false);

  function handleSubmit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = e.currentTarget;
    const name = (form.elements.namedItem("name") as HTMLInputElement).value;
    const email = (form.elements.namedItem("email") as HTMLInputElement).value;
    const message = (form.elements.namedItem("message") as HTMLTextAreaElement).value;
    // There is no server route: this only opens the visitor's mail app with the
    // message filled in. The form stays on the page, so nothing typed is lost.
    const subject = encodeURIComponent(`VolTradeAI contact form — ${name}`);
    const body = encodeURIComponent(`From: ${name} <${email}>\n\n${message}`);
    window.location.href = `mailto:${CONTACT_EMAIL}?subject=${subject}&body=${body}`;
    setSubmitted(true);
  }

  return (
    <MarketingPage
      title="Contact"
      subtitle="Questions, feedback, partnerships, press — get in touch."
    >
      {/* Quick contact options */}
      <section style={{
        display: "grid",
        gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
        gap: 16,
        marginBottom: 56,
      }}>
        <ContactCard
          label="Email"
          email={CONTACT_EMAIL}
          desc="Product questions, account or billing issues, press and partnerships."
        />
      </section>

      {/* Optional message form (mailto-backed for now) */}
      <section style={{ marginBottom: 32 }}>
        <h2 style={{ fontSize: 22, fontWeight: 600, marginBottom: 16, letterSpacing: "-0.01em" }}>
          Or send a message
        </h2>
        {submitted && (
          <div role="status" style={{
            marginBottom: 16,
            padding: 24,
            background: "rgba(74,222,128,0.08)",
            border: "1px solid rgba(74,222,128,0.3)",
            borderRadius: 12,
            color: "#4ade80",
            fontSize: 15,
          }}>
            Your mail app should have opened with your message in it. The message
            is sent from there, so press send in your mail app. If nothing opened,
            copy this address and write to us: {CONTACT_EMAIL}
          </div>
        )}
        <form onSubmit={handleSubmit} style={{ display: "flex", flexDirection: "column", gap: 14, maxWidth: 600 }}>
          <input
            type="text"
            name="name"
            placeholder="Your name"
            required
            style={inputStyle}
          />
          <input
            type="email"
            name="email"
            placeholder="you@email.com"
            required
            style={inputStyle}
          />
          <textarea
            name="message"
            placeholder="What's on your mind?"
            required
            rows={6}
            style={{ ...inputStyle, resize: "vertical", fontFamily: "inherit" }}
          />
          <button
            type="submit"
            style={{
              alignSelf: "flex-start",
              padding: "12px 24px",
              background: "#4d9fff",
              color: "#0a1628",
              border: "none",
              borderRadius: 8,
              fontWeight: 600,
              fontSize: 15,
              cursor: "pointer",
              fontFamily: "inherit",
            }}
          >
            Open in your mail app →
          </button>
        </form>
      </section>
    </MarketingPage>
  );
}

function ContactCard({ label, email, desc }: { label: string; email: string; desc: string }) {
  return (
    <a href={`mailto:${email}`} style={{
      display: "block",
      padding: 20,
      background: "rgba(15,29,51,0.4)",
      border: "1px solid rgba(120,165,220,0.16)",
      borderRadius: 12,
      textDecoration: "none",
      transition: "border-color 0.15s, background 0.15s",
    }}
    onMouseEnter={(e) => {
      (e.currentTarget as HTMLAnchorElement).style.borderColor = "rgba(77,159,255,0.4)";
      (e.currentTarget as HTMLAnchorElement).style.background = "rgba(20,37,67,0.6)";
    }}
    onMouseLeave={(e) => {
      (e.currentTarget as HTMLAnchorElement).style.borderColor = "rgba(120,165,220,0.16)";
      (e.currentTarget as HTMLAnchorElement).style.background = "rgba(15,29,51,0.4)";
    }}>
      <div style={{ fontFamily: "Geist Mono, monospace", fontSize: 11, letterSpacing: "0.16em", color: "#6680a0", textTransform: "uppercase", marginBottom: 6 }}>
        {label}
      </div>
      <div style={{ fontSize: 16, fontWeight: 600, color: "#4d9fff", marginBottom: 6 }}>
        {email}
      </div>
      <div style={{ fontSize: 13, color: "#b3c2d8" }}>
        {desc}
      </div>
    </a>
  );
}

const inputStyle: React.CSSProperties = {
  padding: "12px 16px",
  background: "rgba(5,10,19,0.6)",
  border: "1px solid rgba(120,165,220,0.16)",
  borderRadius: 8,
  color: "#eef3fb",
  fontSize: 15,
  outline: "none",
};
