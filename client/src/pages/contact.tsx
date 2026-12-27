import { useState } from "react";
import { Button, Notice } from "@/components/house";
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
      subtitle="Questions, feedback, partnerships or press: get in touch."
    >
      <section className="vt-h-doc-part">
        <a className="vt-h-doc-mail" href={`mailto:${CONTACT_EMAIL}`}>
          <span>Email</span>
          <b>{CONTACT_EMAIL}</b>
          <span>Product questions, account or billing issues, press and partnerships.</span>
        </a>
      </section>

      {/* Optional message form (mailto-backed for now) */}
      <section className="vt-h-doc-part">
        <h2>Or send a message</h2>
        {submitted && (
          <div role="status">
            <Notice>
              Your mail app should have opened with your message in it. The message
              is sent from there, so press send in your mail app. If nothing opened,
              copy this address and write to us: {CONTACT_EMAIL}
            </Notice>
          </div>
        )}
        <form onSubmit={handleSubmit} className="vt-h-doc-form">
          <label className="vt-h-field">
            Name
            <input className="vt-h-input" type="text" name="name" placeholder="Your name" required />
          </label>
          <label className="vt-h-field">
            Email
            <input className="vt-h-input" type="email" name="email" placeholder="you@email.com" required />
          </label>
          <label className="vt-h-field">
            Message
            <textarea className="vt-h-input" name="message" placeholder="What's on your mind?" required rows={6} />
          </label>
          <Button type="submit" kind="primary">Open in your mail app</Button>
        </form>
      </section>
    </MarketingPage>
  );
}
