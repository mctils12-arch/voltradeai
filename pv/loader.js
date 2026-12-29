// test loader: runs this build in the current tab, on the live site's data
window.__pv = async (base, o = {}) => {
  const get = async (f) => { const r = await fetch(base + f); if (!r.ok) throw new Error(f + " " + r.status); return r.text(); };
  const names = ["elevationWorker.js", "fieldWorker.js", "gpWorker.js", "moonReliefWorker.js", "photoWorker.js", "salinityWorker.js", "satWorker.js", "satcatWorker.js", "spaceJunkWorker.js"];
  const [app, css, ...ws] = await Promise.all([get("app.js"), get("index.css"), ...names.map(get)]);
  const blob = (t) => URL.createObjectURL(new Blob([t], { type: "text/javascript" }));
  const files = { app: blob(app), css, workers: Object.fromEntries(names.map((n, i) => [n, blob(ws[i])])) };
  window.__pvStart = (win) => {
    const d = win.document;
    const W = win.Worker;
    win.Worker = class extends W { constructor(u, p) { const n = String(u).split("/").pop(); super(files.workers[n] ?? u, p); } };
    win.__pvBase = location.origin + "/assets/app.js";
    const st = d.createElement("style"); st.textContent = files.css; d.head.append(st);
    const s = d.createElement("script"); s.type = "module"; s.src = files.app; d.body.append(s);
  };
  return Object.keys(files.workers).length;
};
