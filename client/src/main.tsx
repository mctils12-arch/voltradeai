import { createRoot } from "react-dom/client";
import App from "./App";
import "./index.css";
import { startMonitoring } from "./lib/monitoring";

createRoot(document.getElementById("root")!).render(<App />);

// Error reporting, loaded after the first paint and only when the server says
// a key is configured (lib/monitoring). Nothing here is on the render path.
startMonitoring();
