import { createRoot } from "react-dom/client";
import App from "./App";
import "./index.css";
import "./phoneLayout.css";
import "./mapClear.css";
import "./mapTidy.css";
import "./dataPhone.css";
import "./tradePhone.css";
import { installNoteFold } from "./lib/noteFold";
import { startDeviceStore } from "./lib/deviceStore/client";

installNoteFold();
createRoot(document.getElementById("root")!).render(<App />);

// map files that never change are kept on the visitor's device (lib/deviceStore)
startDeviceStore();
