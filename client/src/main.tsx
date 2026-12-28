import { createRoot } from "react-dom/client";
import App from "./App";
import "./index.css";
import "./phoneLayout.css";
import "./mapClear.css";
import "./mapTidy.css";
import "./house.css";
import "./house.site.css";
import { startDeviceStore } from "./lib/deviceStore/client";

createRoot(document.getElementById("root")!).render(<App />);

// map files that never change are kept on the visitor's device (lib/deviceStore)
startDeviceStore();
