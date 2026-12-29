// The filed flight plans, the traffic-management programs and the notices to airmen reach us
// through the SWIM Cloud Distribution Service. Its Service Access Agreement (version 1.0):
// "If you wish to redistribute any information gained through this Service, you may not
// characterize it as FAA data." So nothing people or programs read from us may call it that.
// FAA material with terms of its own (charts, airport diagrams, procedures, the public list of
// flight restrictions at tfr.faa.gov, the registry) keeps its credit.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const files = (dir: string, out: string[] = []): string[] => {
  for (const e of fs.readdirSync(path.join(root, dir), { withFileTypes: true })) {
    const p = `${dir}/${e.name}`;
    if (e.isDirectory()) files(p, out);
    else if (/\.(ts|tsx|html|txt)$/.test(e.name) && !/\.test\.tsx?$/.test(e.name)) out.push(p);
  }
  return out;
};
/** a comment is not read by anyone outside */
const comment = /^\s*(\/\/|\*|\/\*|\{\/\*)/;
const said = /FAA[- ](filed|sourced)|FAA (live feeds?|feeds?|notice feed|traffic[- ]management|SWIM)|FAA System Wide|(filed|plans?|routes?)( filed)? (come |comes )?(from|by) the FAA|filed with the FAA|SWIM (TFMS|FNS|SFDPS)|until the FAA sends/i;

test("no text people or programs read calls what came through the feed FAA data", () => {
  const found: string[] = [];
  for (const f of [...files("client/src"), ...files("server").filter((p) => !p.includes("__fixtures__"))]) {
    fs.readFileSync(path.join(root, f), "utf8").split("\n").forEach((line, i) => {
      if (comment.test(line)) return;
      const code = line.replace(/\s\/\/ .*$/, "").replace(/\{?\/\*.*?\*\/\}?/g, "");
      if (/console\.(warn|error|log)|^\s*(import|export type)/.test(code)) return; // our own log
      if (said.test(code) && /["'`>]|^\s*[A-Z]/.test(code)) found.push(`${f}:${i + 1}: ${code.trim().slice(0, 160)}`);
    });
  }
  assert.deepEqual(found, []);
  const layers = fs.readFileSync(path.join(root, "datacore/layers.json"), "utf8");
  assert.doesNotMatch(layers, said);
});

test("the credit that belongs to the FAA stays: charts, procedures, the public list of restrictions", () => {
  const read = (p: string) => fs.readFileSync(path.join(root, p), "utf8");
  assert.match(read("datacore/layers.json"), /FAA public list of flight restrictions \(tfr\.faa\.gov\)/);
  assert.match(read("client/src/components/FlightProcedures.tsx"), /FAA CIFP with the FAA plate/);
  assert.match(read("server/swimCapture.ts"), /not for operational use/);
});
