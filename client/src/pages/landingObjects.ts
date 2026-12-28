/**
 * landingObjects.ts: the landing page's close-ups (2026-12-27, owner-asked):
 * one real plane, ship and satellite as the live map draws them, each with what
 * it is, and the space junk layer.
 *
 * TO ADD OR REPLACE A PICTURE: photograph the live map (never a mock-up), put
 * the .webp in client/public/landing/, then fill `picture` and re-read every
 * fact off that object's own card on the same visit. An entry whose `picture`
 * is null has no real picture yet; the close-ups wait until all three have one,
 * and the space junk section waits for its own, so the page never shows an empty
 * frame or promises a model the map does not have.
 *
 * FACTS are only what the site itself holds for that object. A ship's length
 * and build year are not in the AIS feed the site keeps, so none is given.
 * PLANES: an airliner in public airline service, checked against the FAA
 * privacy list (server/laddRegistry.ts) on the day of the picture.
 */

export interface Picture { src: string; width: number; height: number; alt: string }

export interface CloseUp {
  id: "plane" | "ship" | "satellite";
  /** what it is, in the words a person would use */
  title: string;
  /** one sentence: the thing a glance at the picture does not tell */
  line: string;
  /** what stays true of the object */
  facts: [label: string, value: string][];
  /** what it was doing when the picture was taken */
  then: string;
  /** what the shape is: this very object, its type, or a general form. Never more than the map's own card claims. */
  model: string;
  picture: Picture | null;
}

/** The day the facts and pictures below were read off the live map. */
export const PICTURED_ON = "December 27, 2026";

export const CLOSE_UPS: CloseUp[] = [
  {
    id: "plane",
    title: "Airbus A321neo",
    line: "An American Airlines jet in regular service.",
    facts: [["Registration", "N464AA"], ["Built", "2022"], ["Owner", "American Airlines"], ["Flight", "AAL588"]],
    then: "29,049 ft up, at 599 mph",
    model: "The shape is an A321neo, drawn larger than life.",
    picture: null, // waits for the map's 3D planes
  },
  {
    id: "ship",
    title: "Baltic Princess",
    line: "A passenger ferry between Finland, the Åland islands and Sweden.",
    facts: [["Type", "Passenger ship"], ["Flag", "Finland"], ["Route", "Turku to Stockholm"]],
    then: "17.9 knots",
    model: "The shape is a general ferry, drawn larger than life. Ships don't broadcast their design.",
    picture: null, // waits for the map's 3D ships
  },
  {
    id: "satellite",
    title: "International Space Station",
    line: "It circles the Earth every 93 minutes.",
    facts: [["Type", "Space station"], ["First part launched", "November 20, 1998"], ["Status", "Operating"]],
    then: "265 miles up, at 17,107 mph",
    model: "The shape is NASA's own model of the station, drawn larger than life.",
    picture: {
      src: "/landing/satellite-close.webp", width: 1280, height: 800,
      alt: "The International Space Station in 3D over the snow and lakes of Patagonia, with its orbit drawn as a gold line",
    },
  },
];

export const SPACE_JUNK: { picture: Picture | null } = {
  picture: {
    src: "/landing/space-junk.webp", width: 1000, height: 1000,
    alt: "The Earth inside a shell of thousands of red and white marks, each a tracked piece of debris or a dead rocket stage",
  },
};

const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const img = (p: Picture, cls: string) =>
  `<img class="${cls}" src="${esc(p.src)}" width="${p.width}" height="${p.height}" loading="lazy" decoding="async" alt="${esc(p.alt)}" />`;

export function closeUpsHtml(all: CloseUp[] = CLOSE_UPS): string {
  if (all.some((o) => !o.picture)) return "";
  const items = all.map((o) => `
      <figure class="closeup" data-closeup="${o.id}">
        ${img(o.picture!, "closeup-pic")}
        <figcaption>
          <h3>${esc(o.title)}</h3>
          <p>${esc(o.line)}</p>
          <dl>${o.facts.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join("")}<div><dt>When pictured</dt><dd>${esc(o.then)}</dd></div></dl>
          <p class="closeup-model">${esc(o.model)}</p>
        </figcaption>
      </figure>`).join("");
  return `
<section class="block" id="close-up">
  <div class="container">
    <h2>Tap one and see what it is</h2>
    <p class="lede">Planes, ships and satellites are 3D on the map. Get close to one, and its card tells you what the site knows about it.</p>
    <div class="closeups">${items}
    </div>
    <p class="credit">Real screens from the live map, ${PICTURED_ON}. Details from aircraft and ship radio, the FAA register and CelesTrak. <a href="/credits" data-route="/credits">All sources</a></p>
  </div>
</section>`;
}

export function spaceJunkHtml(p: Picture | null = SPACE_JUNK.picture): string {
  if (!p) return "";
  return `
<section class="block junk" id="space-junk">
  <div class="container junk-grid">
    <div class="split-text">
      <h2>The junk up there too</h2>
      <p>More than 12,000 tracked pieces of broken satellites and spent rockets, each on its real orbit. Tap a piece to see where it came from and the path it takes.</p>
      <ul class="junk-key">
        <li><i class="k-debris"></i>Debris</li>
        <li><i class="k-stage"></i>Dead rocket stages</li>
      </ul>
      <p class="credit">Orbits from CelesTrak. Pieces too small to track aren&rsquo;t shown.</p>
    </div>
    ${img(p, "junk-globe")}
  </div>
</section>`;
}

/** The body file with the two sections put in their places. */
export function withObjects(body: string): string {
  return body.replace("<!--close-ups-->", () => closeUpsHtml()).replace("<!--space-junk-->", () => spaceJunkHtml());
}
