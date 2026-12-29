// AIRCRAFT PAINT. Three honest cases, and the card says which one is shown:
//   airline  the callsign names the airline ("DAL123"): its usual colours, in a
//            simplified pattern of ours. No logos, names or tail art, and the
//            aircraft itself may wear something else
//   ours     a private plane or helicopter: the feed says nothing about its
//            paint, so it gets one of our schemes, always the same one for the
//            same aircraft
//   null     military types keep the grey or green they are modelled in, and an
//            airliner whose operator we cannot name (or that flies for several
//            airlines, like SkyWest) stays plain white
// Colours are drawn by craftField from the model's own coordinates, so they
// cost no download and stay sharp at any size.

/** fin: 0 one colour, 1 split on a diagonal (tail in front, accent behind),
 *  2 slanted bands of tail, accent and body, 3 body colour with the tail colour
 *  rising from behind, 4 accent on the rudder, 5 two level stripes, 6 accent
 *  cap, 7 rings right round the body as well */
export interface CraftPaint {
  body: number; belly: number; tail: number; accent: number;
  /** missing = as modelled */
  engine?: number;
  /** where along the body (0 nose, 1 tail) the tail colour starts; over 1 = fin only */
  sweep: number;
  /** how far that edge leans forward at the top (below 0: at the bottom) */
  lean: number;
  /** height of the edge between body and belly colour, -1 belly to 1 roof */
  line: number;
  /** how much that edge climbs towards the tail */
  rise: number;
  /** height of the accent band on that edge */
  band: number;
  /** share of the length painted in the accent colour from the nose */
  nose: number;
  fin: number;
  /** a parcels airline: its freighters have no cabin windows */
  cargo?: boolean;
}

type Style = Pick<CraftPaint, "sweep" | "lean" | "line" | "rise" | "band" | "nose">;
const S = (sweep: number, lean: number, line: number, rise = 0, band = 0, nose = 0): Style => ({ sweep, lean, line, rise, band, nose });
const STYLE = {
  /** colour on the fin only */
  fin: S(1.27, 0, -1.2),
  /** the fin's colour wraps the tail end, its edge in line with the fin */
  wrap: S(0.86, 0.09, -1.2),
  /** a longer wrap that starts further forward at the bottom */
  swoop: S(0.74, -0.13, -1.2),
  /** dark or grey belly under a level line */
  belly: S(1.27, 0, -0.5),
  /** two halves with a thin line between them */
  halves: S(1.27, 0, -0.2, 0, 0.06),
  /** belly colour and a wrapped tail */
  both: S(0.84, 0.09, -0.5),
  /** a line of colour along the windows */
  cheat: S(1.27, 0, -0.28, 0, 0.2),
} satisfies Record<string, Style>;

const hex = (s: string): number => parseInt(s, 16);
type Livery = [codes: string, name: string, style: keyof typeof STYLE, colours: string, fin?: number, extra?: Partial<Style>];
// colours: body belly tail accent engine
const LIVERIES: Livery[] = [
  // United States
  ["AAL ENY JIA PDT", "American", "fin", "d3d8de c3c9d0 0f3f86 bf1a2f d3d8de", 2],
  ["DAL EDV", "Delta", "belly", "f4f5f6 0c2340 0c2340 c01933 0c2340", 6, { line: -0.72 }],
  ["UAL GJS UCA", "United", "halves", "f4f5f6 a9adb3 12408c 0a1c4a 064596", 0, { line: -0.42 }],
  ["SWA", "Southwest", "fin", "2b4bb0 2b4bb0 d32030 f6b51e 2b4bb0", 2],
  ["ASA QXE", "Alaska", "swoop", "f4f5f6 f4f5f6 0b3a5e 6cb33f 0b3a5e", 1, { band: 0.3 }],
  ["HAL", "Hawaiian", "wrap", "f4f5f6 f4f5f6 43318f d6147f f4f5f6", 1, { band: 0.3 }],
  ["JBU", "JetBlue", "fin", "f4f5f6 f4f5f6 0a2f7d 3f82d6 0a2f7d", 1],
  ["NKS", "Spirit", "fin", "f7e01b f7e01b f7e01b 1c1c1c f7e01b"],
  ["FFT", "Frontier", "fin", "f4f5f6 e6e9ec 046a4a 8fc33a f4f5f6"],
  ["AAY", "Allegiant", "wrap", "f4f5f6 f4f5f6 0c4f94 f5a01d 0c4f94", 1, { band: 0.35 }],
  ["SCX", "Sun Country", "swoop", "1c56a6 1c56a6 0b2d5b f26b21 0b2d5b", 1, { band: 0.3 }],
  ["MXY", "Breeze", "fin", "3d8fe2 3d8fe2 0b2566 c6e2f4 3d8fe2", 1],
  ["VXP", "Avelo", "wrap", "f4f5f6 f4f5f6 4a2b86 f2c230 4a2b86", 1],
  ["FDX", "FedEx", "wrap", "f4f5f6 dfe2e6 4b1d86 f26a21 f4f5f6"],
  ["UPS", "UPS", "swoop", "f4f5f6 d9dbdd 3d2217 f2a900 f4f5f6", 0, { band: 0.35 }],
  ["GTI", "Atlas Air", "fin", "f4f5f6 dfe2e6 1c2f63 c9a24a f4f5f6"],
  ["CKS", "Kalitta Air", "fin", "f4f5f6 f4f5f6 b5172c e3a12a f4f5f6", 1],
  // Canada, Mexico, Central and South America
  ["ACA JZA", "Air Canada", "belly", "f4f5f6 17181a 17181a d22630 17181a"],
  ["ROU", "Air Canada Rouge", "belly", "f4f5f6 7a1f2b 7a1f2b c8102e 7a1f2b"],
  ["WJA WEN", "WestJet", "fin", "f4f5f6 f4f5f6 0b3a55 00a5a8 f4f5f6", 1],
  ["TSC", "Air Transat", "wrap", "f4f5f6 f4f5f6 1598d5 0b4a86 f4f5f6"],
  ["POE", "Porter", "fin", "f4f5f6 f4f5f6 14264a 6f8fb5 14264a"],
  ["FLE", "Flair", "wrap", "f4f5f6 f4f5f6 1d1d1b a5cd39 a5cd39", 1],
  ["AMX SLI", "Aeromexico", "wrap", "eef0f2 eef0f2 0f2747 c8202f 0f2747"],
  ["VOI", "Volaris", "wrap", "f4f5f6 f4f5f6 9b2a8b 1c1c1c f4f5f6", 1],
  ["VIV", "Viva", "swoop", "f4f5f6 f4f5f6 4faf3a 1d6b36 f4f5f6"],
  ["LAN TAM LPE LNE LXP", "LATAM", "swoop", "f4f5f6 f4f5f6 24148a e5174f f4f5f6", 1, { band: 0.25 }],
  ["AVA TAI", "Avianca", "swoop", "f4f5f6 f4f5f6 d9122a 9d0f20 f4f5f6"],
  ["CMP", "Copa", "halves", "f4f5f6 b8bfc9 0c4a94 b7975a f4f5f6", 0, { line: -0.42 }],
  ["GLO", "Gol", "fin", "f4f5f6 dfe2e6 f26a1b f4f5f6 f26a1b", 1],
  ["AZU", "Azul", "belly", "f4f5f6 0d2f6e 0d2f6e 41b6e6 0d2f6e"],
  ["ARG", "Aerolineas Argentinas", "both", "f4f5f6 5ba7dc 5ba7dc 1f3f77 f4f5f6"],
  // Europe
  ["BAW CFE SHT EFW", "British Airways", "belly", "f4f5f6 0f2b5b 1b3a80 c8142c 0f2b5b", 2],
  ["VIR", "Virgin Atlantic", "fin", "e9ebed d6d9dd c8102e 8d0b20 c8102e"],
  ["EZY EJU EZS", "easyJet", "swoop", "f4f5f6 f4f5f6 ff6a13 ff6a13 f4f5f6"],
  ["RYR RUK MAY RYS LDA", "Ryanair", "halves", "f4f5f6 0d3687 0d3687 f1c40f f4f5f6", 0, { line: -0.36 }],
  ["DLH CLH GEC", "Lufthansa", "wrap", "f4f5f6 f4f5f6 0a1d4e 0a1d4e f4f5f6"],
  ["AFR HOP", "Air France", "fin", "f4f5f6 e6e9ec 12285f e1202f f4f5f6", 2],
  ["KLM KLC", "KLM", "halves", "18a0dc eceff1 f4f5f6 0f3f7f 18a0dc", 0, { line: -0.14 }],
  ["SWR", "Swiss", "fin", "f4f5f6 f4f5f6 dc0d1c dc0d1c f4f5f6"],
  ["AUA", "Austrian", "both", "f4f5f6 d2141f d2141f f4f5f6 f4f5f6", 5, { line: -0.8 }],
  ["BEL", "Brussels Airlines", "fin", "f4f5f6 f4f5f6 10294f d8232a f4f5f6"],
  ["SAS SZS", "SAS", "wrap", "eceef0 eceef0 0b1e5e 0b1e5e eceef0"],
  ["FIN", "Finnair", "fin", "f7f8f9 f7f8f9 f7f8f9 12205c f7f8f9", 4],
  ["NOZ NAX NSZ", "Norwegian", "fin", "f4f5f6 f4f5f6 f4f5f6 d2142e f4f5f6", 0, { nose: 0.24 }],
  ["IBE ANE IBS", "Iberia", "wrap", "f4f5f6 f4f5f6 d4162a f6b61a f4f5f6", 1],
  ["VLG", "Vueling", "fin", "f4f5f6 d8dbde f7c600 6b6f73 f7c600", 1],
  ["TAP", "TAP Air Portugal", "fin", "f4f5f6 f4f5f6 d5182b 1c9b4b f4f5f6", 1],
  ["ITY", "ITA Airways", "fin", "1766c4 1766c4 1766c4 f4f5f6 1766c4"],
  ["LOT", "LOT", "fin", "f4f5f6 f4f5f6 143c7d 143c7d f4f5f6"],
  ["THY", "Turkish Airlines", "swoop", "eef0f2 eef0f2 cf1020 cf1020 eef0f2"],
  ["AEE", "Aegean", "fin", "f4f5f6 f4f5f6 123a73 4a9bd1 f4f5f6"],
  ["EIN EAI", "Aer Lingus", "wrap", "f4f5f6 f4f5f6 00646e 0a8f6c 00646e"],
  ["WZZ WUK WMT WAZ", "Wizz Air", "swoop", "f4f5f6 f4f5f6 c4128a 1b1f7a c4128a", 1],
  ["TRA TVF", "Transavia", "wrap", "f4f5f6 f4f5f6 12b45a 12b45a 12b45a"],
  ["EWG", "Eurowings", "wrap", "f4f5f6 f4f5f6 8b1846 41b4d9 8b1846", 1],
  ["CFG", "Condor", "fin", "f4f5f6 f4f5f6 f0b323 f0b323 f4f5f6", 7],
  ["TOM TUI TFL JAF", "TUI", "both", "8fd0ee f4f5f6 5fbfe8 d6112b 8fd0ee"],
  ["EXS", "Jet2", "fin", "eceef0 d6d9dd d5152a d5152a d5152a"],
  ["LOG", "Loganair", "fin", "f4f5f6 f4f5f6 1d2c4c b3242c f4f5f6", 2],
  ["ICE", "Icelandair", "wrap", "f4f5f6 f4f5f6 0b1f63 f3b61f 0b1f63", 6],
  // Middle East and Africa
  ["UAE", "Emirates", "fin", "f4f5f6 f4f5f6 d3202a 0a7a3d f4f5f6", 2],
  ["QTR", "Qatar Airways", "fin", "dcdfe2 cfd3d7 5c0f34 8f8f94 dcdfe2"],
  ["ETD", "Etihad", "fin", "ece8df e0dbd0 b48f55 7a5a34 ece8df", 2],
  ["SVA", "Saudia", "both", "f1efe8 e3dfd3 0c5f3c 1f3c74 f1efe8", 1],
  ["FDB", "flydubai", "fin", "f4f5f6 f4f5f6 0f4c8a f07a24 f4f5f6", 1],
  ["ELY", "El Al", "cheat", "f4f5f6 e6e9ec f4f5f6 1260a8 f4f5f6", 5],
  ["RJA", "Royal Jordanian", "wrap", "e6e5e2 d8d6d2 3b3336 b5965a e6e5e2"],
  ["ETH", "Ethiopian", "fin", "f4f5f6 dfe2e6 1f8a43 f3c623 f4f5f6", 2],
  ["MSR", "EgyptAir", "wrap", "f4f5f6 f4f5f6 12305f c9a24a 12305f"],
  ["SAA", "South African Airways", "fin", "f4f5f6 dfe2e6 13407c d63a2f f4f5f6", 2],
  // Asia and the Pacific
  ["SIA", "Singapore Airlines", "cheat", "f4f5f6 f4f5f6 152f63 e6a62c f4f5f6", 0, { band: 0.1 }],
  ["CPA HDA", "Cathay Pacific", "fin", "f4f5f6 d3d7da 0b6460 0b6460 f4f5f6"],
  ["ANA AKX", "ANA", "cheat", "f4f5f6 dfe2e6 15458f 2a9fd8 f4f5f6", 1],
  ["KAL", "Korean Air", "halves", "8cc1df eceff1 8cc1df 2a5c9a eceff1", 0, { line: -0.2 }],
  ["AAR", "Asiana", "fin", "e2e0da d3d0c8 b3182c 3a62a8 e2e0da", 2],
  ["CSN", "China Southern", "fin", "f4f5f6 e6e9ec 1488c8 1488c8 f4f5f6"],
  ["CHH", "Hainan", "wrap", "e9ebed e9ebed cf1322 f0b323 e9ebed", 1],
  ["EVA", "EVA Air", "belly", "f4f5f6 0e6b45 0e6b45 ef8a22 f4f5f6", 0, { line: -0.62 }],
  ["THA", "Thai", "wrap", "f4f5f6 f4f5f6 4b2a83 c52a86 f4f5f6", 1],
  ["GIA", "Garuda", "fin", "f4f5f6 f4f5f6 0f7f92 59c0c4 f4f5f6", 2],
  ["HVN", "Vietnam Airlines", "belly", "14607f e7e3d6 14607f d9a93f 14607f"],
  ["PAL", "Philippine Airlines", "fin", "f4f5f6 f4f5f6 1d3f9a cf2030 f4f5f6", 1],
  ["AIC", "Air India", "wrap", "f4f5f6 f4f5f6 a81c33 cfa14c a81c33", 1],
  ["IGO", "IndiGo", "belly", "f4f5f6 122a8c 122a8c 122a8c 122a8c"],
  ["ALK", "SriLankan", "fin", "f4f5f6 f4f5f6 12305f c8142c f4f5f6", 1],
  ["AXM AIQ AWQ XAX", "AirAsia", "wrap", "f4f5f6 f4f5f6 dc1428 dc1428 dc1428"],
  ["JST", "Jetstar", "fin", "d9dcdf cfd3d7 f2611a 3a3d40 d9dcdf", 1],
  ["QFA QLK", "Qantas", "swoop", "f4f5f6 f4f5f6 dd1019 dd1019 f4f5f6"],
  ["VOZ", "Virgin Australia", "fin", "f4f5f6 f4f5f6 d61c3a d61c3a f4f5f6"],
  ["ANZ RLK", "Air New Zealand", "wrap", "f4f5f6 f4f5f6 141518 141518 f4f5f6"],
  // parcels in yellow
  ["DHK BCS DHX DAE DHL", "DHL", "cheat", "f6c515 f6c515 f6c515 cf1020 f6c515", 0, { band: 0.12, line: -0.45 }],
];

function livery([, , style, colours, fin = 0, extra]: Livery): CraftPaint {
  const [body, belly, tail, accent, engine] = colours.split(" ").map(hex);
  return { body, belly, tail, accent, engine, ...STYLE[style], fin, ...extra };
}
const AIRLINES = new Map<string, { name: string; paint: CraftPaint }>();
/** airlines that carry freight and no passengers */
const CARGO: ReadonlySet<string> = new Set("FDX UPS GTI CKS GEC DHK BCS DHX DAE DHL".split(" "));
for (const l of LIVERIES) {
  const people = { name: l[1], paint: livery(l) }, freight = { name: l[1], paint: { ...livery(l), cargo: true } };
  for (const c of l[0].split(" ")) AIRLINES.set(c, CARGO.has(c) ? freight : people);
}
/** freight airlines whose colours aren't drawn here: plain white, and no cabin windows either */
const PLAIN_FREIGHT: ReadonlySet<string> = new Set("PAC CLX ICV CJT NCA ABX ATN BOX WGN AJT MTN CFS SRR MPH TAY ABR ICL AHK CKK CSS CYZ MSX LCO TPA SQC SNC".split(" "));
const PLAIN: PaintedAs = { paint: { ...livery(["", "", "fin", "f4f5f6 f4f5f6 f4f5f6 f4f5f6 f4f5f6"]), cargo: true }, plain: true };

// ── private aircraft ──
const set = (s: string): ReadonlySet<string> => new Set(s.split(" "));
/** kept in the grey or green they are modelled in */
export const MILITARY = set("f104 mir2 lynx eh10 an72 m346 tor sb39 rfal ajet huco nh90 e2 h53s a37 c17 k35r cn35 c130 f16 il76 a124 p8 f15 f18s f18h f5 f22 f35 eufi t38 hawk a10 b52 b2 b1 c5m a400 c27j c295 p3 e3tf e3cf v22 h60 h64 mi8 h47 tex2 pc21 blcf a3st uh1");
const JETS = set("ha4t lj55 pay2 galx lj25 ww24 sbr1 g150 c650 fa7x fa8x ga6c ga5c pc24 glf6 glf5 glf4 f900 f2th glex gl7t cl35 cl60 c68a c56x c25b c750 e55p lj45 h25b ga7c ga8c glf3 glf2 gl5t g280 e545 e550 fa6x fa50 fa20 fa10 c700 c680 c560 c550 c500 c525 c25a c25c c510 lj31 lj35 lj60 lj75 be40 prm1 e50p hdjt ea50 e35l pc12 tbm9 be20 b350 be30 be9l be10 c441 c425 p180 p46t sf50");
const LIGHT = set("xl2 pivi z42 ev97 sira g115 d11 sf25 c42 dimo wt9 echo rall p28t p32t be9t aa1 p32r c72r c82r c77r trin be24 c404 c340 be76 rv10 pa30 rv8 bl8 husk leg2 velo aest be50 evot epic k100 bc12 coy2 pa36 l29 g73 l18 rc3 twen svnh g44 u16 ch60 la4 pa16 ch7a coug y12 dr40 p06t fox fdct cruz bl17 a5 m7 c303 bn2p glas dhc1 ch75 s108 navi lgez e300 toba yk52 p68 be17 dhc3 c188 c212 be80 be77 pa25 g21 l39 lnc2 rv12 pay4 lnc4 c162 ga8 ac50 pa38 aa5 pa22 be99 mu2 glst pts2 t34 c195 ac11 pa27 c337 be18 be23 c402 c207 c172 c182 c208 sr22 p28a da40 be36 be58 ac90 dhc6 dhc2 pc6t an2 c152 c206 c210 c177 c180 c185 c170 c140 pa18 p28r pa32 pa24 m20p be55 be33 be35 pa46 sr20 col4 dv20 rv7 c310 c414 pa31 pa34 pa44 be60 da42 da62");
const ROTOR = set("s58t ka32 lama exec g2ca h46 kmax uh12 as32 ec25 b105 gazl bk17 as65 b222 en28 b47g md52 expl h269 helil helim r22 r44 r66 b06 b407 b505 b429 b412 as50 ec20 ec30 ec35 ec45 h500 a109 a139 a169 a189 s76 s92 s61");
/** always the same colour in real life (the yellow Cub), or plain by habit: left as modelled */
const AS_BUILT = set("e6 o1 dh82 har wacf mq9 ov1 ball bt13 hunt pt26 m18 cl415 nt07 f86 a4 a26 mg17 mg15 t33 f4f f8f f6f tbm s2p pt22 cors p47 p38 b24 b29 cat p40 spit coni gc1 l8 s64 st75 erco g164 j3 glid at8t at5t p51 dc3 t28 t6 b25 b17 c46");

const W = 0xf5f6f7;
type Pair = [main: number, accent: number];
const JET_PAIRS: Pair[] = [[0x15294f, 0xb7975a], [0x6a1526, 0xa9afb6], [0x363b42, 0x9aa2ab], [0x1d4b91, 0x9fb4cc], [0x12463a, 0xb7975a], [0x8c1420, 0x2e3238], [0x0f5668, 0xa9afb6], [0x232b38, 0xb23a2a]];
const LIGHT_PAIRS: Pair[] = [[0xb81d26, 0x23314f], [0x1c4f9e, 0xd9a526], [0x17613f, 0xd9a526], [0xd9661f, 0x3a3d42], [0x7a1b2c, 0xc9a24a], [0x1c78b4, 0x14315c], [0x2b323c, 0xc42a26], [0xe0a81c, 0x23262b]];
const ROTOR_PAIRS: Pair[] = [[0xb01c24, W], [0x17396f, 0xe0a81c], [0x23262b, 0xc42a26], [0x1c78b4, W], [0xe3a21a, 0x23262b], [0x17613f, 0xe9e2cf], [0x8d9299, 0x17396f], [0xf0f1f2, 0xb81d26]];

const mk = (body: number, belly: number, tail: number, accent: number, fin: number, st: Style, engine?: number): CraftPaint => ({ body, belly, tail, accent, engine, ...st, fin });
const JET_SCHEMES: ((p: Pair) => CraftPaint)[] = [
  ([m, a]) => mk(W, m, m, a, 3, S(1.27, 0, -0.5, 1.5, 0.07)),        // dark belly climbing to the tail
  ([m, a]) => mk(W, W, m, a, 3, S(0.8, -0.2, -0.36, 0.9, 0.11), W),  // slim stripe that opens into the tail
  ([m, a]) => mk(W, m, W, a, 5, S(1.27, 0, -0.42, 0.55, 0.09), m),   // dark lower half, white fin with two stripes
  ([m, a]) => mk(W, W, m, a, 0, S(0.84, 0.1, -0.3, 0.2, 0.09), W),   // coloured tail, thin stripe
  ([m, a]) => mk(0xd8dce1, m, m, a, 3, S(1.27, 0, -0.32, 1.1, 0.06), 0xd8dce1), // silver over dark
];
const LIGHT_SCHEMES: ((p: Pair) => CraftPaint)[] = [
  ([m, a]) => mk(W, m, m, a, 3, S(1.27, 0, -0.32, 1.2, 0.16)),       // coloured lower half with an accent band
  ([m]) => mk(W, W, W, m, 5, S(1.27, 0, -0.16, 0.7, 0.34)),          // one broad stripe, as Cessnas left the factory
  ([m, a]) => mk(W, W, m, a, 0, S(0.6, -0.16, -0.26, 0.6, 0.2)),     // swept colour over the whole tail
  ([m, a]) => mk(m, W, m, a, 5, S(1.27, 0, -0.1, 0.5, 0.12)),        // colour on top, white below
];
const ROTOR_SCHEMES: ((p: Pair) => CraftPaint)[] = [
  ([m, a]) => mk(m, m, m, a, 0, S(1.27, 0, -0.35, 0.8, 0.2), m),     // one colour with a stripe
  ([m, a]) => mk(m, a, m, a, 0, S(1.27, 0, -0.3, 0.9, 0.08), m),     // two halves
  ([m, a]) => mk(W, m, m, a, 0, S(0.52, -0.2, -0.3, 0.9, 0.12), m),  // white cabin, coloured tail boom
];
// every scheme in every colour, made once
const all = (schemes: ((p: Pair) => CraftPaint)[], pairs: Pair[]): CraftPaint[] => schemes.flatMap((f) => pairs.map((p) => f(p)));
const JET_PAINTS = all(JET_SCHEMES, JET_PAIRS), LIGHT_PAINTS = all(LIGHT_SCHEMES, LIGHT_PAIRS), ROTOR_PAINTS = all(ROTOR_SCHEMES, ROTOR_PAIRS);

/** Pure: a spread-out number from an aircraft's fixed address (FNV-1a). */
export function paintSeed(id: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < id.length; i++) { h ^= id.charCodeAt(i); h = Math.imul(h, 0x01000193); }
  h ^= h >>> 15; h = Math.imul(h, 0x2c1b3c6d); h ^= h >>> 12;
  return h >>> 0;
}

export interface PaintedAs { paint: CraftPaint; /** airline whose colours these are; missing = a scheme of ours */ airline?: string; /** plain white, nobody's scheme */ plain?: true }

/** The paint for one aircraft, or null for "as modelled". */
export function airPaintFor(model: string, callsign: string | null | undefined, icao24: string | null | undefined): PaintedAs | null {
  if (MILITARY.has(model) || AS_BUILT.has(model)) return null;
  const own = JETS.has(model) ? JET_PAINTS : LIGHT.has(model) ? LIGHT_PAINTS : ROTOR.has(model) ? ROTOR_PAINTS : null;
  if (own) {
    const id = String(icao24 ?? "").trim().toLowerCase();
    return id ? { paint: own[paintSeed(id) % own.length] } : null;
  }
  // an airliner: three letters and then a digit is an airline's flight number
  const cs = String(callsign ?? "").trim().toUpperCase();
  const code = /^[A-Z]{3}\d/.test(cs) ? cs.slice(0, 3) : "", a = AIRLINES.get(code);
  return a ? { paint: a.paint, airline: a.name } : PLAIN_FREIGHT.has(code) ? PLAIN : null;
}

/** every airline code with colours here (tests) */
export const PAINTED_AIRLINES: readonly string[] = [...AIRLINES.keys()];
/** private schemes by class (tests) */
export const PRIVATE_PAINTS = { jets: JET_PAINTS, light: LIGHT_PAINTS, rotor: ROTOR_PAINTS } as const;

// ── what the shader reads ──
const byte = (v: number, k: number, off = 0): number => Math.max(0, Math.min(255, Math.round((v + off) * k)));
export const PAINT_BYTES = 24;
/** the body colour's fourth byte: 255 painted, this = painted and drawn without cabin windows */
export const NO_WINDOWS = 254;
/** Pure: write one paint as PAINT_BYTES bytes: body, belly, tail, accent, engine
 *  (rgb + one more value each), then sweep, lean, line, rise. All zero = as modelled. */
export function packPaint(u: Uint8Array, o: number, p: CraftPaint | null | undefined): void {
  if (!p) return;
  const col = (k: number, c: number, a: number) => { const q = o + k * 4; u[q] = (c >> 16) & 255; u[q + 1] = (c >> 8) & 255; u[q + 2] = c & 255; u[q + 3] = a; };
  col(0, p.body, p.cargo ? NO_WINDOWS : 255); col(1, p.belly, p.fin); col(2, p.tail, byte(p.nose, 500)); col(3, p.accent, byte(p.band, 250));
  if (p.engine != null) col(4, p.engine, 255);
  u[o + 20] = byte(p.sweep, 200); u[o + 21] = byte(p.lean, 250, 0.5); u[o + 22] = byte(p.line, 100, 1.25); u[o + 23] = byte(p.rise, 100);
}

/** GLSL: vtPaint, the colour of a painted skin at p (the craft's own metres). */
export const VT_PAINT_GLSL = `
uniform vec4 u_fus;   // nose y, body length, centre height, half height
uniform vec4 u_finY;  // fin: front and back y at its foot, then at its top
uniform vec4 u_finZ;  // height of its foot and top, of the tailplane on it (1e6: none), and how far out the winglets start (1e6: none)
vec3 vtHex(uint c) { return vec3(float((c >> 16) & 255u), float((c >> 8) & 255u), float(c & 255u)) / 255.0; }
vec3 vtPaint(vec3 as, uvec4 c, uint form, int slot, vec3 p, float px) {
  if ((c.x >> 24) == 0u || u_fus.y <= 0.0) return as;
  vec3 A = vtHex(c.x), B = vtHex(c.y), C = vtHex(c.z), D = vtHex(c.w);
  int fin = int(c.y >> 24);
  float nose = float(c.z >> 24) / 500.0, band = float(c.w >> 24) / 250.0;
  float sweep = float((form >> 24) & 255u) / 200.0, lean = float((form >> 16) & 255u) / 250.0 - 0.5, line = float((form >> 8) & 255u) / 100.0 - 1.25, rise = float(form & 255u) / 100.0;
  float u = (u_fus.x - p.y) / u_fus.y, h = (p.z - u_fus.z) / u_fus.w, au = px / u_fus.y, ah = px / u_fus.w;
  float ring = 0.0;
  if (fin == 7) { float t = fract(u * 11.0), a = 11.0 * au; ring = smoothstep(0.5 - a, 0.5 + a, t) * (1.0 - smoothstep(1.0 - 2.0 * a, 1.0, t)) + 0.0; }
  if (slot == 0 && (abs(p.x) < u_finZ.w || u > 0.84)) return as;
  if (slot == 0 || slot == 2 && abs(p.x) > 0.45 && (p.z > u_fus.z || abs(p.x) > 1.5)) { // tailplane, winglets
    if (slot == 0) return mix(as, C, smoothstep(-px, px, abs(p.x) - u_finZ.w));
    if (u > 0.84 || p.z > mix(u_finZ.x, u_finZ.y, 0.5)) return A;
    return mix(as, C, smoothstep(-px, px, abs(p.x) - u_finZ.w));
  }
  if (slot == 1 && u > 0.8 && abs(p.x) > u_fus.w * 1.3) return sweep < 1.2 ? C : A; // a tailplane painted with the body
  if (slot == 2 && p.z > u_finZ.z) return A;
  if (slot == 2 && (p.z > u_finZ.x || abs(p.x) < 0.25 && p.z > u_fus.z)) {
    float v = max(0.0, (p.z - u_finZ.x) / max(u_finZ.y - u_finZ.x, 0.1)), av = px / max(u_finZ.y - u_finZ.x, 0.1);
    float y0 = mix(u_finY.x, u_finY.z, v), y1 = mix(u_finY.y, u_finY.w, v), w = (y0 - p.y) / max(y0 - y1, 0.1), aw = px / max(y0 - y1, 0.1);
    if (w > 1.03 && v > 0.6) return A; // the fairing of a T-tail reaches back past the fin
    if (fin == 1) { float q = w - 0.62 + (v - 0.45) * 0.75; return mix(C, D, smoothstep(-aw, aw, q)); }
    if (fin == 2) {
      float q = (v + w * 0.38) * 4.6, a = 4.6 * av, i = floor(q), f = q - i;
      int k = int(mod(i, 3.0)), j = int(mod(i + 1.0, 3.0));
      vec3 K = k == 0 ? C : k == 1 ? A : D, J = j == 0 ? C : j == 1 ? A : D;
      return mix(K, J, smoothstep(1.0 - 2.0 * a, 1.0, f));
    }
    if (fin == 3) { float q = w - 0.30 - 0.85 * v * v; return mix(mix(A, D, smoothstep(-0.09 - aw, -0.09 + aw, q)), C, smoothstep(-aw, aw, q)); }
    if (fin == 4) return mix(C, D, smoothstep(0.70 - aw, 0.70 + aw, w));
    if (fin == 5) { float q = v - w * 0.12; float s1 = smoothstep(0.40 - av, 0.40 + av, q) - smoothstep(0.58 - av, 0.58 + av, q), s2 = smoothstep(0.64 - av, 0.64 + av, q) - smoothstep(0.70 - av, 0.70 + av, q); return mix(C, D, clamp(s1 + s2, 0.0, 1.0)); }
    if (fin == 6) return mix(C, D, smoothstep(-av, av, v - 0.60 + w * 0.22));
    if (fin == 7) return mix(A, C, ring);
    return C;
  }
  float e = line + rise * pow(clamp((u - 0.42) / 0.58, 0.0, 1.0), 1.7);
  float b = band * (0.35 + 0.65 * smoothstep(0.02, 0.4, u)), gap = band > 0.05 && B != A ? 0.05 : 0.0;
  vec3 o = mix(B, A, smoothstep(-ah, ah, h - e + gap));
  if (band > 0.0 && line > -1.1) o = mix(o, D, smoothstep(-ah, ah, h - e) * (1.0 - smoothstep(-ah, ah, h - e - b)));
  if (sweep < 1.2) {
    float q = u - sweep + lean * h;
    if (band > 0.0) o = mix(o, D, smoothstep(-au, au, q + 0.05 * band + 0.008));
    o = mix(o, C, smoothstep(-au, au, q));
  }
  if (u > 0.55 && h > 1.0 && abs(p.x) < 0.45 && (fin == 0 || fin == 1 || fin == 4 || fin == 6)) o = mix(o, C, smoothstep(1.02, 1.05, h)); // the fin's own foot
  if (nose > 0.0) o = mix(D, o, smoothstep(-au, au, u - nose + 0.02 * h));
  if (fin == 7) o = mix(A, C, ring);
  return o;
}
`;
