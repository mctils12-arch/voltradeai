// Who a catalogue code stands for: SATCAT's source codes
// (celestrak.org/satcat/sources.php) in words. A code that is not listed here
// is shown as it is written, never guessed.
//
// Hermetic: `npx tsx --test client/src/lib/orbital/owners.test.ts`.

export const OWNERS: Readonly<Record<string, string>> = {
  AB: 'Arabsat', ABS: 'Asia Broadcast Satellite', AC: 'AsiaSat', ALG: 'Algeria', ANG: 'Angola', ARGN: 'Argentina', ARM: 'Armenia',
  ASRA: 'Austria', AUS: 'Australia', AZER: 'Azerbaijan', BEL: 'Belgium', BELA: 'Belarus', BERM: 'Bermuda', BGD: 'Bangladesh', BHUT: 'Bhutan',
  BOL: 'Bolivia', BRAZ: 'Brazil', BUL: 'Bulgaria', CA: 'Canada', CHBZ: 'China / Brazil', CHLE: 'Chile', CIS: 'Russia / former USSR',
  COL: 'Colombia', CRI: 'Costa Rica', CZCH: 'Czech Republic', DEN: 'Denmark', DJI: 'Djibouti', ECU: 'Ecuador', EGYP: 'Egypt',
  ESA: 'European Space Agency', ESRO: 'European Space Research Organisation', EST: 'Estonia', ETH: 'Ethiopia', EUME: 'EUMETSAT', EUTE: 'Eutelsat',
  FGER: 'France / Germany', FIN: 'Finland', FR: 'France', FRIT: 'France / Italy', GER: 'Germany', GHA: 'Ghana', GLOB: 'Globalstar', GREC: 'Greece',
  GRSA: 'Greece / Saudi Arabia', GUAT: 'Guatemala', HRV: 'Croatia', HUN: 'Hungary', IM: 'Inmarsat', IND: 'India', INDO: 'Indonesia', IRAN: 'Iran',
  IRAQ: 'Iraq', IRID: 'Iridium', IRL: 'Ireland', ISRA: 'Israel', ISRO: 'Indian Space Research Organisation', ISS: 'International Space Station partners',
  IT: 'Italy', ITSO: 'Intelsat', JPN: 'Japan', KAZ: 'Kazakhstan', KEN: 'Kenya', LAOS: 'Laos', LKA: 'Sri Lanka', LTU: 'Lithuania', LUXE: 'Luxembourg',
  MA: 'Morocco', MALA: 'Malaysia', MCO: 'Monaco', MDA: 'Moldova', MEX: 'Mexico', MMR: 'Myanmar', MNE: 'Montenegro', MNG: 'Mongolia', MUS: 'Mauritius',
  NATO: 'NATO', NETH: 'Netherlands', NICO: 'New ICO', NIG: 'Nigeria', NKOR: 'North Korea', NOR: 'Norway', NPL: 'Nepal', NZ: 'New Zealand',
  O3B: 'O3b Networks', ORB: 'Orbcomm', PAKI: 'Pakistan', PERU: 'Peru', POL: 'Poland', POR: 'Portugal', PRC: 'China',
  PRES: 'China / European Space Agency', PRY: 'Paraguay', QAT: 'Qatar', RASC: 'RascomStar', ROC: 'Taiwan', ROM: 'Romania', RP: 'Philippines',
  RWA: 'Rwanda', SAFR: 'South Africa', SAUD: 'Saudi Arabia', SDN: 'Sudan', SEAL: 'Sea Launch', SEN: 'Senegal', SES: 'SES', SGJP: 'Singapore / Japan',
  SING: 'Singapore', SKOR: 'South Korea', SPN: 'Spain', STCT: 'Singapore / Taiwan', SVK: 'Slovakia', SVN: 'Slovenia', SWED: 'Sweden',
  SWTZ: 'Switzerland', THAI: 'Thailand', TMMC: 'Turkmenistan / Monaco', TUN: 'Tunisia', TURK: 'Turkey', UAE: 'United Arab Emirates',
  UK: 'United Kingdom', UKR: 'Ukraine', US: 'United States', USBZ: 'United States / Brazil', VAT: 'Vatican City', VENZ: 'Venezuela',
  VTNM: 'Vietnam', ZWE: 'Zimbabwe',
};

export function ownerName(code: string | null | undefined): string | null {
  const c = code?.trim();
  if (!c || c === 'TBD' || c === 'UNK') return null; // the catalogue's own "not known"
  return OWNERS[c] ?? c;
}
