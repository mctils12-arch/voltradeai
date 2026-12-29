// filedPlanPrivacy.ts — whose filed plans may be shown while the FAA's own
// private-aircraft list is not in place (2026-12-27).
//
// THE RULE. The filed plans come under the SWIM Cloud Distribution Service
// "Service Access Agreement" v1.0 (read 2026-12-27). Under Privacy Policies it
// says no data, historical data included, may be displayed or distributed for
// an aircraft on the Limiting Aircraft Data Displayed (LADD) list; that the
// list to use is the "IndustryLADD" download, put into use within five business
// days of its publication (weekly since December 2026); and that what must be blocked is general
// aviation and on-demand aircraft, by registration, call sign or flight number.
//
// THE GAP. server/laddRegistry.ts knows a listed aircraft only from what
// community receivers saw. A listed aircraft they have not seen is not known.
//
// UNTIL THE LIST IS IN PLACE (server/industryLadd.ts `ready`): only a flight
// under a SCHEDULED AIRLINE's flight number is shown. The list is for general
// aviation and on-demand aircraft, so an airline's scheduled flight is the one
// class that is not on it. Everything else (a tail number flown as its own call
// sign, a charter or fractional operator, an operator this table does not name)
// is held back, with a note that says why and does NOT say the owner asked for
// privacy, which is not known. When the list is ready this rule steps aside and
// the list decides; when it goes out of date the rule is back.
//
// THE SIGNED-IN OWNER, until a list has been put in place, sees every plan except a listed
// aircraft's (owner's choice, 2026-12-27: "Only for my account"). Who the
// owner is, is decided by ownerAccess.ts (auth.ts's own check), and every route
// builds the two answers apart: nothing made for the owner is kept where a
// visitor's answer is read from, and both leave with `no-store`.
//
// An operator missing from the table is held back, never shown by mistake. Add
// one only when it flies scheduled passenger or cargo service under that code.

import { nothingHidden } from "./hiddenAircraft";
import { industryLadd } from "./industryLadd";
import { isOwnerSession } from "./ownerAccess";

export const SCHEDULED_AIRLINES: ReadonlySet<string> = new Set((
  // United States: airlines, their regional partners, cargo airlines
  "AAL DAL UAL SWA JBU ASA NKS FFT AAY HAL SCX MXY VXP SKW RPA ENY JIA PDT EDV GJS ASH UCA AWI QXE KAP "
  + "FDX UPS GTI ABX ATN CKS PAC "
  // Canada
  + "ACA JZA ROU WJA WEN POE TSC FLE CJT "
  // Mexico, Central and South America, Caribbean
  + "AMX SLI VOI VIV CMP AVA LAN LPE TAM ARG GLO AZU BHS CAY BWA "
  // Europe
  + "BAW VIR DLH AFR KLM SWR AUA BEL IBE TAP EIN SAS FIN LOT ICE THY NBT CFG ITY AEA FBU CRL OCN CLX GEC "
  // Middle East and Africa
  + "UAE QTR ETD ELY SVA RJA KAC MSR ETH RAM KQA "
  // Asia and Pacific
  + "JAL ANA NCA TZP KAL AAR APZ CPA SIA EVA SJX CAL CES CSN CCA CHH CXA CKK HVN PAL AIC QFA ANZ FJI THT"
).split(/\s+/));

/** Is this a scheduled airline's flight number (three-letter code, then a number)? */
export function isScheduledAirlineFlight(callsign: string | null | undefined): boolean {
  const m = /^([A-Z]{3})\d{1,4}[A-Z]{0,2}$/.exec(String(callsign ?? "").trim().toUpperCase());
  return !!m && SCHEDULED_AIRLINES.has(m[1]);
}

/** true = hold this flight's filed plan back until the FAA's list is in place */
export type PlanHold = (callsign: string | null | undefined) => boolean;

export function planHold(listReady: () => boolean): PlanHold {
  return (callsign) => !isScheduledAirlineFlight(callsign) && !listReady();
}

/** the server's own rule: the list decides once it is in place and in date */
export const holdUnlistedPlan: PlanHold = planHold(() => industryLadd().state().ready);

/** Is this the signed-in owner, and may the owner be shown held plans? Only until a list has
 *  been put in place: from then on the list decides for everyone, and when it goes out of
 *  date or can't be read, held plans are held for the owner too. */
export const ownerExempt = (req: object): boolean => nothingHidden() && isOwnerSession(req);
/** the rule for the one asking: none for the exempt owner */
export const holdFor = (req: object, hold: PlanHold | undefined): PlanHold | undefined => (ownerExempt(req) ? undefined : hold);

export const PLAN_HELD_NOTE =
  "Filed plans are shown for scheduled airline flights only for now: private and charter flights are held back until the FAA's privacy list is in place on this server. This says nothing about whether a plan exists.";
