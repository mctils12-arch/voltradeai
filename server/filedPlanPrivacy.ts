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
// WITH THE LIST IN PLACE a plan is shown when the aircraft that flies it is known and not on the
// list. A call sign alone says nothing about a listed tail, so a charter's flight number whose
// aircraft neither the plan nor the live map names stays held back (planHold), and one whose
// aircraft is listed answers as if nobody had filed it (planHidden).
//
// THE SIGNED-IN OWNER, until a list has been put in place, sees every plan except a listed
// aircraft's (owner's choice, 2026-12-27: "Only for my account"). From then on the list decides
// for the owner too, unless the owner's own switch is on (ownerPlaneView.ts; locked). Who the
// owner is, is decided by ownerAccess.ts (auth.ts's own check), and every route
// builds the two answers apart: nothing made for the owner is kept where a
// visitor's answer is read from, and both leave with `no-store`.
//
// An operator missing from the table is held back, never shown by mistake. Add
// one only when it flies scheduled passenger or cargo service under that code.

import { isHidden, nothingHidden } from "./hiddenAircraft";
import { industryLadd } from "./industryLadd";
import { isOwnerSession } from "./ownerAccess";
import { nNumberToIcao, normalizeNNumber } from "../shared/nNumber";
import type { DeviationTracker } from "./flightPlans";
import type { PlanVersionStore } from "./flightPlanVersionStore";
import type { SwimPlanStore } from "./swimSfdps";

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

/** the aircraft flying under a call sign now, as public receivers name it (globalAircraft.ts) */
export type LiveTail = (callsign: string) => { hex: string | null; registration: string | null } | null;
let liveTail: LiveTail | null = null;
export function setLiveTail(fn: LiveTail): () => void { liveTail = fn; return () => { if (liveTail === fn) liveTail = null; }; }

const usTail = (s: string | null | undefined): boolean => { const id = String(s ?? "").trim().toUpperCase(); return !!id && normalizeNNumber(id) === id && nNumberToIcao(id) != null; };
/** Is it known which aircraft flies this plan, so that it can be looked up on the list? */
export function tailKnown(callsign: string | null | undefined, registration?: string | null): boolean {
  if (registration || usTail(callsign)) return true;
  return !!callsign && !!liveTail?.(callsign)?.registration;
}

export interface PlanIds { callsign: string | null | undefined; registration?: string | null; hex?: string | null }
/** Is this filed plan a listed aircraft's? By its call sign, the tail it names, the address asked
 *  about, or the aircraft that flies under the call sign now. `atSec` = the time of a past record. */
export function planHidden(p: PlanIds, atSec: number | null = null): boolean {
  if (nothingHidden()) return false;
  if (isHidden({ callsign: p.callsign, registration: p.registration, hex: p.hex }, atSec)) return true;
  const who = p.callsign ? liveTail?.(p.callsign) : null;
  return !!who && isHidden(who, atSec);
}

/** true = hold this flight's filed plan back: the list is not in place, or it can't be asked because nothing names the aircraft */
export type PlanHold = (callsign: string | null | undefined, registration?: string | null) => boolean;

export function planHold(listReady: () => boolean): PlanHold {
  return (callsign, registration) => !isScheduledAirlineFlight(callsign) && (!listReady() || !tailKnown(callsign, registration));
}

/** the server's own rule: the list decides once it is in place and in date */
export const holdUnlistedPlan: PlanHold = planHold(() => industryLadd().state().ready);

/** What the owner's own switch keeps apart from every store here (ownerPlaneView.ts): the plans of
 *  listed aircraft, heard while it is on. */
export interface OwnerPlans { swim: SwimPlanStore; versions: PlanVersionStore; tracker: DeviationTracker }
let ownerSwitch: (() => OwnerPlans | null) | null = null;
export function setOwnerSwitch(fn: (() => OwnerPlans | null) | null): void { ownerSwitch = fn; }
/** those plans for this request: the signed-in owner with the switch on, else null */
export const ownerPlansFor = (req: object): OwnerPlans | null => (isOwnerSession(req) ? ownerSwitch?.() ?? null : null);
/** for a reader that is told it answers the owner (aircraftFind.ts `all`) */
export const ownerPlansOn = (): OwnerPlans | null => ownerSwitch?.() ?? null;

/** Is this the signed-in owner, and may the owner be shown held plans? Until a list has been put
 *  in place, and after that only with the switch on. */
export const ownerExempt = (req: object): boolean => isOwnerSession(req) && (nothingHidden() || ownerSwitch?.() != null);
/** the rule for the one asking: none for the exempt owner */
export const holdFor = (req: object, hold: PlanHold | undefined): PlanHold | undefined => (ownerExempt(req) ? undefined : hold);

export const PLAN_HELD_NOTE =
  "Filed plans are shown for scheduled airline flights only for now: private and charter flights are held back until the FAA's privacy list is in place on this server. This says nothing about whether a plan exists.";
