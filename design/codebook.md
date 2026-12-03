# Codebook: obstacles to charging an electric vehicle at home

Written 2026-11-13 from the 60-document development set, before the 240-document coding set was read.
Unit of coding: one question (title + body). Every code is 0 or 1. Codes can co-occur.
Code only what the asker states or clearly describes. Do not infer from what is typical.

**Step 1. Relevance.** Code `EV` first. If `EV` = 0, set every other code to 0.

| Code | Name | Code 1 when the question ... | Code 0 when ... |
|---|---|---|---|
| `EV` | About home EV charging | is about charging an electric vehicle at a home or other residential building: installing, wiring, sizing or using a charger, outlet or circuit meant for an EV. | the EV is only an aside in a question about something else, or the text never mentions vehicle charging (many "wall connector" questions are about plumbing, TVs or lighting). |
| `CAPACITY` | Not enough electrical capacity | asks or worries whether the panel, service, sub-panel or feeder can supply the charger: load calculation, "do I have capacity left", full panel, service or panel upgrade, a small service (60-125 A) named as a limit. | it only states a breaker size for the new circuit with no doubt about supply. |
| `SHARE` | Reuse or share an existing circuit | plans to use, split, switch or convert an existing 240 V outlet or circuit (dryer, range, welder, pool or spa heater, old receptacle) for the EV. | a completely new circuit is planned and no existing one is reused. |
| `ROUTE` | Wiring route or distance | asks how to physically get power to where the car parks: cable or conduit through walls or ceilings, a long run, a detached garage or outbuilding, trenching or burial, mounting on an exterior wall. | the charger is next to the panel and routing is not discussed. |
| `CODE` | Code, safety or equipment specification | asks whether a design is safe or meets code: wire gauge, breaker size, GFCI, grounding, receptacle type, continuous-load rule, permit or inspection. | no question about safety, code or component specification. |
| `OLDHOME` | Older home or legacy equipment | says the home or its electrical system is old, dated or obsolete, gives a build year before 1990, or names legacy equipment (fuse box, split-bus panel, obsolete receptacle such as NEMA 10-30 / 10-50, aluminium branch wiring, knob-and-tube, ungrounded circuits). | the home is described as new or recently built, or age is not mentioned and no legacy equipment is named. A 100 A service alone is not enough. |
| `SHARED` | Shared or rented property | lives in a condo, apartment, townhouse association or rental, or mentions an HOA, landlord, tenants, a shared meter or shared parking, so the asker does not fully control the wiring or the parking space. | a detached house the asker owns, or tenure is not mentioned. |
| `COST` | Cost | mentions price, quotes, wanting to save money, or avoiding an electrician or an upgrade because of expense. | cost is not mentioned. |
| `LOWPOWER` | Reduced-power workaround | plans to charge at less than a full Level 2 circuit or to manage load: 120 V charging, turning the charger's amperage down, a load-sharing or load-management device, a portable unit as a compromise. | a full-power dedicated circuit is planned with no reduction. |
| `NOGARAGE` | Outdoor or no-garage parking | says the car is parked or charged outdoors: driveway, carport, street, yard, shared lot, or the outlet or charger must be mounted outside. | the car charges inside a garage, or the location is not stated. |

**Examples from the development set (paraphrased)**
- An owner wants a switch so the dryer outlet can also feed the car charger: `EV`, `SHARE`.
- A third-floor condo resident asks whether a 240 V outlet can be added at an outdoor parking space beside the building's meters: `EV`, `SHARED`, `NOGARAGE`, `ROUTE`.
- A buyer of a 1968 house finds a 60 A main and asks how to upgrade panels before adding loads, with no mention of a vehicle: `EV` = 0.
- An owner sets a 40 A charger to 32 A and asks whether loading a breaker to 90% is safe: `EV`, `CODE`, `LOWPOWER`.
- A question about connecting a refrigerator water line: `EV` = 0, all other codes 0.
