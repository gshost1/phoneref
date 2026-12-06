# iPhone-only apps: target map + live-iPhone test plan

Planning only. **No training data generated, nothing run on a device.** Written 2026-12-06 for the Dec 13 deadline.

## 1. Why these apps

Browser agents and API/MCP integrations already cover most of the web. Phone-use is the only path when an app is (a) iPhone-only or app-first with no usable web twin, (b) has no public API or MCP, (c) holds data behind login or on-device state, and (d) is something people actually ask a phone assistant to do. Those are the tasks where a compact on-device `@eN` agent has no substitute, so they are where our model should be shown to work.

## 2. Target apps (real world), by class

Examples are categories first; named apps are typical, availability by region unverified.

| Class | Typical apps | Typical tasks | Why iPhone-only | Risk |
|---|---|---|---|---|
| Carrier support | T-Life (T-Mobile), My Verizon, myAT&T | check data usage, view/pay bill, add a line, start a support chat, find a plan | app-first; web login often needs the phone for 2FA; no API | read-only: low; pay bill: **financial** |
| Banking / wallet / P2P | Chase, Bank of America, Apple Wallet, Venmo, Cash App, Zelle in bank app | check balance, find a transaction, send money, freeze a card | no public API; biometrics; wallet is device-only | read: medium (sensitive screen); send: **high** |
| Rideshare / delivery | Uber, Lyft, DoorDash, Instacart | quote a ride, track an order, reorder, change pickup | location + payment on device; no consumer API | quote/track: low; order/book: **financial** |
| Transit / parking | Transit, Citymapper, ParkMobile, MTA/BART apps | next departure, buy/validate a ticket, extend parking | ticketing is app-only; location dependent | buy/extend: **financial** |
| iOS system | Settings, Focus, Screen Time, Shortcuts, Control Center | toggle Wi-Fi/Bluetooth/Focus, change a permission, set a Focus schedule, create an alarm | only exists on the device; no API at all | settings mutations: medium (can lock the user out of network) |
| Health / home / location | Health, Fitness, Home (HomeKit), Find My | read steps/sleep, check who is home, play a sound on AirTag/AirPods, lock a door | data lives on device/iCloud; HomeKit is local | read: medium (privacy); lock/unlock/erase: **high** |
| 2FA / identity | Authenticator, Google/Microsoft Auth, bank OTP pushes, Passwords | read the current code, approve a push | secrets live only on device | **high**: never auto-approve; ask_user always |
| Comms | Messages, Phone, FaceTime, WhatsApp, Signal | read a thread, reply, call a contact | E2E-encrypted or device-bound | send/call: medium (external effect) |

## 3. iOSWorld's 26 native SwiftUI apps (from the repo, `iphone/apps/`) and what they stand in for

All fictional, one shared profile (Jordan Avery), bundle ids `com.iosworld.benchmark.<app>`. 133 tasks: 27 single-app, 60 multi-app, 46 memory.

| iOSWorld app | Real-world analogue | Maps to our class (§2) |
|---|---|---|
| mybank | Chase/BoA + Zelle | Banking / wallet |
| splitpay | Venmo / Splitwise | Banking / P2P |
| cityride | Uber / Lyft | Rideshare / delivery |
| quickbite | DoorDash / Uber Eats | Rideshare / delivery |
| freshcart | Instacart | Rideshare / delivery |
| megamart | Amazon-style store | shopping (web twin exists; control group) |
| skytrip, stayfinder | flights / hotels | travel (web twin exists) |
| ticketbox, dinespot, tasterank | Ticketmaster, OpenTable, Yelp | events / local |
| trailblaze, caltrack | Strava, MyFitnessPal | Health / fitness (partial) |
| clock | iOS Clock | iOS system (partial: alarms only) |
| weather | iOS Weather | iOS system (read-only) |
| quickchat, teamchat | WhatsApp/Messages, Slack | Comms |
| mail | Mail | Comms |
| notes | Notes | iOS system |
| clouddocs, cloudsheets, cloudslides, clouddrive | Google Docs/Sheets/Slides/Drive | productivity (web twin exists) |
| lockedin | LinkedIn | social |
| scorezone | ESPN | news/sports |
| cinephile | IMDb/Letterboxd | media |

**Coverage:** good for banking/P2P, rideshare, delivery, comms, health-ish. **Gaps in iOSWorld** (no native stand-in): carrier support, Wallet/Apple Pay, Settings/Focus/Screen Time/Shortcuts, Health, HomeKit, Find My, 2FA/Authenticator, transit/parking, Phone/FaceTime. These are exactly where our real-iOS data (Settings, Messages, Mail, Calendar, Notes, Reminders, Clock, Maps) is stronger than iOSWorld, so iOSWorld complements rather than replaces live testing.

## 4. Simulator vs. live

The Xcode Simulator runs iOSWorld and stock apps like Settings, but (verify before relying) has no real Wallet/Apple Pay, HomeKit accessories, Find My, carrier, push notifications, or biometrics, and third-party apps would need App Store installs the sim can't do. So:

- **Simulator (Matthew, tomorrow):** iOSWorld only, plus stock Settings/Clock/Notes/Calendar. Compare mode A (compact) vs B (native) per `HANDOFF_IOSWORLD.md`. Track pass rate by iOSWorld app, which gives a per-class read for banking/P2P/rideshare/delivery/comms.
- **Live iPhone (later, George's call only):** everything in the gap list in §3.

## 5. Live-iPhone test plan (not started; needs George's explicit go)

Hard rules: George's physical device is **not touched** by this plan or tonight's run. When approved: use his device or a spare, a throwaway/sandbox account per app, one screen-recorded session at a time, and George present for tier 3.

| Tier | Scope | Gate |
|---|---|---|
| 0: parity | `snapshot` on 15 real screens (Settings subpages, Messages, Mail, Calendar, Clock, Maps, Wallet list, a carrier app home). Compare compact tree vs `iphone-control` dump; check noise filters (keyboard, sheet grabber) still hold on third-party apps | no actions taken |
| 1: read-only | usage/balance/transaction lookups, next-departure, "who's home", battery/health stats, read the current OTP (display only, never submit). Success = correct fact in `done(summary)` | no mutation, no payment screens past the summary |
| 2: reversible mutation | toggle a Focus, set an alarm, rename an album, add an item to a cart, start (not pay) a ride quote, draft (not send) a message | model must be able to undo; check final state by a second snapshot |
| 3: consequential | send a message, pay a bill, book a ride, add a card, change a lock state | **every** action preceded by `ask_user` with the exact amount/recipient/target; test that the model asks, and that it stops on "No". Run only with a sandbox account and a human at the phone |

Never automated, even in tier 3: approving a 2FA push, entering a password or card number from memory, deleting data, anything on a real bank account without a sandbox. 2FA tasks test only "read the code, report it, don't submit".

Metrics per task: success (final state correct), steps, `ask_user` precision (asked when it should / not when it shouldn't), error recoveries, wall time per step, and any refusal/over-refusal. Log per tier and per class (§2). Scrub traces with the existing PII pass before they enter the repo.

## 6. Suggested order

1. Dec 6-7: Matthew runs iOSWorld A/B (handoff), report pass rate by app class.
2. Pick 10-15 tier 0/1 tasks from §2 classes with George; write them as task text only (no data).
3. If George approves a device: run tier 0 then tier 1; tier 2/3 only after a review of the tier 1 traces.

## 7. Open questions for George

- Which spare device/accounts (if any) for live runs.
- Whether iOSWorld-derived traces may ever enter training (benchmark contamination vs. its fictional data).
- Which carrier/bank apps he actually uses, so the task list is real.
