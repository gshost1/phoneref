# Teammate Handoff: Real iPhone Capture & Live Eval (`Derrors/iphone-control`)

**Owner:** Teammate  
**Goal:** Handle all physical iPhone 14 Pro work so training, simulator, generator, and MCP/Grok Bot development can run in parallel without blocking on hardware.

---

## Why Your Part Matters
1. **Simulator Fidelity (Phase 1 — Dec 1–3):** Our Python simulator needs real iOS accessibility-tree snapshots so its `@eN` elements match real iOS apps (Messages, Mail, Calendar, Contacts, Notes, Settings, Reminders) — not made-up trees.
2. **Real Trace Replays (Phase 1 — Dec 2–4):** Recording 20–30 real multi-step traces lets us prove to Halo judges that our simulator matches real iPhone behavior.
3. **Live iPhone Benchmark & Videos (Phase 2 — Dec 6–8):** Running 30–50 tasks live on the iPhone 14 Pro (base `Inkling-2-Mini` vs our fine-tuned model) and recording side-by-side videos + the final Grok Bot demo.

---

## Phase 1: Setup & Screen Dumps (Do First — Dec 1–2)

### 1. Install `Derrors/iphone-control`
- Repo: https://github.com/Derrors/iphone-control
- Follow the README for macOS/Linux setup (USB or paired Wi-Fi; iOS 17–26 uses auto-signed WDA, iOS 27+ uses native zero-signing AX+HID).
- **Important:** Always set `IPHONE_CONTROL_LANG=en` (default output is Simplified Chinese!).
- Verify connection with `iphone_status` (check screen size, foreground app, ready state).

### 2. Dump 25–30 Real Accessibility-Tree Snapshots (`iphone_list_elements`)
Save raw outputs under `data/real_ios/snapshots/<app>_<screen>.json` (or `.txt`), using **dummy/safe test data only** (no personal messages, passwords, or private emails!).

Target screens to capture across core iOS apps:
- **Home Screen / App Switcher** (1–2 screens)
- **Messages** (4–5 screens): thread list, open conversation, compose new message, message with time/address/code
- **Mail** (4–5 screens): inbox list, open email, reply/compose, search results
- **Calendar** (3–4 screens): day/month view, event detail, new event form
- **Contacts** (3 screens): contact list, contact detail, search
- **Notes** (3–4 screens): notes list, open note, new/edit note
- **Reminders** (3 screens): lists, open list with items, new reminder form
- **Settings** (3–4 screens): main Settings, Wi-Fi/Bluetooth, Focus/Notifications, Display/Battery
- **System Dialogs** (2 screens): permission popup or delete confirmation alert

### 3. Record 20–30 Real Multi-Step Traces (Dec 2–4)
For 20–30 simple + cross-app tasks (using dummy contacts/events like "Alex Rivera", "Taylor Chen"):
- Log each step as JSONL: `{step, before_elements, action, args, after_elements}` under `data/real_ios/traces/`.
- Good examples:
  - Read a time/address from a dummy Message and create a Calendar event.
  - Look up a dummy Contact's email and draft a Mail message.
  - Check a Note for a grocery/todo list and add items to Reminders.
  - Toggle a Settings switch (e.g., Low Power Mode / Do Not Disturb).
- **Privacy rule:** Never commit real personal contacts, messages, phone numbers, or Apple ID emails.

### 4. Priority: Dump ~50 More Distinct Screens (Dec 2–5)
**Why:** more *distinct screens* beat more recorded tasks. Every new real screen goes into the simulator and becomes hundreds of synthetic training tasks. Right now the training set has only ~20 action patterns, and the simulator's **Messages and Mail screens are made up** (no real dumps yet). 50 new screens help the model more than 50 recorded traces.

**How:** one screen per file, dummy data only (same privacy rule as above):
```bash
IPHONE_CONTROL_LANG=en python3 scripts/capture_ios_snapshots.py capture \
  data/real_ios/snapshots/<app>_<screen>.txt --screen <app>_<screen>
```
Push in small batches (every ~10 screens) on a branch; don't wait until all 50 are done.

**Already captured (skip):** calendar main/new event, clock ×4, contacts new, home, notes main, reminders main/new, settings main/battery/bluetooth/display/focus/general/notifications/wifi.

**Capture list, in priority order:**
1. **Messages (missing, top priority):** thread list (with unread), open thread with a code/time/address in it, compose new, contact picker while typing a name, thread with two similar codes (old + new), search results, long thread scrolled up.
2. **Mail (missing, top priority):** inbox, open email, compose, reply, search results, email with an attachment/link, empty folder.
3. **Contacts:** list, contact detail, search with 2+ matches for one first name (e.g. two "Alex"), edit contact, delete-contact confirmation.
4. **Calendar:** event detail, edit event, delete-event confirmation, day view with several events, month view, search.
5. **Notes / Reminders:** open note with a list, edit note, reminder detail, list with completed items, empty list.
6. **Settings sub-pages:** Cellular, Sounds & Haptics, Privacy, a toggle-heavy page, any page with a search bar.
7. **Odd states (very valuable):** permission popup, "Are you sure?" alerts, share sheet, keyboard open over a form, loading/empty states, notification banner on top of an app, Spotlight search.
8. **One or two non-core apps:** e.g. Weather, Maps, App Store, Photos. Helps the model handle screens it has never seen.

**Rule of thumb:** if a screen *looks different* from everything already captured (a new layout, a popup, an empty state), capture it. A second copy of a similar screen adds little.

---

## Phase 2: Live Benchmark & Videos (Dec 6–8)

Once our fine-tuned `Inkling-2-Mini` checkpoint is frozen (Dec 7):
1. Run our `phoneref run --backend ios` CLI on **30–50 live tasks** on the iPhone 14 Pro:
   - Once with **base `Inkling-2-Mini`**
   - Once with **post-trained `Inkling-2-Mini`**
2. Save full execution logs (pass/fail, step count, latency, `ask_user` triggers) to `eval/live_ios_results.json`.
3. Screen-record **3–5 crisp side-by-side videos** (base failing or looping vs fine-tuned succeeding cleanly, including one `ask_user` confirmation before sending a message/deleting an event).
4. Record **1 end-to-end Grok Bot demo video**: prompt Grok Bot → Grok Bot calls `iphone_do` over Cloudflare Tunnel → local `Inkling-2-Mini` drives the iPhone 14 Pro → Grok Bot replies with the result.

---

## Checklist to Report Back
- [ ] `iphone-control` connected to iPhone 14 Pro with `IPHONE_CONTROL_LANG=en`
- [ ] iOS version & screen point dimensions noted (e.g., `393x852`)
- [ ] 25–30 sanitized `iphone_list_elements` snapshots pushed to `data/real_ios/snapshots/`
- [ ] ~50 more distinct screens pushed (Messages + Mail first), see Phase 1 step 4
- [ ] 20–30 real traces pushed to `data/real_ios/traces/` (kept out of training: they are our real-phone test set)
- [ ] Host RAM confirmed (whether your Mac/Linux box has 16 GB+ RAM to run the 8.45 GB Ora `2.6bpw` GGUF locally)
