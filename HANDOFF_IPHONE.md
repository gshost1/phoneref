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
- [ ] 20–30 real traces pushed to `data/real_ios/traces/`
- [ ] Host RAM confirmed (whether your Mac/Linux box has 16 GB+ RAM to run the 8.45 GB Ora `2.6bpw` GGUF locally)
