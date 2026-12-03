# Real iOS traces (held-out test set)

**Never train on these files.** They are the real-phone test set used to check that the simulator matches a real iPhone (issue #3).

Each `*.jsonl` file is one task. Each line is one step:

```json
{"trace_id": "settings_silent_mode_on", "task": "Turn on Silent Mode.", "step": 5,
 "before_elements": ["@e1 Button \"Settings\" @(38,81)", "..."],
 "action": "tap", "args": {"ref": "@e4"},
 "after_elements": ["..."],
 "source": "mobilerun-cloud", "held_out": true}
```

- **Elements** use the same one-line format as `../snapshots/`, and the same PII scrubbing. `@eN` refs are numbered in screen order, so `args.ref` points into `before_elements`.
- **Actions** follow the simulator tool schema in `phoneref/schema.py`: `tap`, `type` (`ref`, `text`), `swipe`, `open_app`, `back` and `home`.
- **Source:** recorded live on a Mobilerun cloud iPhone (iOS 27) with dummy data only: Alex Rivera, Alex Morgan, Taylor Chen, `example.com` addresses and `(555) 010-01xx` numbers.
  - Not the team's iPhone 14 Pro.
  - Mobilerun gives element centers only, so there are no sizes.
  - Focused text fields read `•••`.
- **Real quirks are kept on purpose**, because they are what the simulator has to match:
  - Settings reopens on the last page you visited.
  - A notification-permission prompt appears the first time Calendar launches.
  - Settings search ranks "Bluetooth, Privacy & Security" above the main Bluetooth page.
  - Turning Bluetooth off asks for confirmation first ("Turn off Bluetooth?").
  - The Notes editor's back button is labelled "Search" after you open a note from search.
  - Phone search shows "No Results" before you type anything.
- **Scrubbing:** real nearby Wi-Fi names are replaced with `Example-WiFi`, `Example-WiFi-2`, and so on.
- **Scrubbing (second pass, snapshots and traces):** the home city is a fake (Sacramento) everywhere, with Maps distances to match; World Clock uses stock cities; personal apps and folders on the home screen and in notification settings are stock Apple apps; keyboard and device identifiers, Reminders account and list ids, shared links, and kids/games App Store suggestions are neutral placeholders.

Rebuild a trace from recorded states with `scripts/build_mobilerun_trace.py` (see its docstring).
