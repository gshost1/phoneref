"""PhoneBackend for Mobilerun cloud iPhones, driven directly over the REST API (stdlib only).

Mobilerun serves the iOS accessibility tree as JSON (`GET /devices/{id}/ui-state`) and takes coordinate actions
(`/tap`, `/swipe`, `/keyboard`, `/global`, `/apps/{bundle}`). This backend turns that tree into the same compact
`@eN` Snapshot the model was trained on (via `phoneref.tree.render_snapshot`) and maps the 9-tool schema onto the
REST actions, so a fine-tuned model can drive a cloud iPhone with no MCP hop.

Conventions
- `Element.x/y` are the element *center* in logical points (393x852), exactly like `iphone_list_elements`
  (`@(x,y) WxH`); a tap therefore posts `(el.x, el.y)` unchanged.
- Mobilerun marks many SpringBoard/Settings nodes `isClickable=true`, so interactivity primarily comes
  from the XCUI class name (`Button`, `SearchField`, ...) through `Element.interactive`, plus list-row
  promotion (`StaticText` with `isClickable=true` in list apps like Notes/Contacts/Reminders becomes
  `Cell`, while `isClickable=false` headers stay plain `StaticText`).
- The API key is read from an argument, `MOBILERUN_API_KEY`, or a key file (default
  `~/.config/phoneref/mobilerun.key`). It lives only in a private attribute and is scrubbed from every error
  message, repr and log line.
"""

from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Callable
from urllib import error as urlerror
from urllib import parse as urlparse
from urllib import request as urlrequest

from phoneref.backend import BackendError, PhoneBackend
from phoneref.schema import resolve_bundle_id
from phoneref.tree import Element, Snapshot, render_snapshot

DEFAULT_BASE_URL = "https://api.mobilerun.ai/v1"
DEFAULT_KEY_FILE = "~/.config/phoneref/mobilerun.key"
ENV_API_KEY = "MOBILERUN_API_KEY"
ENV_KEY_FILE = "MOBILERUN_API_KEY_FILE"
ENV_DEVICE_ID = "MOBILERUN_DEVICE_ID"
ENV_BASE_URL = "MOBILERUN_BASE_URL"

SPRINGBOARD = "com.apple.springboard"
GLOBAL_ACTION_HOME = 2  # Android-style global action enum; verified to return iOS to the Home Screen
KEY_ENTER = 66  # Android KeyEvent code; the keyboard endpoint takes Android key codes
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_MAX_ERROR_BODY = 300
_MAX_ERROR_READ_BYTES = 16 * 1024
_MAX_RESPONSE_BYTES = 16 * 1024 * 1024
_BUNDLE_ID_RE = re.compile(r"^[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+){2,}$")

# XCUI class names Mobilerun reports -> the kinds `phoneref.tree` knows.
_KIND_ALIASES = {
    "SecureTextField": "TextField",
    "Keyboard": "Key",
    "Key": "Key",
    "Toggle": "Switch",
}
_SKIPPED_KINDS = frozenset({"Application", "Window"})
# iOS 27 apps where Mobilerun exposes tappable list rows as StaticText(isClickable=True) with no Cell wrapper,
# while non-interactive section/screen headers have isClickable=False.
_CLICKABLE_LIST_ROW_APPS = frozenset(
    {
        "com.apple.mobilenotes",
        "com.apple.MobileAddressBook",
        "com.apple.reminders",
        "com.apple.mobilecal",
        "com.apple.mobilemail",
        "com.apple.MobileSMS",
    }
)
# Apps / fallback labels where wide clickable StaticText nodes are readouts or system tiles, not list rows.
_NO_GENERIC_CELL_PROMOTION = frozenset(
    {
        SPRINGBOARD,
        "com.apple.Preferences",
        "com.apple.mobiletimer",
        "com.apple.calculator",
        "",
        "unknown",
        "Settings",
        "Home",
        "SpringBoard",
        "Clock",
        "Calculator",
    }
)
_RETURN_KEY_LABELS = frozenset({"return", "search", "go", "send", "done", "join", "next"})
_KEY_LABELS = _RETURN_KEY_LABELS | {"shift", "delete", "space", "more", "numbers", "letters", "emoji"}
_BACK_LABELS = ("Back", "Cancel", "close", "Close")
# Top-left controls that look like a back chevron but are not navigation.
_NOT_BACK_LABELS = frozenset({"Edit", "Done", "Select", "Add", "Save", "Delete", "Compose", "New", "Sort", "Filter"})

Transport = Callable[[str, str, dict[str, str], "bytes | None", float], "tuple[int, bytes]"]


class _NoRedirect(urlrequest.HTTPRedirectHandler):
    """Never follow redirects: urllib would replay the Authorization header to whatever host answers."""

    def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:  # type: ignore[override]
        return None


_OPENER = urlrequest.build_opener(_NoRedirect)


def _urllib_transport(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
    req = urlrequest.Request(url, data=body, method=method, headers=headers)
    try:
        with _OPENER.open(req, timeout=timeout) as resp:  # noqa: S310 - scheme validated in __init__
            payload = resp.read(_MAX_RESPONSE_BYTES + 1)
            if len(payload) > _MAX_RESPONSE_BYTES:
                raise BackendError(f"Mobilerun {method} response exceeded {_MAX_RESPONSE_BYTES} bytes")
            return resp.status, payload
    except urlerror.HTTPError as exc:
        try:
            return exc.code, exc.read(_MAX_ERROR_READ_BYTES)
        finally:
            exc.close()


def _has_control_chars(text: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in text)


def _validate_path_id(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise BackendError(f"Mobilerun {label} must be a non-empty string")
    if _has_control_chars(value):
        raise BackendError(f"Mobilerun {label} must not contain control characters")
    cleaned = value.strip()
    if not cleaned or cleaned in (".", "..") or "/" in cleaned or "\\" in cleaned:
        raise BackendError(f"Invalid Mobilerun {label}")
    return cleaned


def _read_key_file(path: str | os.PathLike[str]) -> str:
    p = Path(path).expanduser()
    try:
        if not p.exists():
            raise BackendError(f"Mobilerun key file not found: {p}")
        if not p.is_file():
            raise BackendError(f"Mobilerun key path is not a regular file: {p}")
        return p.read_text(encoding="utf-8").strip()
    except BackendError:
        raise
    except (OSError, UnicodeDecodeError) as exc:
        raise BackendError(f"Mobilerun key file unreadable: {p} ({type(exc).__name__})") from None


def resolve_api_key(api_key: str | None = None, key_file: str | os.PathLike[str] | None = None) -> str:
    """Explicit api_key -> explicit key_file -> MOBILERUN_API_KEY -> MOBILERUN_API_KEY_FILE -> default path."""
    if api_key is not None and str(api_key).strip():
        key = str(api_key).strip()
    elif key_file is not None and str(key_file).strip():
        key = _read_key_file(key_file)
    elif (os.environ.get(ENV_API_KEY) or "").strip():
        key = os.environ[ENV_API_KEY].strip()
    else:
        key = _read_key_file(os.environ.get(ENV_KEY_FILE) or DEFAULT_KEY_FILE)
    if not key:
        raise BackendError("Mobilerun API key is empty: set MOBILERUN_API_KEY or fill the key file")
    if _has_control_chars(key):
        raise BackendError("Mobilerun API key must not contain control characters or newlines")
    return key


def _validate_base_url(base_url: str) -> str:
    if not isinstance(base_url, str) or _has_control_chars(base_url):
        raise BackendError("Invalid Mobilerun base URL")
    cleaned = base_url.strip()
    if not cleaned or any(ord(ch) <= 32 or ord(ch) == 127 for ch in cleaned):
        raise BackendError("Invalid Mobilerun base URL")
    parts = urlparse.urlsplit(cleaned)
    if parts.scheme not in ("https", "http") or not parts.hostname:
        raise BackendError(f"Invalid Mobilerun base URL scheme/host: {parts.scheme or '?'}://{parts.hostname or '?'}")
    if parts.username or parts.password:
        raise BackendError("Mobilerun base URL must not embed credentials")
    if parts.query or parts.fragment:
        raise BackendError("Mobilerun base URL must not contain query parameters or fragments")
    try:
        _ = parts.port
    except ValueError:
        raise BackendError("Invalid Mobilerun base URL port") from None
    if parts.scheme == "http" and parts.hostname not in _LOOPBACK_HOSTS:
        raise BackendError("Mobilerun base URL must be https (plain http is allowed only for loopback test servers)")
    return (parts.geturl()).rstrip("/")


class MobilerunBackend(PhoneBackend):
    """Drive a Mobilerun cloud iPhone through `https://api.mobilerun.ai/v1`."""

    def __init__(
        self,
        device_id: str | None = None,
        *,
        api_key: str | None = None,
        key_file: str | os.PathLike[str] | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
        settle: float = 0.8,
        launch_settle: float = 1.5,
        settle_polls: int = 1,
        settle_interval: float = 0.6,
        compact_ax: bool | None = None,
        screen_w: int = 393,
        screen_h: int = 852,
        transport: Transport | None = None,
    ) -> None:
        raw_device = device_id if device_id is not None else os.environ.get(ENV_DEVICE_ID)
        if not raw_device or not str(raw_device).strip():
            raise BackendError("Mobilerun device id required: pass --device-id or set MOBILERUN_DEVICE_ID")
        device = _validate_path_id(raw_device, "device id")
        self.device_id = device
        self._device_path = urlparse.quote(device, safe="")
        self.base_url = _validate_base_url(base_url or os.environ.get(ENV_BASE_URL) or DEFAULT_BASE_URL)
        self.__api_key = resolve_api_key(api_key, key_file)
        self.timeout = timeout
        self.settle = settle
        self.launch_settle = launch_settle
        self.settle_polls = max(0, settle_polls)
        self.settle_interval = settle_interval
        self.compact_ax = compact_ax
        self.screen_w = screen_w
        self.screen_h = screen_h
        self._transport: Transport = transport or _urllib_transport
        self._last_snapshot: Snapshot | None = None
        self._unfiltered_elements: list[Element] = []
        self._keyboard_visible = False
        self._focused_keys: set[tuple[str, str, int, int]] = set()
        self._return_keys: list[tuple[str, int, int]] = []
        self._apps: list[dict[str, Any]] | None = None
        self._recording_id: str | None = None

    def __repr__(self) -> str:
        return f"MobilerunBackend(device_id={self.device_id!r}, base_url={self.base_url!r})"

    # ------------------------------------------------------------------ HTTP

    def _redact(self, text: str) -> str:
        key = self.__api_key
        return text.replace(key, "***") if key else text

    def _request(
        self,
        method: str,
        path: str,
        body: Any = None,
        *,
        raw: bool = False,
    ) -> Any:
        """One REST call. Returns parsed JSON (`None` for an empty body), or bytes when `raw`."""
        url = f"{self.base_url}{path}"
        headers = {"Authorization": f"Bearer {self.__api_key}", "Accept": "application/json, image/png"}
        data: bytes | None = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        elif method in ("POST", "PUT", "PATCH"):
            headers["Content-Length"] = "0"
        try:
            status, payload = self._transport(method, url, headers, data, self.timeout)
        except BackendError:
            raise
        except TimeoutError:
            raise BackendError(f"Mobilerun {method} {path} timed out after {self.timeout:g}s") from None
        except (urlerror.URLError, OSError, http.client.HTTPException, ValueError) as exc:
            reason = getattr(exc, "reason", exc)
            raise BackendError(
                self._redact(f"Mobilerun {method} {path} failed: {type(reason).__name__}")
            ) from None
        if not 200 <= status < 300:
            raw_detail = payload[:_MAX_ERROR_READ_BYTES].decode("utf-8", "replace").strip()
            detail = self._redact(raw_detail)[:_MAX_ERROR_BODY]
            raise BackendError(self._redact(f"Mobilerun {method} {path} -> HTTP {status}: {detail}"))
        if raw:
            return payload
        if not payload.strip():
            return None
        try:
            return json.loads(payload)
        except ValueError:
            raise BackendError(f"Mobilerun {method} {path} returned non-JSON data") from None

    def _dev(self, suffix: str = "") -> str:
        return f"/devices/{self._device_path}{suffix}"

    # ------------------------------------------------------------- snapshot

    def _kind(
        self,
        node: dict[str, Any],
        keyboard_visible: bool,
        cx: int,
        cy: int,
        label: str,
        package: str = "",
        w: int = 0,
        h: int = 0,
        inside_interactive: bool = False,
    ) -> str:
        raw = str(node.get("className") or "Other")
        kind = _KIND_ALIASES.get(raw, raw)
        # Software keyboard keys are dropped by render_snapshot (kind "Key"); the API may list them as Buttons.
        kb_top = int(self.screen_h * 0.65)
        if kind == "Button" and keyboard_visible and cy >= kb_top and (len(label) == 1 or label.lower() in _KEY_LABELS):
            return "Key"
        onscreen = (
            w > 0
            and h > 0
            and 0 <= cx <= self.screen_w
            and int(self.screen_h * 0.11) <= cy <= self.screen_h
            and (not keyboard_visible or cy < kb_top)
        )
        if (
            kind == "StaticText"
            and label
            and not inside_interactive
            and onscreen
            and node.get("isClickable") is True
            and node.get("isEnabled") is not False
        ):
            if package in _CLICKABLE_LIST_ROW_APPS:
                return "Cell"
            if (
                package not in _NO_GENERIC_CELL_PROMOTION
                and w >= int(self.screen_w * 0.55)
                and h >= 34
            ):
                return "Cell"
        return kind

    def _elements(self, tree: dict[str, Any], keyboard_visible: bool, package: str = "") -> list[Element]:
        elements: list[Element] = []
        focused: set[tuple[str, str, int, int]] = set()
        returns: list[tuple[str, int, int]] = []

        def visit(node: dict[str, Any], depth: int = 0, inside_interactive: bool = False) -> None:
            if not isinstance(node, dict):
                return
            cls = str(node.get("className") or "")
            child_inside = inside_interactive
            if cls not in _SKIPPED_KINDS:
                el = self._node_to_element(
                    node, keyboard_visible, package, inside_interactive=inside_interactive
                )
                if el is not None:
                    elements.append(el)
                    if el.interactive:
                        child_inside = True
                    if node.get("isFocused"):
                        focused.add((el.kind, el.label, el.x, el.y))
                    if el.kind == "Key" and el.label.lower() in _RETURN_KEY_LABELS:
                        returns.append((el.label, el.x, el.y))
            if depth < 64:
                for child in node.get("children") or []:
                    visit(child, depth + 1, child_inside)

        visit(tree)
        self._focused_keys = focused
        self._return_keys = returns
        return elements

    def _node_to_element(
        self,
        node: dict[str, Any],
        keyboard_visible: bool,
        package: str = "",
        *,
        inside_interactive: bool = False,
    ) -> Element | None:
        b = node.get("boundsInScreen")
        if not isinstance(b, dict) or not b:
            return None
        try:
            left, top = int(b.get("left", 0)), int(b.get("top", 0))
            right, bottom = int(b.get("right", left)), int(b.get("bottom", top))
        except (TypeError, ValueError):
            return None
        w, h = max(0, right - left), max(0, bottom - top)
        cx, cy = left + w // 2, top + h // 2
        text = str(node.get("text") or "").strip()
        desc = str(node.get("contentDescription") or "").strip()
        label = (desc or text).replace("\n", " ")
        kind = self._kind(
            node,
            keyboard_visible,
            cx,
            cy,
            label,
            package,
            w,
            h,
            inside_interactive=inside_interactive,
        )
        value = ""
        if kind == "Switch":
            if node.get("isCheckable") or node.get("isChecked"):
                value = "1" if node.get("isChecked") else "0"
            elif text in ("0", "1", "On", "Off"):
                value = text
        elif text and desc and text != desc:
            value = text.replace("\n", " ")
        return Element(
            kind=kind,
            label=label,
            x=cx,
            y=cy,
            w=w,
            h=h,
            element_id=str(node.get("resourceId") or ""),
            value=value,
            selected=bool(node.get("isSelected")) and kind != "Switch",
            disabled=node.get("isEnabled") is False,
        )

    def snapshot(self, *, filter_text: str = "") -> Snapshot:
        state = self._request("GET", self._dev("/ui-state?filter=true"))
        if not isinstance(state, dict) or not isinstance(state.get("a11y_tree"), dict):
            raise BackendError("Mobilerun ui-state response has no a11y_tree")
        phone = state.get("phone_state") if isinstance(state.get("phone_state"), dict) else {}
        ctx = state.get("device_context") if isinstance(state.get("device_context"), dict) else {}
        bounds = ctx.get("screen_bounds") if isinstance(ctx.get("screen_bounds"), dict) else {}
        try:
            bw = int(bounds.get("width") or 0)
            bh = int(bounds.get("height") or 0)
            if bw > 0:
                self.screen_w = bw
            if bh > 0:
                self.screen_h = bh
        except (TypeError, ValueError):
            pass
        keyboard = bool(phone.get("keyboardVisible"))
        self._keyboard_visible = keyboard
        bundle = str(phone.get("packageName") or "").strip() or str(phone.get("currentApp") or "").strip() or "unknown"
        elements = self._elements(state["a11y_tree"], keyboard, bundle)
        self._unfiltered_elements = elements
        snap = render_snapshot(
            elements,
            bundle_id=bundle,
            filter_text=filter_text,
            compact=self.compact_ax,
            screen_w=self.screen_w,
            screen_h=self.screen_h,
        )
        self._last_snapshot = snap
        return snap

    def _after_action(self, settle: float | None = None) -> Snapshot:
        """Sleep for the UI to settle, then re-read; one bounded re-poll if nothing changed yet."""
        before = self._last_snapshot.text if self._last_snapshot else None
        time.sleep(self.settle if settle is None else settle)
        snap = self.snapshot()
        polls = 0
        while before is not None and snap.text == before and polls < self.settle_polls:
            time.sleep(self.settle_interval)
            snap = self.snapshot()
            polls += 1
        return snap

    def _resolve_ref(self, ref: str) -> Element:
        if self._last_snapshot is None:
            self.snapshot()
        assert self._last_snapshot is not None
        return self._last_snapshot.get(ref)

    # -------------------------------------------------------------- actions

    def _post_tap(self, x: int, y: int) -> None:
        self._request("POST", self._dev("/tap"), {"x": int(x), "y": int(y)})

    def tap(self, ref: str) -> Snapshot:
        el = self._resolve_ref(ref)
        self._post_tap(el.x, el.y)
        return self._after_action()

    def _press_return(self) -> None:
        """Submit the focused field: tap the keyboard's return/search key if the tree lists one, else send Enter."""
        if self._return_keys:
            _label, x, y = self._return_keys[0]
            self._post_tap(x, y)
            return
        self._request("PUT", self._dev("/keyboard"), {"key": KEY_ENTER})

    def type_text(
        self,
        ref: str,
        text: str,
        *,
        clear: bool = False,
        submit: bool = False,
    ) -> Snapshot:
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        el = self._resolve_ref(ref)
        already_focused = self._keyboard_visible and (el.kind, el.label, el.x, el.y) in self._focused_keys
        if not already_focused:
            self._post_tap(el.x, el.y)
            time.sleep(0.4)
        self._request("POST", self._dev("/keyboard"), {"text": text, "clear": bool(clear)})
        if submit:
            time.sleep(0.2)
            self._press_return()
        return self._after_action()

    def swipe(self, direction: str) -> Snapshot:
        w, h = self.screen_w, self.screen_h
        cx, cy = w // 2, h // 2
        # `up` drags bottom -> top (scrolls content down), matching IphoneControlBackend.
        if direction == "up":
            coords = (cx, int(h * 0.72), cx, int(h * 0.28))
        elif direction == "down":
            coords = (cx, int(h * 0.28), cx, int(h * 0.72))
        elif direction == "left":
            coords = (int(w * 0.82), cy, int(w * 0.18), cy)
        elif direction == "right":
            coords = (int(w * 0.18), cy, int(w * 0.82), cy)
        else:
            raise ValueError(f"direction must be one of up/down/left/right, got {direction!r}")
        return self._swipe_coords(*coords)

    def _swipe_coords(self, x1: int, y1: int, x2: int, y2: int, duration: int = 300) -> Snapshot:
        self._request(
            "POST",
            self._dev("/swipe"),
            {"startX": x1, "startY": y1, "endX": x2, "endY": y2, "duration": duration},
        )
        return self._after_action()

    def _installed_apps(self) -> list[dict[str, Any]]:
        if self._apps is None:
            data = self._request("GET", self._dev("/apps"))
            if isinstance(data, dict):
                data = data.get("items") or data.get("apps") or []
            self._apps = [a for a in (data or []) if isinstance(a, dict)]
        return self._apps

    def _lookup_app(self, name: str) -> str | None:
        wanted = name.strip().lower()
        for app in self._installed_apps():
            pkg = str(app.get("packageName") or "")
            if pkg.lower() == wanted or str(app.get("label") or "").strip().lower() == wanted:
                return pkg or None
        return None

    def open_app(self, app: str) -> Snapshot:
        if not isinstance(app, str):
            raise ValueError("app must be a non-empty app name or bundle ID")
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in app):
            raise ValueError("app must not contain control characters")
        cleaned = app.strip()
        if not cleaned or cleaned in (".", ".."):
            raise ValueError("app must be a non-empty app name or bundle ID")
        try:
            target = resolve_bundle_id(cleaned)
        except ValueError:
            target = None
        if target is None or (target == cleaned and not _BUNDLE_ID_RE.match(cleaned)):
            looked_up = self._lookup_app(cleaned)
            if looked_up is not None:
                target = looked_up
            elif target is None:
                raise BackendError(f"App {cleaned!r} is not installed on this Mobilerun device") from None
        target = _validate_path_id(target, "bundle id")
        if target == SPRINGBOARD:
            return self.home()
        # An empty body is rejected with HTTP 400: the API requires a JSON object.
        self._request("PUT", self._dev(f"/apps/{urlparse.quote(target, safe='')}"), {})
        return self._after_action(self.launch_settle)

    def home(self) -> Snapshot:
        self._request("POST", self._dev("/global"), {"action": GLOBAL_ACTION_HOME})
        return self._after_action()

    def _find_back_button(self) -> Element | None:
        snap = self._last_snapshot
        if snap is None or snap.bundle_id == SPRINGBOARD:
            return None
        candidates = self._unfiltered_elements or list(snap.refs.values())
        for el in candidates:
            if el.disabled or not el.interactive:
                continue
            if el.element_id == "BackButton" or el.label in _BACK_LABELS:
                return el
        # Mobilerun gives no ids: an iOS nav-bar back button is the top-left Button whose label is the previous title.
        max_left = max(24, int(self.screen_w * 0.08))
        max_y = max(110, int(self.screen_h * 0.14))
        max_w = max(160, int(self.screen_w * 0.42))
        for el in candidates:
            if (
                not el.disabled
                and el.kind == "Button"
                and el.label not in _NOT_BACK_LABELS
                and el.x - el.w // 2 <= max_left
                and 30 <= el.y <= max_y
                and 0 < el.w <= max_w
            ):
                return el
        return None

    def back(self) -> Snapshot:
        if self._last_snapshot is None:
            self.snapshot()
        el = self._find_back_button()
        if el is not None:
            self._post_tap(el.x, el.y)
            return self._after_action()
        return self._swipe_coords(12, self.screen_h // 2, int(self.screen_w * 0.65), self.screen_h // 2)

    # ------------------------------------------------------ demo capture etc.

    def list_devices(self) -> list[dict[str, Any]]:
        data = self._request("GET", "/devices")
        items = data.get("items") if isinstance(data, dict) else data
        if not isinstance(items, list):
            return []
        return [d for d in items if isinstance(d, dict)]

    def screenshot_bytes(self) -> bytes:
        """PNG of the current screen (never saved server-side)."""
        return self._request("POST", self._dev("/screenshots"), raw=True)

    def list_recordings(self) -> list[dict[str, Any]]:
        data = self._request("GET", self._dev("/recordings"))
        if isinstance(data, dict):
            items = data.get("items")
            if items is None:
                items = data.get("recordings")
        else:
            items = data
        if not isinstance(items, list):
            return []
        return [r for r in items if isinstance(r, dict)]

    def start_recording(self, name: str = "phoneref") -> str:
        info = self._request("POST", self._dev("/recordings"), {"name": name})
        raw_rid = info.get("id") if isinstance(info, dict) else None
        if not raw_rid:
            raise BackendError("Mobilerun recording start returned no id")
        rid = _validate_path_id(raw_rid, "recording id")
        self._recording_id = rid
        return rid

    def stop_recording(self, recording_id: str | None = None) -> dict[str, Any]:
        raw_rid = recording_id if recording_id is not None else self._recording_id
        if not raw_rid:
            raise BackendError("no recording in progress")
        rid = _validate_path_id(raw_rid, "recording id")
        info = self._request("POST", self._dev(f"/recordings/{urlparse.quote(rid, safe='')}"))
        if self._recording_id == rid:
            self._recording_id = None
        return info if isinstance(info, dict) else {}
