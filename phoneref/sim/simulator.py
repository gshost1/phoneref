"""Stateful Python iPhone simulator grounded in real iOS 27.2.1 accessibility trees.

Implements `PhoneBackend` across 7 core apps (Messages, Mail, Calendar, Contacts,
Notes, Reminders, Settings) plus 1 held-out app (`Clock`) and an optional
held-out layout variant (`layout="compact_alt"`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from phoneref.backend import BackendError, PhoneBackend
from phoneref.schema import resolve_bundle_id
from phoneref.sim.state import (
    Alarm,
    CalendarEvent,
    Contact,
    EmailMessage,
    MessageItem,
    MessageThread,
    Note,
    PhoneState,
    Reminder,
    default_phone_state,
)
from phoneref.tree import Element, Snapshot, render_snapshot


@dataclass
class _ScreenEntry:
    screen: str
    params: dict[str, Any] = field(default_factory=dict)
    scroll: int = 0


class iPhoneSimulator(PhoneBackend):
    """Deterministic, stateful iPhone accessibility-tree simulator."""

    PAGE_SIZE = 6

    def __init__(
        self,
        state: PhoneState | None = None,
        *,
        layout: str = "default",
    ) -> None:
        self.state: PhoneState = state.clone() if state is not None else default_phone_state()
        self.layout: str = layout  # "default" or held-out "compact_alt"
        self.bundle_id: str = "com.apple.springboard"
        self._stack: list[_ScreenEntry] = [_ScreenEntry("home")]
        self._id_counter: int = 100
        self._last_snapshot: Snapshot | None = None
        self._tap_handlers: dict[str, Callable[[], None]] = {}
        self._type_handlers: dict[str, Callable[[str, bool, bool], None]] = {}

    def _next_id(self, prefix: str) -> str:
        self._id_counter += 1
        return f"{prefix}-{self._id_counter}"

    @property
    def current(self) -> _ScreenEntry:
        return self._stack[-1]

    def _push(self, screen: str, **params: Any) -> None:
        self._stack.append(_ScreenEntry(screen=screen, params=dict(params), scroll=0))

    def _pop(self) -> None:
        if len(self._stack) > 1:
            self._stack.pop()

    def _replace(self, screen: str, **params: Any) -> None:
        self._stack[-1] = _ScreenEntry(screen=screen, params=dict(params), scroll=0)

    def _lbl(self, default_label: str, alt_label: str) -> str:
        return alt_label if self.layout == "compact_alt" else default_label

    # ------------------------------------------------------------------
    # PhoneBackend interface
    # ------------------------------------------------------------------

    def snapshot(self, *, filter_text: str = "") -> Snapshot:
        raw_elements, tap_map, type_map, scroll_hint = self._build_screen()
        snap = render_snapshot(
            raw_elements,
            bundle_id=self.bundle_id,
            screen=self.current.screen,
            scroll_hint=scroll_hint,
            filter_text=filter_text,
            drop_noise=False,
        )
        # Map @eN refs to handlers using element identity (kind, label, element_id, x, y)
        self._tap_handlers = {}
        self._type_handlers = {}
        for ref, el in snap.refs.items():
            key = (el.kind, el.label, el.element_id, el.x, el.y)
            if key in tap_map:
                self._tap_handlers[ref] = tap_map[key]
            if key in type_map:
                self._type_handlers[ref] = type_map[key]
        self._last_snapshot = snap
        return snap

    def tap(self, ref: str) -> Snapshot:
        if self._last_snapshot is None:
            self.snapshot()
        assert self._last_snapshot is not None
        if ref not in self._last_snapshot.refs:
            raise BackendError(f"Unknown ref {ref!r} on screen {self.current.screen!r}")
        handler = self._tap_handlers.get(ref)
        if handler is not None:
            handler()
        return self.snapshot()

    def type_text(
        self,
        ref: str,
        text: str,
        *,
        clear: bool = False,
        submit: bool = False,
    ) -> Snapshot:
        if self._last_snapshot is None:
            self.snapshot()
        assert self._last_snapshot is not None
        if ref not in self._last_snapshot.refs:
            raise BackendError(f"Unknown ref {ref!r} on screen {self.current.screen!r}")
        el = self._last_snapshot.refs[ref]
        handler = self._type_handlers.get(ref)
        if handler is None:
            raise BackendError(f"Element {ref} ({el.kind} {el.label!r}) is not a text input")
        handler(text, clear, submit)
        return self.snapshot()

    def swipe(self, direction: str) -> Snapshot:
        if direction == "up":
            self.current.scroll += 1
        elif direction == "down":
            self.current.scroll = max(0, self.current.scroll - 1)
        elif direction == "right" and len(self._stack) > 1:
            self._pop()
        return self.snapshot()

    def open_app(self, app: str) -> Snapshot:
        bundle_id = resolve_bundle_id(app)
        if bundle_id == "com.apple.springboard":
            return self.home()
        self.bundle_id = bundle_id
        root_screen = {
            "com.apple.MobileSMS": "messages_list",
            "com.apple.mobilemail": "mail_list",
            "com.apple.mobilecal": "calendar_main",
            "com.apple.MobileAddressBook": "contacts_list",
            "com.apple.mobilenotes": "notes_list",
            "com.apple.reminders": "reminders_main",
            "com.apple.Preferences": "settings_main",
            "com.apple.mobiletimer": "clock_alarms",
        }.get(bundle_id)
        if root_screen is None:
            raise BackendError(f"Simulator does not support bundle_id {bundle_id!r}")
        self._stack = [_ScreenEntry(root_screen)]
        return self.snapshot()

    def back(self) -> Snapshot:
        if len(self._stack) > 1:
            self._pop()
        return self.snapshot()

    def home(self) -> Snapshot:
        self.bundle_id = "com.apple.springboard"
        self._stack = [_ScreenEntry("home")]
        return self.snapshot()

    # ------------------------------------------------------------------
    # Element builder helper
    # ------------------------------------------------------------------

    def _paginate(self, items: list[Any]) -> tuple[list[Any], str]:
        if len(items) <= self.PAGE_SIZE:
            self.current.scroll = 0
            return items, ""
        max_offset = max(0, len(items) - self.PAGE_SIZE)
        if self.current.scroll > max_offset:
            self.current.scroll = max_offset
        start = self.current.scroll
        end = min(len(items), start + self.PAGE_SIZE)
        return items[start:end], f"{start + 1}-{end}/{len(items)}"

    def _build_screen(
        self,
    ) -> tuple[
        list[Element],
        dict[tuple[str, str, str, int, int], Callable[[], None]],
        dict[tuple[str, str, str, int, int], Callable[[str, bool, bool], None]],
        str,
    ]:
        elements: list[Element] = []
        taps: dict[tuple[str, str, str, int, int], Callable[[], None]] = {}
        types: dict[tuple[str, str, str, int, int], Callable[[str, bool, bool], None]] = {}
        scroll_hint = ""

        def add(
            kind: str,
            label: str,
            *,
            element_id: str = "",
            value: str = "",
            x: int = 196,
            y: int | None = None,
            w: int = 361,
            h: int = 44,
            on_tap: Callable[[], None] | None = None,
            on_type: Callable[[str, bool, bool], None] | None = None,
        ) -> None:
            yy = y if y is not None else 90 + len(elements) * 52
            el = Element(
                kind=kind,
                label=label,
                element_id=element_id,
                value=value,
                x=x,
                y=yy,
                w=w,
                h=h,
            )
            elements.append(el)
            key = (el.kind, el.label, el.element_id, el.x, el.y)
            if on_tap is not None:
                taps[key] = on_tap
            if on_type is not None:
                types[key] = on_type

        def field_writer(params: dict[str, Any], field_key: str) -> Callable[[str, bool, bool], None]:
            def _write(text: str, clear: bool, _submit: bool) -> None:
                if clear or not params.get(field_key):
                    params[field_key] = text
                else:
                    params[field_key] = str(params[field_key]) + text
            return _write

        screen = self.current.screen
        params = self.current.params

        # ==================== HOME SCREEN ====================
        if screen == "home":
            unread_msgs = sum(t.unread for t in self.state.messages)
            unread_mail = sum(1 for m in self.state.emails if m.folder == "Inbox" and m.unread)
            apps = [
                ("Messages", f"{unread_msgs} unread messages" if unread_msgs else "", 60, 124),
                ("Mail", f"{unread_mail} unread emails" if unread_mail else "", 151, 124),
                ("Calendar", self.state.current_date, 242, 124),
                ("Contacts", "", 333, 124),
                ("Notes", "", 60, 222),
                ("Reminders", "", 151, 222),
                ("Settings", "", 242, 222),
                ("Clock", self.state.current_time, 333, 222),
            ]
            if self.layout == "compact_alt":
                apps = list(reversed(apps))
            for name, val, ax, ay in apps:
                add(
                    "Icon",
                    name,
                    value=val,
                    x=ax,
                    y=ay,
                    w=68,
                    h=91,
                    on_tap=lambda n=name: self.open_app(n),
                )

        # ==================== MESSAGES ====================
        elif screen == "messages_list":
            q = params.get("query", "")
            add("StaticText", "Messages", x=80, y=82, w=120, h=32)
            add(
                "Button",
                self._lbl("Compose", "New Message"),
                element_id="compose-button",
                x=355,
                y=82,
                w=36,
                h=36,
                on_tap=lambda: self._push("messages_compose", to="", body=""),
            )
            add(
                "SearchField",
                "Search",
                value=q or "Search",
                y=130,
                on_type=field_writer(params, "query"),
            )
            filtered = [
                t
                for t in self.state.messages
                if not q
                or q.lower() in t.contact_name.lower()
                or q.lower() in t.handle.lower()
                or any(q.lower() in m.text.lower() for m in t.messages)
            ]
            page, scroll_hint = self._paginate(filtered)
            for t in page:
                last_txt = t.messages[-1].text if t.messages else ""
                unread_tag = f"{t.unread} unread, " if t.unread else ""
                label = f"{t.contact_name} ({t.handle}): {unread_tag}{last_txt}"

                def _open_thread(thread_id: str = t.id) -> None:
                    for th in self.state.messages:
                        if th.id == thread_id:
                            th.unread = 0
                            break
                    self._push("messages_thread", thread_id=thread_id, draft="")

                add("Button", label, element_id=f"thread-{t.id}", on_tap=_open_thread)

        elif screen == "messages_thread":
            thread = next((t for t in self.state.messages if t.id == params["thread_id"]), None)
            add("Button", "Messages", element_id="BackButton", x=38, y=81, w=70, h=40, on_tap=self._pop)
            if thread is None:
                add("StaticText", "Conversation not found")
            else:
                add("StaticText", f"{thread.contact_name} ({thread.handle})", y=126)
                for m in thread.messages[-8:]:
                    add("StaticText", f"{m.sender} [{m.timestamp}]: {m.text}")
                add(
                    "TextField",
                    "Message",
                    element_id="message-input",
                    value=params.get("draft", ""),
                    on_type=field_writer(params, "draft"),
                )

                def _send_reply() -> None:
                    txt = str(params.get("draft", "")).strip()
                    if txt:
                        thread.messages.append(
                            MessageItem(
                                sender="me",
                                text=txt,
                                timestamp=f"{self.state.current_date} {self.state.current_time}",
                            )
                        )
                        params["draft"] = ""

                add("Button", "Send", element_id="send-button", on_tap=_send_reply)

        elif screen == "messages_compose":
            add("Button", "Cancel", element_id="cancel-button", x=38, y=81, w=60, h=36, on_tap=self._pop)
            add("StaticText", "New Message", x=196, y=82, w=120, h=24)
            add("TextField", "To", element_id="to-field", value=params.get("to", ""), on_type=field_writer(params, "to"))
            add(
                "TextField",
                "Message",
                element_id="message-field",
                value=params.get("body", ""),
                on_type=field_writer(params, "body"),
            )

            def _send_new_msg() -> None:
                to_val = str(params.get("to", "")).strip()
                body_val = str(params.get("body", "")).strip()
                if not to_val or not body_val:
                    return
                target = None
                for th in self.state.messages:
                    if to_val.lower() in (th.contact_name.lower(), th.handle.lower()):
                        target = th
                        break
                if target is None:
                    # Resolve contact handle if name matches Contacts
                    handle = to_val
                    name = to_val
                    for c in self.state.contacts:
                        if to_val.lower() in (c.full_name.lower(), c.phone.lower(), c.email.lower()):
                            name = c.full_name
                            handle = c.phone or c.email or to_val
                            break
                    target = MessageThread(id=self._next_id("msg"), contact_name=name, handle=handle)
                    self.state.messages.append(target)
                target.messages.append(
                    MessageItem(
                        sender="me",
                        text=body_val,
                        timestamp=f"{self.state.current_date} {self.state.current_time}",
                    )
                )
                self._replace("messages_thread", thread_id=target.id, draft="")

            add("Button", "Send", element_id="send-button", on_tap=_send_new_msg)

        # ==================== MAIL ====================
        elif screen == "mail_list":
            folder = params.get("folder", "Inbox")
            q = params.get("query", "")
            add("StaticText", f"Mail - {folder}", x=80, y=82, w=160, h=32)
            add(
                "Button",
                self._lbl("Compose", "New Email"),
                element_id="mail-compose",
                x=355,
                y=82,
                w=36,
                h=36,
                on_tap=lambda: self._push("mail_compose", to="", subject="", body=""),
            )
            for idx, f_name in enumerate(("Inbox", "Sent", "Trash")):
                add(
                    "Button",
                    f_name,
                    value="1" if folder == f_name else "0",
                    x=75 + idx * 110,
                    y=126,
                    w=100,
                    h=34,
                    on_tap=lambda fn=f_name: (params.__setitem__("folder", fn), setattr(self.current, "scroll", 0)),
                )
            add(
                "SearchField",
                "Search",
                value=q or "Search",
                y=170,
                on_type=field_writer(params, "query"),
            )
            filtered = [
                m
                for m in self.state.emails
                if m.folder == folder
                and (
                    not q
                    or q.lower() in m.sender.lower()
                    or q.lower() in m.recipient.lower()
                    or q.lower() in m.subject.lower()
                    or q.lower() in m.body.lower()
                )
            ]
            page, scroll_hint = self._paginate(filtered)
            for m in page:
                tag = "[Unread] " if m.unread else ""
                who = m.recipient if folder == "Sent" else m.sender
                lbl = f"{tag}{who} — {m.subject} ({m.timestamp})"

                def _open_mail(mid: str = m.id) -> None:
                    for em in self.state.emails:
                        if em.id == mid:
                            em.unread = False
                            break
                    self._push("mail_detail", mail_id=mid)

                add("Button", lbl, element_id=f"mail-{m.id}", on_tap=_open_mail)

        elif screen == "mail_detail":
            mail = next((m for m in self.state.emails if m.id == params["mail_id"]), None)
            add("Button", "Mail", element_id="BackButton", x=38, y=81, w=60, h=40, on_tap=self._pop)
            if mail is None:
                add("StaticText", "Email not found")
            else:
                add("StaticText", f"From: {mail.sender}")
                add("StaticText", f"To: {mail.recipient}")
                add("StaticText", f"Subject: {mail.subject}")
                add("StaticText", f"Date: {mail.timestamp}")
                add("StaticText", mail.body)
                add(
                    "Button",
                    "Reply",
                    element_id="mail-reply",
                    on_tap=lambda: self._push(
                        "mail_compose",
                        to=mail.sender,
                        subject=mail.subject if mail.subject.startswith("Re:") else f"Re: {mail.subject}",
                        body="",
                    ),
                )

                def _delete_mail() -> None:
                    mail.folder = "Trash"
                    self._pop()

                add("Button", "Delete", element_id="mail-delete", on_tap=_delete_mail)

        elif screen == "mail_compose":
            add("Button", "Cancel", element_id="cancel-button", x=38, y=81, w=60, h=36, on_tap=self._pop)
            add("StaticText", "New Message", x=196, y=82, w=120, h=24)
            add("TextField", "To", element_id="mail-to", value=params.get("to", ""), on_type=field_writer(params, "to"))
            add(
                "TextField",
                "Subject",
                element_id="mail-subject",
                value=params.get("subject", ""),
                on_type=field_writer(params, "subject"),
            )
            add(
                "TextView",
                "Body",
                element_id="mail-body",
                value=params.get("body", ""),
                on_type=field_writer(params, "body"),
            )

            def _send_email() -> None:
                to_val = str(params.get("to", "")).strip()
                subj = str(params.get("subject", "")).strip()
                body = str(params.get("body", "")).strip()
                if not to_val:
                    return
                self.state.emails.append(
                    EmailMessage(
                        id=self._next_id("mail"),
                        sender="alex@example.com",
                        recipient=to_val,
                        subject=subj,
                        body=body,
                        timestamp=f"{self.state.current_date} {self.state.current_time}",
                        folder="Sent",
                        unread=False,
                    )
                )
                self._pop()

            add("Button", "Send", element_id="mail-send", on_tap=_send_email)

        # ==================== CALENDAR ====================
        elif screen == "calendar_main":
            q = params.get("query", "")
            add("StaticText", "Calendar - December 2026", element_id="current-month-year", x=100, y=82, w=200, h=36)
            add(
                "Button",
                self._lbl("Add", "New Event"),
                element_id="add-plus-button",
                x=354,
                y=81,
                w=37,
                h=36,
                on_tap=lambda: self._push(
                    "calendar_new",
                    title="",
                    date=self.state.current_date,
                    start_time="09:00",
                    end_time="10:00",
                    all_day=False,
                    location="",
                ),
            )
            add("SearchField", "Search", value=q or "Search", y=130, on_type=field_writer(params, "query"))
            filtered = [
                e
                for e in self.state.calendar_events
                if not q or q.lower() in e.title.lower() or q.lower() in e.location.lower() or q in e.date
            ]
            page, scroll_hint = self._paginate(filtered)
            for ev in page:
                when = "All-day" if ev.all_day else f"{ev.start_time}-{ev.end_time}"
                loc = f" @ {ev.location}" if ev.location else ""
                add(
                    "Button",
                    f"{ev.date} {when}: {ev.title}{loc}",
                    element_id=f"event-{ev.id}",
                    on_tap=lambda eid=ev.id: self._push("calendar_detail", event_id=eid),
                )

        elif screen == "calendar_detail":
            ev = next((e for e in self.state.calendar_events if e.id == params["event_id"]), None)
            add("Button", "Calendar", element_id="BackButton", x=38, y=81, w=70, h=40, on_tap=self._pop)
            if ev is None:
                add("StaticText", "Event not found")
            else:
                add("StaticText", ev.title)
                add("StaticText", f"Date: {ev.date}")
                add("StaticText", "All-day" if ev.all_day else f"Time: {ev.start_time} - {ev.end_time}")
                if ev.location:
                    add("StaticText", f"Location: {ev.location}")

                def _del_event() -> None:
                    self.state.calendar_events = [e for e in self.state.calendar_events if e.id != ev.id]
                    self._pop()

                add("Button", "Delete Event", element_id="delete-event-button", on_tap=_del_event)

        elif screen == "calendar_new":
            add("Button", "Cancel", element_id="cancel-button", x=38, y=97, w=36, h=36, on_tap=self._pop)
            add("StaticText", "New Event", x=196, y=97, w=120, h=24)

            def _save_event() -> None:
                title = str(params.get("title", "")).strip()
                if not title:
                    return
                self.state.calendar_events.append(
                    CalendarEvent(
                        id=self._next_id("evt"),
                        title=title,
                        date=str(params.get("date", self.state.current_date)).strip(),
                        start_time=str(params.get("start_time", "09:00")).strip(),
                        end_time=str(params.get("end_time", "10:00")).strip(),
                        all_day=bool(params.get("all_day", False)),
                        location=str(params.get("location", "")).strip(),
                    )
                )
                self._pop()

            add("Button", self._lbl("Done", "Save"), element_id="add-button", x=355, y=97, w=36, h=36, on_tap=_save_event)
            add("TextView", "Title", element_id="title-field", value=params.get("title", ""), on_type=field_writer(params, "title"))
            add("TextField", "Date", element_id="date-field", value=params.get("date", ""), on_type=field_writer(params, "date"))
            add("TextField", "Starts", element_id="start-time-field", value=params.get("start_time", ""), on_type=field_writer(params, "start_time"))
            add("TextField", "Ends", element_id="end-time-field", value=params.get("end_time", ""), on_type=field_writer(params, "end_time"))
            add(
                "Switch",
                "All-day",
                element_id="all-day-switch-cell",
                value="1" if params.get("all_day") else "0",
                on_tap=lambda: params.__setitem__("all_day", not bool(params.get("all_day"))),
            )
            add(
                "TextField",
                "Location",
                element_id="location-field",
                value=params.get("location", ""),
                on_type=field_writer(params, "location"),
            )

        # ==================== CONTACTS ====================
        elif screen == "contacts_list":
            q = params.get("query", "")
            add("StaticText", "Contacts", x=80, y=82, w=120, h=32)
            add(
                "Button",
                self._lbl("Add", "New Contact"),
                element_id="add-contact",
                x=355,
                y=82,
                w=36,
                h=36,
                on_tap=lambda: self._push(
                    "contacts_form",
                    contact_id=None,
                    first_name="",
                    last_name="",
                    phone="",
                    email="",
                    company="",
                ),
            )
            add("SearchField", "Search", value=q or "Search", y=130, on_type=field_writer(params, "query"))
            filtered = [
                c
                for c in self.state.contacts
                if not q
                or q.lower() in c.full_name.lower()
                or q.lower() in c.phone.lower()
                or q.lower() in c.email.lower()
            ]
            page, scroll_hint = self._paginate(filtered)
            for c in page:
                add(
                    "Button",
                    c.full_name,
                    element_id=f"contact-{c.id}",
                    on_tap=lambda cid=c.id: self._push("contacts_detail", contact_id=cid),
                )

        elif screen == "contacts_detail":
            c = next((x for x in self.state.contacts if x.id == params["contact_id"]), None)
            add("Button", "Contacts", element_id="BackButton", x=38, y=81, w=70, h=40, on_tap=self._pop)
            if c is None:
                add("StaticText", "Contact not found")
            else:
                add(
                    "Button",
                    "Edit",
                    x=345,
                    y=81,
                    w=44,
                    h=36,
                    on_tap=lambda: self._push(
                        "contacts_form",
                        contact_id=c.id,
                        first_name=c.first_name,
                        last_name=c.last_name,
                        phone=c.phone,
                        email=c.email,
                        company=c.company,
                    ),
                )
                add("StaticText", c.full_name)
                if c.phone:
                    add("StaticText", f"Phone: {c.phone}")
                if c.email:
                    add("StaticText", f"Email: {c.email}")
                if c.company:
                    add("StaticText", f"Company: {c.company}")

                def _del_contact() -> None:
                    self.state.contacts = [x for x in self.state.contacts if x.id != c.id]
                    self._pop()

                add("Button", "Delete Contact", element_id="delete-contact", on_tap=_del_contact)

        elif screen == "contacts_form":
            is_edit = params.get("contact_id") is not None
            add("Button", "Cancel", element_id="cancel-button", x=38, y=97, w=36, h=36, on_tap=self._pop)
            add("StaticText", "Edit Contact" if is_edit else "New Contact", x=196, y=98, w=120, h=21)

            def _save_contact() -> None:
                first = str(params.get("first_name", "")).strip()
                last = str(params.get("last_name", "")).strip()
                if not first and not last:
                    return
                if is_edit:
                    for c in self.state.contacts:
                        if c.id == params["contact_id"]:
                            c.first_name = first
                            c.last_name = last
                            c.phone = str(params.get("phone", "")).strip()
                            c.email = str(params.get("email", "")).strip()
                            c.company = str(params.get("company", "")).strip()
                            break
                else:
                    self.state.contacts.append(
                        Contact(
                            id=self._next_id("ct"),
                            first_name=first,
                            last_name=last,
                            phone=str(params.get("phone", "")).strip(),
                            email=str(params.get("email", "")).strip(),
                            company=str(params.get("company", "")).strip(),
                        )
                    )
                self._pop()

            add("Button", self._lbl("Done", "Save"), x=355, y=97, w=36, h=36, on_tap=_save_contact)
            add("TextField", "First name", value=params.get("first_name", ""), on_type=field_writer(params, "first_name"))
            add("TextField", "Last name", value=params.get("last_name", ""), on_type=field_writer(params, "last_name"))
            add("TextField", "Phone", value=params.get("phone", ""), on_type=field_writer(params, "phone"))
            add("TextField", "Email", value=params.get("email", ""), on_type=field_writer(params, "email"))
            add("TextField", "Company", value=params.get("company", ""), on_type=field_writer(params, "company"))

        # ==================== NOTES ====================
        elif screen == "notes_list":
            q = params.get("query", "")
            add("StaticText", "Notes", x=80, y=82, w=120, h=32)
            add(
                "Button",
                self._lbl("New Note", "Compose Note"),
                element_id="new-note",
                x=340,
                y=82,
                w=60,
                h=36,
                on_tap=lambda: self._push("notes_editor", note_id=None, title="", body=""),
            )
            add("SearchField", "Search", value=q or "Search", y=130, on_type=field_writer(params, "query"))
            filtered = [
                n for n in self.state.notes if not q or q.lower() in n.title.lower() or q.lower() in n.body.lower()
            ]
            page, scroll_hint = self._paginate(filtered)
            for n in page:
                add(
                    "Button",
                    f"{n.title} — {n.body[:60]}",
                    element_id=f"note-{n.id}",
                    on_tap=lambda nt=n: self._push("notes_editor", note_id=nt.id, title=nt.title, body=nt.body),
                )

        elif screen == "notes_editor":
            note_id = params.get("note_id")
            add("Button", "Notes", element_id="BackButton", x=38, y=81, w=60, h=40, on_tap=self._pop)

            def _save_note() -> None:
                title = str(params.get("title", "")).strip()
                body = str(params.get("body", "")).strip()
                if not title and not body:
                    return
                if note_id is None:
                    self.state.notes.append(
                        Note(
                            id=self._next_id("note"),
                            title=title or "Untitled",
                            body=body,
                            updated_at=self.state.current_date,
                        )
                    )
                else:
                    for n in self.state.notes:
                        if n.id == note_id:
                            n.title = title or n.title
                            n.body = body
                            n.updated_at = self.state.current_date
                            break
                self._pop()

            add("Button", self._lbl("Done", "Save"), x=355, y=81, w=40, h=36, on_tap=_save_note)
            add("TextField", "Title", value=params.get("title", ""), on_type=field_writer(params, "title"))
            add("TextView", "Body", value=params.get("body", ""), on_type=field_writer(params, "body"))
            if note_id is not None:
                def _del_note() -> None:
                    self.state.notes = [n for n in self.state.notes if n.id != note_id]
                    self._pop()

                add("Button", "Delete Note", element_id="delete-note", on_tap=_del_note)

        # ==================== REMINDERS ====================
        elif screen == "reminders_main":
            mode = params.get("filter_mode", "All")
            add("StaticText", f"Reminders ({mode})", x=80, y=82, w=180, h=32)
            add(
                "Button",
                self._lbl("New Reminder", "Add Reminder"),
                element_id="new-reminder",
                x=320,
                y=82,
                w=90,
                h=36,
                on_tap=lambda: self._push(
                    "reminders_new",
                    title="",
                    notes="",
                    due_date="",
                    due_time="",
                    urgent=False,
                    flagged=False,
                ),
            )
            for idx, m_name in enumerate(("All", "Today", "Flagged")):
                add(
                    "Button",
                    m_name,
                    value="1" if mode == m_name else "0",
                    x=75 + idx * 110,
                    y=126,
                    w=100,
                    h=34,
                    on_tap=lambda mn=m_name: params.__setitem__("filter_mode", mn),
                )
            items = []
            for r in self.state.reminders:
                if mode == "Today" and r.due_date != self.state.current_date:
                    continue
                if mode == "Flagged" and not r.flagged:
                    continue
                items.append(r)
            page, scroll_hint = self._paginate(items)
            for r in page:
                due_s = f" ({r.due_date} {r.due_time})".strip() if (r.due_date or r.due_time) else ""
                urg_s = " [Urgent]" if r.urgent else ""
                lbl = f"{r.title}{(' ' + due_s) if due_s else ''}{urg_s}"

                def _toggle_rem(rid: str = r.id) -> None:
                    for rem in self.state.reminders:
                        if rem.id == rid:
                            rem.completed = not rem.completed
                            break

                add(
                    "Switch",
                    lbl,
                    element_id=f"reminder-{r.id}",
                    value="1" if r.completed else "0",
                    on_tap=_toggle_rem,
                )

        elif screen == "reminders_new":
            add("Button", "Cancel", x=38, y=97, w=36, h=36, on_tap=self._pop)
            add("StaticText", "New Reminder", x=196, y=98, w=116, h=21)

            def _save_rem() -> None:
                title = str(params.get("title", "")).strip()
                if not title:
                    return
                self.state.reminders.append(
                    Reminder(
                        id=self._next_id("rem"),
                        title=title,
                        notes=str(params.get("notes", "")).strip(),
                        due_date=str(params.get("due_date", "")).strip(),
                        due_time=str(params.get("due_time", "")).strip(),
                        urgent=bool(params.get("urgent", False)),
                        flagged=bool(params.get("flagged", False)),
                    )
                )
                self._pop()

            add("Button", self._lbl("Done", "Save"), x=355, y=97, w=36, h=36, on_tap=_save_rem)
            add(
                "TextView",
                "Title",
                element_id="Quick Entry Title Field",
                value=params.get("title", ""),
                on_type=field_writer(params, "title"),
            )
            add("TextField", "Notes", value=params.get("notes", ""), on_type=field_writer(params, "notes"))
            add("TextField", "Date", value=params.get("due_date", ""), on_type=field_writer(params, "due_date"))
            add("TextField", "Time", value=params.get("due_time", ""), on_type=field_writer(params, "due_time"))
            add(
                "Switch",
                "Urgent",
                value="1" if params.get("urgent") else "0",
                on_tap=lambda: params.__setitem__("urgent", not bool(params.get("urgent"))),
            )
            add(
                "Switch",
                "Flagged",
                value="1" if params.get("flagged") else "0",
                on_tap=lambda: params.__setitem__("flagged", not bool(params.get("flagged"))),
            )

        # ==================== SETTINGS ====================
        elif screen == "settings_main":
            s = self.state.settings
            add("StaticText", "Settings", x=80, y=138, w=129, h=40)
            add(
                "Switch",
                "Airplane Mode",
                element_id="com.apple.settings.airplaneMode",
                value="1" if s.airplane_mode else "0",
                on_tap=lambda: setattr(s, "airplane_mode", not s.airplane_mode),
            )
            wifi_lbl = f"Wi-Fi, {s.wifi_network if s.wifi_enabled else 'Off'}"
            add("Button", wifi_lbl, element_id="com.apple.settings.wifi", on_tap=lambda: self._push("settings_wifi"))
            bt_lbl = f"Bluetooth, {'On' if s.bluetooth_enabled else 'Off'}"
            add("Button", bt_lbl, element_id="com.apple.settings.bluetooth", on_tap=lambda: self._push("settings_bluetooth"))
            add("Button", "Notifications", element_id="com.apple.settings.notifications", on_tap=lambda: self._push("settings_notifications"))
            add("Button", f"Focus, {s.focus_mode}", element_id="com.apple.settings.focus", on_tap=lambda: self._push("settings_focus"))
            add("Button", "General", element_id="com.apple.settings.general", on_tap=lambda: self._push("settings_general"))
            add(
                "Button",
                "Display & Brightness",
                element_id="com.apple.settings.display",
                on_tap=lambda: self._push("settings_display"),
            )
            add(
                "Button",
                f"Battery, {s.battery_percent}%",
                element_id="com.apple.settings.battery",
                on_tap=lambda: self._push("settings_battery"),
            )

        elif screen == "settings_wifi":
            s = self.state.settings
            add("Button", "Settings", element_id="BackButton", x=38, y=81, w=44, h=44, on_tap=self._pop)
            add("StaticText", "Wi-Fi", x=62, y=130, w=53, h=25)
            add(
                "Switch",
                "Wi-Fi",
                element_id="wifiSettings.powerToggle",
                value="1" if s.wifi_enabled else "0",
                on_tap=lambda: setattr(s, "wifi_enabled", not s.wifi_enabled),
            )
            if s.wifi_enabled:
                add(
                    "Button",
                    f"{s.wifi_network}, Connected",
                    element_id="wifiSettings.currentNetworkConnected",
                    value="1",
                )
                add("StaticText", "Other Networks", element_id="wifiSettings.otherNetworksHeader")
                others = [n for n in s.available_wifi_networks if n != s.wifi_network]
                page, scroll_hint = self._paginate(others)
                for net in page:
                    add(
                        "Button",
                        f"{net}, Secure Network",
                        element_id="wifiSettings.otherNetworkCell",
                        on_tap=lambda nn=net: setattr(s, "wifi_network", nn),
                    )

        elif screen == "settings_bluetooth":
            s = self.state.settings
            add("Button", "Settings", element_id="BackButton", x=38, y=81, w=44, h=44, on_tap=self._pop)
            add("StaticText", "Bluetooth")
            add(
                "Switch",
                "Bluetooth",
                element_id="bluetooth.powerToggle",
                value="1" if s.bluetooth_enabled else "0",
                on_tap=lambda: setattr(s, "bluetooth_enabled", not s.bluetooth_enabled),
            )
            if s.bluetooth_enabled:
                for dev in s.bluetooth_devices:
                    add("Button", dev, element_id=f"bt-{dev}")

        elif screen == "settings_notifications":
            s = self.state.settings
            add("Button", "Settings", element_id="BackButton", x=38, y=81, w=44, h=44, on_tap=self._pop)
            add("StaticText", "Notifications")
            add(
                "Switch",
                "Scheduled Summary",
                element_id="SCHEDULED_DELIVERY_ID",
                value="1" if s.scheduled_summary else "0",
                on_tap=lambda: setattr(s, "scheduled_summary", not s.scheduled_summary),
            )
            add(
                "Switch",
                "Announce Notifications",
                element_id="SPOKEN_NOTIFICATIONS_ID",
                value="1" if s.announce_notifications else "0",
                on_tap=lambda: setattr(s, "announce_notifications", not s.announce_notifications),
            )

        elif screen == "settings_focus":
            s = self.state.settings
            add("Button", "Settings", element_id="BackButton", x=38, y=81, w=44, h=44, on_tap=self._pop)
            add("StaticText", "Focus")
            for mode in ("Do Not Disturb", "Personal", "Sleep", "Work", "Off"):
                add(
                    "Button",
                    mode,
                    value="1" if s.focus_mode == mode else "0",
                    on_tap=lambda fm=mode: setattr(s, "focus_mode", fm),
                )
            add(
                "Switch",
                "Share Across Devices",
                value="1" if s.share_focus_across_devices else "0",
                on_tap=lambda: setattr(s, "share_focus_across_devices", not s.share_focus_across_devices),
            )

        elif screen == "settings_display":
            s = self.state.settings
            add("Button", "Settings", element_id="BackButton", x=38, y=81, w=44, h=44, on_tap=self._pop)
            add("StaticText", "Display & Brightness")
            add("Button", "Light", value="1" if s.appearance == "light" else "0", on_tap=lambda: setattr(s, "appearance", "light"))
            add("Button", "Dark", value="1" if s.appearance == "dark" else "0", on_tap=lambda: setattr(s, "appearance", "dark"))
            add(
                "Switch",
                "True Tone",
                value="1" if s.true_tone else "0",
                on_tap=lambda: setattr(s, "true_tone", not s.true_tone),
            )
            add(
                "Switch",
                "Night Shift",
                value="1" if s.night_shift else "0",
                on_tap=lambda: setattr(s, "night_shift", not s.night_shift),
            )

        elif screen == "settings_battery":
            s = self.state.settings
            add("Button", "Settings", element_id="BackButton", x=38, y=81, w=44, h=44, on_tap=self._pop)
            add("StaticText", f"Battery ({s.battery_percent}%)")
            add(
                "Switch",
                "Low Power Mode",
                element_id="com.apple.settings.battery.lowPowerMode",
                value="1" if s.low_power_mode else "0",
                on_tap=lambda: setattr(s, "low_power_mode", not s.low_power_mode),
            )

        elif screen == "settings_general":
            s = self.state.settings
            add("Button", "Settings", element_id="BackButton", x=38, y=81, w=44, h=44, on_tap=self._pop)
            add("StaticText", "General")
            add("StaticText", "iOS 27.2.1 — iPhone 14 Pro")
            for mode in ("Receiving Off", "Contacts Only", "Everyone for 10 Minutes"):
                add(
                    "Button",
                    f"AirDrop: {mode}",
                    value="1" if s.airdrop == mode else "0",
                    on_tap=lambda ad=mode: setattr(s, "airdrop", ad),
                )

        # ==================== HELD-OUT APP: CLOCK ====================
        elif screen in ("clock_alarms", "clock_world", "clock_stopwatch", "clock_timer"):
            if screen == "clock_alarms":
                editing = bool(params.get("editing", False))
                add("StaticText", "Alarms", x=196, y=82, w=56, h=21)
                add(
                    "Button",
                    "Done" if editing else "Edit",
                    x=290,
                    y=81,
                    w=54,
                    h=36,
                    on_tap=lambda: params.__setitem__("editing", not editing),
                )
                add(
                    "Button",
                    self._lbl("Add", "New Alarm"),
                    x=355,
                    y=81,
                    w=36,
                    h=36,
                    on_tap=lambda: self._push("clock_alarm_new", time="07:00", label="Alarm"),
                )
                for alm in self.state.alarms:
                    def _toggle_alm(aid: str = alm.id) -> None:
                        for a in self.state.alarms:
                            if a.id == aid:
                                a.enabled = not a.enabled
                                break

                    add(
                        "Switch",
                        f"{alm.time}, {alm.label}",
                        element_id=f"alarm-{alm.id}",
                        value="1" if alm.enabled else "0",
                        on_tap=_toggle_alm,
                    )
                    if editing:
                        def _del_alm(aid: str = alm.id) -> None:
                            self.state.alarms = [a for a in self.state.alarms if a.id != aid]

                        add("Button", f"Delete {alm.time}", on_tap=_del_alm)

            elif screen == "clock_world":
                add("StaticText", "World Clock", x=109, y=82, w=186, h=40)
                for city in self.state.world_clocks:
                    add("StaticText", city)

            elif screen == "clock_stopwatch":
                add("StaticText", "Stopwatch")
                add("StaticText", "Running" if self.state.stopwatch_running else "0 seconds", element_id="stopwatch-time")
                add(
                    "Button",
                    "Stop" if self.state.stopwatch_running else "Start",
                    on_tap=lambda: setattr(self.state, "stopwatch_running", not self.state.stopwatch_running),
                )
                add(
                    "Button",
                    "Lap" if self.state.stopwatch_running else "Reset",
                    on_tap=lambda: (
                        self.state.stopwatch_laps.append(f"Lap {len(self.state.stopwatch_laps) + 1}")
                        if self.state.stopwatch_running
                        else self.state.stopwatch_laps.clear()
                    ),
                )

            elif screen == "clock_timer":
                t = self.state.timer
                add("StaticText", "Timers")
                add("StaticText", f"Status: {'Running' if t.running else 'Stopped'} ({t.hours}h {t.minutes}m {t.seconds}s)")

                def _set_int(attr: str) -> Callable[[str, bool, bool], None]:
                    def _w(text: str, _clear: bool, _submit: bool) -> None:
                        digits = "".join(ch for ch in text if ch.isdigit())
                        if digits:
                            setattr(t, attr, int(digits))
                    return _w

                add("TextField", "Hours", value=str(t.hours), on_type=_set_int("hours"))
                add("TextField", "Minutes", value=str(t.minutes), on_type=_set_int("minutes"))
                add("TextField", "Seconds", value=str(t.seconds), on_type=_set_int("seconds"))
                add(
                    "TextField",
                    "Label",
                    value=t.label,
                    on_type=lambda txt, clr, _s: setattr(t, "label", txt if clr or not t.label else t.label + txt),
                )
                add(
                    "Button",
                    "Pause" if t.running else "Start",
                    on_tap=lambda: setattr(t, "running", not t.running),
                )
                add("Button", "Cancel", on_tap=lambda: setattr(t, "running", False))

            # Clock bottom tab bar (matches real iOS clock_*.txt)
            tabs = [
                ("World Clock", "clock_world", 75),
                ("Alarms", "clock_alarms", 156),
                ("Stopwatch", "clock_stopwatch", 237),
                ("Timers", "clock_timer", 318),
            ]
            for lbl, target_scr, tx in tabs:
                add(
                    "Button",
                    lbl,
                    value="1" if screen == target_scr else "0",
                    x=tx,
                    y=800,
                    w=100,
                    h=54,
                    on_tap=lambda ts=target_scr: self._replace(ts),
                )

        elif screen == "clock_alarm_new":
            add("Button", "Cancel", x=38, y=81, w=60, h=36, on_tap=self._pop)
            add("StaticText", "Add Alarm", x=196, y=82, w=120, h=24)

            def _save_alarm() -> None:
                tm = str(params.get("time", "")).strip()
                if not tm:
                    return
                self.state.alarms.append(
                    Alarm(
                        id=self._next_id("alm"),
                        time=tm,
                        label=str(params.get("label", "Alarm")).strip() or "Alarm",
                        enabled=True,
                    )
                )
                self._pop()

            add("Button", self._lbl("Save", "Done"), x=355, y=81, w=50, h=36, on_tap=_save_alarm)
            add("TextField", "Time", value=params.get("time", ""), on_type=field_writer(params, "time"))
            add("TextField", "Label", value=params.get("label", ""), on_type=field_writer(params, "label"))

        return elements, taps, types, scroll_hint
