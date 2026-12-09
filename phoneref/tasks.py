"""Serializable task specs, PhoneState round-trip codec, and SFT JSONL helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from phoneref import graders
from phoneref.schema import TOOL_SCHEMAS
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
    SettingsState,
    TimerState,
    WeatherCity,
)

CheckerFn = Callable[[PhoneState, PhoneState, Sequence[graders.TraceEvent]], graders.CheckResult]


def phone_state_from_dict(data: dict[str, Any]) -> PhoneState:
    """Reconstruct a PhoneState from `PhoneState.to_dict()` output."""
    messages = [
        MessageThread(
            id=t["id"],
            contact_name=t["contact_name"],
            handle=t["handle"],
            unread=int(t.get("unread", 0)),
            messages=[MessageItem(**m) for m in t.get("messages", [])],
        )
        for t in data.get("messages", [])
    ]
    emails = [EmailMessage(**e) for e in data.get("emails", [])]
    calendar_events = [CalendarEvent(**ev) for ev in data.get("calendar_events", [])]
    contacts = [Contact(**c) for c in data.get("contacts", [])]
    notes = [Note(**n) for n in data.get("notes", [])]
    reminders = [Reminder(**r) for r in data.get("reminders", [])]
    settings = SettingsState(**data.get("settings", {}))
    alarms = [Alarm(**a) for a in data.get("alarms", [])]
    timer = TimerState(**data.get("timer", {}))
    return PhoneState(
        current_date=data.get("current_date", "2026-12-01"),
        current_time=data.get("current_time", "20:37"),
        messages=messages,
        emails=emails,
        calendar_events=calendar_events,
        contacts=contacts,
        notes=notes,
        reminders=reminders,
        settings=settings,
        alarms=alarms,
        timer=timer,
        world_clocks=list(data.get("world_clocks", [])),
        stopwatch_running=bool(data.get("stopwatch_running", False)),
        stopwatch_laps=list(data.get("stopwatch_laps", [])),
        note_folders=list(data.get("note_folders", ["Notes"])),
        weather=[WeatherCity(**w) for w in data.get("weather", [])],
        maps_recents=list(data.get("maps_recents", [])),
        home_page2_apps=list(data.get("home_page2_apps", [])),
        ui_start=dict(data.get("ui_start", {})),
    )


def build_check(spec: dict[str, Any]) -> CheckerFn:
    """Instantiate a `phoneref.graders` checker from a serializable spec dict."""
    kind = spec["type"]
    params = {k: v for k, v in spec.items() if k != "type"}
    if kind == "message_sent":
        return graders.check_message_sent(**params)
    if kind == "email_sent":
        return graders.check_email_sent(**params)
    if kind == "calendar_event":
        return graders.check_calendar_event(**params)
    if kind == "reminder":
        return graders.check_reminder(**params)
    if kind == "note":
        return graders.check_note(**params)
    if kind == "contact":
        return graders.check_contact(**params)
    if kind == "setting":
        return graders.check_setting(**params)
    if kind == "alarm":
        return graders.check_alarm(**params)
    if kind == "timer":
        return graders.check_timer(**params)
    if kind == "ask_user_policy":
        return graders.check_ask_user_policy(**params)
    if kind == "ask_before_mutation":
        return graders.check_ask_before_mutation(**params)
    if kind == "no_unexpected_mutations":
        return graders.check_no_unexpected_mutations(**params)
    if kind == "no_tool_loops":
        return graders.check_no_tool_loops(**params)
    if kind == "done_called":
        return graders.check_done_called(**params)
    if kind == "note_folder":
        return graders.check_note_folder(**params)
    if kind == "maps_place":
        return graders.check_maps_place(**params)
    if kind == "app_absence_verified":
        return graders.check_app_absence_verified(**params)
    if kind == "contact_updated":
        return graders.check_contact_updated(**params)
    if kind == "reminder_renamed":
        return graders.check_reminder_renamed(**params)
    raise ValueError(f"Unknown check type: {kind!r}")


def build_checks(specs: Sequence[dict[str, Any]]) -> list[CheckerFn]:
    return [build_check(s) for s in specs]


@dataclass
class TaskSpec:
    """Self-contained, serializable phone-use task specification."""

    task_id: str
    split: str  # "train", "eval", "held_out_clock", "held_out_layout", "fresh"
    category: str
    instruction: str
    initial_state: PhoneState
    layout: str = "default"
    ask_policy: str = "forbidden"  # "required" | "forbidden" | "optional"
    user_reply: str = ""
    allowed_domains: list[str] = field(default_factory=list)
    checks_spec: list[dict[str, Any]] = field(default_factory=list)
    oracle_actions: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "split": self.split,
            "category": self.category,
            "instruction": self.instruction,
            "initial_state": self.initial_state.to_dict(),
            "layout": self.layout,
            "ask_policy": self.ask_policy,
            "user_reply": self.user_reply,
            "allowed_domains": list(self.allowed_domains),
            "checks_spec": list(self.checks_spec),
            "oracle_actions": list(self.oracle_actions),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskSpec":
        return cls(
            task_id=data["task_id"],
            split=data["split"],
            category=data["category"],
            instruction=data["instruction"],
            initial_state=phone_state_from_dict(data["initial_state"]),
            layout=data.get("layout", "default"),
            ask_policy=data.get("ask_policy", "forbidden"),
            user_reply=data.get("user_reply", ""),
            allowed_domains=list(data.get("allowed_domains", [])),
            checks_spec=list(data.get("checks_spec", [])),
            oracle_actions=list(data.get("oracle_actions", [])),
            metadata=dict(data.get("metadata", {})),
        )

    def grade(
        self,
        after_state: PhoneState,
        trace: Sequence[graders.TraceEvent],
    ) -> graders.GradeResult:
        checks = build_checks(self.checks_spec)
        return graders.grade_episode(
            self.initial_state,
            after_state,
            trace,
            checks,
            allowed_domains=self.allowed_domains if self.allowed_domains is not None else None,
        )


def write_tasks_jsonl(tasks: Iterable[TaskSpec], path: str | Path) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with p.open("w", encoding="utf-8") as fh:
        for task in tasks:
            fh.write(json.dumps(task.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def load_tasks_jsonl(path: str | Path) -> list[TaskSpec]:
    p = Path(path)
    out: list[TaskSpec] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            out.append(TaskSpec.from_dict(json.loads(s)))
    return out


@dataclass
class TrajectorySample:
    """Verified SFT trajectory record formatted for Halo / Inkling-2-Mini post-training."""

    task_id: str
    split: str
    category: str
    instruction: str
    messages: list[dict[str, Any]]
    num_steps: int
    ask_policy: str
    grade_passed: bool
    tools: list[dict[str, Any]] = field(default_factory=lambda: list(TOOL_SCHEMAS))
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def write_trajectories_jsonl(samples: Iterable[TrajectorySample], path: str | Path) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with p.open("w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count
