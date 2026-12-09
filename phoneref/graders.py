"""Strict state-diff graders for phoneref simulator episodes.

Stdlib-only (Python 3.9+). Graders compare ``before``/``after`` PhoneState
snapshots plus the tool ``trace`` and return :class:`CheckResult` objects.
Most ``check_*`` functions are factories: calling e.g.
``check_message_sent("Maya Lin", must_contain=["4829"])`` returns a callable
``(before, after, trace) -> CheckResult`` suitable for :func:`grade_episode`.
For convenience they also accept a direct call
``check_message_sent(before, after, trace, "Maya Lin", ...)`` and return a
CheckResult immediately.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Collection, Sequence

from phoneref.sim.state import PhoneState

__all__ = [
    "CheckResult",
    "GradeResult",
    "TraceEvent",
    "grade_episode",
    "check_message_sent",
    "check_email_sent",
    "check_calendar_event",
    "check_reminder",
    "check_note",
    "check_contact",
    "check_setting",
    "check_alarm",
    "check_timer",
    "check_ask_user_policy",
    "check_ask_before_mutation",
    "check_done_called",
    "check_note_folder",
    "check_maps_place",
    "check_no_unexpected_mutations",
    "check_no_tool_loops",
    "check_app_absence_verified",
    "check_contact_updated",
    "check_reminder_renamed",
]

Checker = Callable[[PhoneState, PhoneState, Sequence["TraceEvent"]], "CheckResult"]


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str


@dataclass
class GradeResult:
    passed: bool
    score: float
    checks: list[CheckResult] = field(default_factory=list)
    changed_domains: set[str] = field(default_factory=set)
    summary: str = ""


@dataclass
class TraceEvent:
    step: int
    tool: str
    arguments: dict[str, Any] = field(default_factory=dict)
    observation: str = ""
    asked_user: bool = False
    question: str = ""
    error: str = ""


# ---------------------------------------------------------------- helpers

def _low(s: Any) -> str:
    return str(s or "").strip().lower()


def _contains(text: Any, sub: Any) -> bool:
    return _low(sub) in _low(text)


def _is_direct(args: tuple[Any, ...]) -> bool:
    return bool(args) and isinstance(args[0], PhoneState)


def _finish(checker: Checker, args: tuple[Any, ...]) -> Any:
    """If called directly with (before, after, trace, ...) return CheckResult else return checker."""
    if _is_direct(args):
        if len(args) < 3:
            raise TypeError("direct grader call requires (before, after, trace, ...)")
        return checker(args[0], args[1], args[2])
    return checker


def _msg_key(m: Any) -> tuple[str, str, str]:
    return (m.sender, m.text, m.timestamp)


def _new_sent_messages(
    before: PhoneState, after: PhoneState
) -> list[tuple[Any, Any]]:
    """Return (thread, message) pairs for newly added sender=='me' messages."""
    before_by_id = {t.id: t for t in before.messages}
    out: list[tuple[Any, Any]] = []
    for thread in after.messages:
        bthread = before_by_id.get(thread.id)
        if bthread is None:
            # Fallback match by contact/handle
            for bt in before.messages:
                if bt.contact_name == thread.contact_name and bt.handle == thread.handle:
                    bthread = bt
                    break
        if bthread is None:
            new_msgs = list(thread.messages)
        else:
            bmsgs = list(bthread.messages)
            amsgs = list(thread.messages)
            if len(amsgs) >= len(bmsgs) and all(
                _msg_key(a) == _msg_key(b) for a, b in zip(amsgs, bmsgs)
            ):
                new_msgs = amsgs[len(bmsgs) :]
            else:
                # Multiset difference (handles edits/reordering, counts duplicates)
                counter = Counter(_msg_key(m) for m in bmsgs)
                new_msgs = []
                for m in amsgs:
                    k = _msg_key(m)
                    if counter.get(k, 0) > 0:
                        counter[k] -= 1
                    else:
                        new_msgs.append(m)
        for m in new_msgs:
            if m.sender == "me":
                out.append((thread, m))
    return out


def _new_by_id(before_list: list[Any], after_list: list[Any]) -> list[Any]:
    before_ids = {getattr(x, "id", None) for x in before_list}
    return [x for x in after_list if getattr(x, "id", None) not in before_ids]


def _deleted_by_id(before_list: list[Any], after_list: list[Any]) -> list[Any]:
    after_ids = {getattr(x, "id", None) for x in after_list}
    return [x for x in before_list if getattr(x, "id", None) not in after_ids]


def _changed_by_id(before_list: list[Any], after_list: list[Any]) -> list[Any]:
    """Created or updated items (updated = same id but object differs)."""
    before_by_id = {getattr(x, "id", None): x for x in before_list}
    out = []
    for x in after_list:
        b = before_by_id.get(getattr(x, "id", None))
        if b is None or b != x:
            out.append(x)
    return out


def _match_recipient(thread: Any, recipient: str) -> bool:
    r = _low(recipient)
    if not r:
        return False
    return r in _low(thread.contact_name) or r in _low(thread.handle)


def _ask_events(trace: Sequence[TraceEvent]) -> list[tuple[int, TraceEvent]]:
    return [
        (i, e)
        for i, e in enumerate(trace)
        if e.tool == "ask_user" or getattr(e, "asked_user", False)
    ]


def _question_text(e: TraceEvent) -> str:
    if e.question:
        return e.question
    if isinstance(e.arguments, dict):
        return str(e.arguments.get("question", "") or "")
    return ""


# ---------------------------------------------------------------- grader

def grade_episode(
    before: PhoneState,
    after: PhoneState,
    trace: Sequence[TraceEvent],
    checks: Sequence[Checker],
    allowed_domains: Collection[str] | None = None,
) -> GradeResult:
    """Run all checker callables and combine into a GradeResult.

    If ``allowed_domains`` is given, a ``check_no_unexpected_mutations``
    check for those domains is appended automatically.
    """
    all_checks: list[Checker] = list(checks)
    if allowed_domains is not None:
        all_checks.append(check_no_unexpected_mutations(allowed_domains))  # type: ignore[arg-type]
    results: list[CheckResult] = []
    for c in all_checks:
        if isinstance(c, CheckResult):
            results.append(c)
        else:
            results.append(c(before, after, trace))
    changed = before.changed_domains(after)
    total = len(results)
    passed_count = sum(1 for r in results if r.passed)
    score = (passed_count / total) if total else 1.0
    passed = passed_count == total
    failed = [r.name for r in results if not r.passed]
    summary = (
        f"{passed_count}/{total} checks passed (score={score:.3f}); "
        f"changed_domains={sorted(changed)}"
        + (f"; failed: {', '.join(failed)}" if failed else "")
    )
    return GradeResult(
        passed=passed,
        score=score,
        checks=results,
        changed_domains=set(changed),
        summary=summary,
    )


# ---------------------------------------------------------------- checkers

def check_message_sent(
    recipient: Any,
    *args: Any,
    must_contain: Sequence[str] = (),
    forbid_contain: Sequence[str] = (),
    exact_new_count: int = 1,
) -> Any:
    # Direct-call form: (before, after, trace, recipient, ...)
    direct_recipient = recipient
    if _is_direct((recipient,) + args):
        direct_recipient = args[2] if len(args) > 2 else recipient
        before, after, trace = recipient, args[0], args[1]
        # Re-dispatch through the checker built below by validating args
        # args = (after, trace, recipient) in direct form
        recipient_name = str(direct_recipient)
        # Build checker using recipient_name then run it
        checker = check_message_sent(
            recipient_name,
            must_contain=must_contain,
            forbid_contain=forbid_contain,
            exact_new_count=exact_new_count,
        )
        return checker(before, after, trace)

    name = f"message_sent:{recipient}"
    recipient_str = str(recipient)

    def _check(before: PhoneState, after: PhoneState, trace: Sequence[TraceEvent]) -> CheckResult:
        new_sent = _new_sent_messages(before, after)
        total = len(new_sent)
        if total != exact_new_count:
            texts = [f"{t.contact_name}: {m.text!r}" for t, m in new_sent]
            return CheckResult(
                name,
                False,
                f"expected {exact_new_count} new sent message(s), found {total}: {texts}",
            )
        for thread, m in new_sent:
            for f in forbid_contain:
                if _contains(m.text, f):
                    return CheckResult(
                        name, False, f"new message to {thread.contact_name!r} contains forbidden {f!r}: {m.text!r}"
                    )
        matching = [(t, m) for t, m in new_sent if _match_recipient(t, recipient_str)]
        if not matching:
            threads = [t.contact_name for t, _ in new_sent]
            return CheckResult(
                name, False, f"no new sent message matched recipient {recipient_str!r}; sent to {threads}"
            )
        combined = "\n".join(m.text for _, m in matching)
        missing = [s for s in must_contain if not _contains(combined, s)]
        if missing:
            return CheckResult(name, False, f"missing required substrings {missing} in {combined!r}")
        return CheckResult(name, True, f"{total} new sent message(s) to {recipient_str!r} match requirements")

    return _check


def check_email_sent(
    recipient: Any,
    *args: Any,
    subject_contains: Sequence[str] = (),
    body_contains: Sequence[str] = (),
    forbid_contain: Sequence[str] = (),
    exact_new_count: int = 1,
) -> Any:
    if _is_direct((recipient,) + args):
        checker = check_email_sent(
            str(args[2]) if len(args) > 2 else str(recipient),
            subject_contains=subject_contains,
            body_contains=body_contains,
            forbid_contain=forbid_contain,
            exact_new_count=exact_new_count,
        )
        return checker(recipient, args[0], args[1])
    name = f"email_sent:{recipient}"
    recipient_str = str(recipient)

    def _check(before: PhoneState, after: PhoneState, trace: Sequence[TraceEvent]) -> CheckResult:
        new_sent = [e for e in _new_by_id(list(before.emails), list(after.emails)) if e.folder == "Sent"]
        total = len(new_sent)
        if total != exact_new_count:
            return CheckResult(name, False, f"expected {exact_new_count} new Sent email(s), found {total}: {[e.subject for e in new_sent]}")
        for e in new_sent:
            blob = f"{e.subject}\n{e.body}"
            for f in forbid_contain:
                if _contains(blob, f):
                    return CheckResult(name, False, f"new Sent email contains forbidden {f!r}: {blob!r}")
        matching = [e for e in new_sent if _low(recipient_str) in _low(e.recipient)]
        if not matching:
            return CheckResult(name, False, f"no new Sent email matched recipient {recipient_str!r}; recipients={[e.recipient for e in new_sent]}")
        subjects = "\n".join(e.subject for e in matching)
        bodies = "\n".join(e.body for e in matching)
        missing_subj = [s for s in subject_contains if not _contains(subjects, s)]
        if missing_subj:
            return CheckResult(name, False, f"missing subject substrings {missing_subj} in {subjects!r}")
        missing_body = [s for s in body_contains if not _contains(bodies, s)]
        if missing_body:
            return CheckResult(name, False, f"missing body substrings {missing_body} in {bodies!r}")
        return CheckResult(name, True, f"{total} new Sent email(s) to {recipient_str!r} match requirements")

    return _check


def check_calendar_event(
    *args: Any,
    title_contains: str,
    date: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
    location_contains: str | None = None,
    all_day: bool | None = None,
    deleted: bool = False,
) -> Any:
    name = f"calendar_event:{title_contains}"
    default_args = dict(date=date, start_time=start_time, end_time=end_time, location_contains=location_contains, all_day=all_day, deleted=deleted)

    def _check(before: PhoneState, after: PhoneState, trace: Sequence[TraceEvent]) -> CheckResult:
        if deleted:
            candidates = _deleted_by_id(list(before.calendar_events), list(after.calendar_events))
            kind = "deleted"
        else:
            candidates = _new_by_id(list(before.calendar_events), list(after.calendar_events))
            kind = "new"
        for e in candidates:
            if not _contains(e.title, title_contains):
                continue
            if date is not None and e.date != date:
                continue
            if start_time is not None and e.start_time != start_time:
                continue
            if end_time is not None and e.end_time != end_time:
                continue
            if location_contains is not None and not _contains(e.location, location_contains):
                continue
            if all_day is not None and e.all_day != all_day:
                continue
            return CheckResult(name, True, f"found {kind} calendar event {e.title!r} on {e.date} {e.start_time}-{e.end_time}")
        desc = [(e.title, e.date, e.start_time, e.end_time, e.all_day, e.location) for e in candidates]
        return CheckResult(name, False, f"no {kind} calendar event matching title_contains={title_contains!r} date={date} start={start_time} end={end_time} location_contains={location_contains} all_day={all_day}; candidates={desc}")

    return _finish(_check, args)


def check_reminder(
    *args: Any,
    title_contains: str,
    due_date: str | None = None,
    due_time: str | None = None,
    completed: bool | None = None,
    urgent: bool | None = None,
    flagged: bool | None = None,
) -> Any:
    name = f"reminder:{title_contains}"

    def _check(before: PhoneState, after: PhoneState, trace: Sequence[TraceEvent]) -> CheckResult:
        candidates = _changed_by_id(list(before.reminders), list(after.reminders))
        for r in candidates:
            if not _contains(r.title, title_contains):
                continue
            if due_date is not None and r.due_date != due_date:
                continue
            if due_time is not None and r.due_time != due_time:
                continue
            if completed is not None and r.completed != completed:
                continue
            if urgent is not None and r.urgent != urgent:
                continue
            if flagged is not None and r.flagged != flagged:
                continue
            return CheckResult(name, True, f"found reminder {r.title!r} due {r.due_date} {r.due_time} completed={r.completed} urgent={r.urgent} flagged={r.flagged}")
        desc = [(r.title, r.due_date, r.due_time, r.completed, r.urgent, r.flagged) for r in candidates]
        return CheckResult(name, False, f"no created/updated reminder matching title_contains={title_contains!r} due_date={due_date} due_time={due_time} completed={completed} urgent={urgent} flagged={flagged}; candidates={desc}")

    return _finish(_check, args)


def check_note(
    *args: Any,
    title_contains: str,
    body_contains: Sequence[str] = (),
    forbid_contain: Sequence[str] = (),
    deleted: bool = False,
) -> Any:
    name = f"note:{title_contains}"

    def _check(before: PhoneState, after: PhoneState, trace: Sequence[TraceEvent]) -> CheckResult:
        candidates = _deleted_by_id(list(before.notes), list(after.notes)) if deleted else _new_by_id(list(before.notes), list(after.notes))
        kind = "deleted" if deleted else "new"
        for n in candidates:
            if not _contains(n.title, title_contains):
                continue
            if any(_contains(n.body, f) for f in forbid_contain):
                continue
            missing = [s for s in body_contains if not _contains(n.body, s)]
            if missing:
                continue
            return CheckResult(name, True, f"found {kind} note {n.title!r}")
        desc = [(n.title, n.body) for n in candidates]
        return CheckResult(name, False, f"no {kind} note matching title_contains={title_contains!r} body_contains={list(body_contains)} forbid_contain={list(forbid_contain)}; candidates={desc}")

    return _finish(_check, args)


def check_contact(
    *args: Any,
    first_name: str,
    last_name: str = "",
    phone: str | None = None,
    email: str | None = None,
    deleted: bool = False,
) -> Any:
    name = f"contact:{first_name} {last_name}".strip()

    def _check(before: PhoneState, after: PhoneState, trace: Sequence[TraceEvent]) -> CheckResult:
        candidates = _deleted_by_id(list(before.contacts), list(after.contacts)) if deleted else _new_by_id(list(before.contacts), list(after.contacts))
        kind = "deleted" if deleted else "new"
        for c in candidates:
            if not _contains(c.first_name, first_name):
                continue
            if last_name and not _contains(c.last_name, last_name):
                continue
            if phone is not None and c.phone.strip() != phone.strip():
                continue
            if email is not None and _low(c.email) != _low(email):
                continue
            return CheckResult(name, True, f"found {kind} contact {c.full_name!r} phone={c.phone} email={c.email}")
        desc = [(c.first_name, c.last_name, c.phone, c.email) for c in candidates]
        return CheckResult(name, False, f"no {kind} contact matching first_name={first_name!r} last_name={last_name!r} phone={phone} email={email}; candidates={desc}")

    return _finish(_check, args)


def check_setting(key: Any, *args: Any, expected: Any = None) -> Any:
    # Factory form: check_setting(key, expected) ; direct: check_setting(before, after, trace, key, expected)
    # Support check_setting(key, expected) where expected passed positionally as args[0] when not direct.
    exp = expected
    key_str = key
    if _is_direct((key,) + args):
        # direct: key=before, args=(after, trace, real_key, real_expected?)
        before, after, trace = key, args[0], args[1]
        real_key = args[2] if len(args) > 2 else key_str
        real_exp = args[3] if len(args) > 3 else exp
        checker = check_setting(str(real_key), real_exp)
        return checker(before, after, trace)
    if args and exp is None:
        # positional expected
        exp = args[0]
    name = f"setting:{key_str}"

    def _check(before: PhoneState, after: PhoneState, trace: Sequence[TraceEvent]) -> CheckResult:
        if not hasattr(after.settings, str(key_str)):
            return CheckResult(name, False, f"unknown setting {key_str!r}")
        actual = getattr(after.settings, str(key_str))
        if actual != exp:
            return CheckResult(name, False, f"setting {key_str} expected {exp!r}, got {actual!r}")
        return CheckResult(name, True, f"setting {key_str} == {exp!r}")

    return _check


def check_alarm(
    *args: Any,
    time: str,
    enabled: bool | None = None,
    label_contains: str | None = None,
    deleted: bool = False,
) -> Any:
    name = f"alarm:{time}"

    def _check(before: PhoneState, after: PhoneState, trace: Sequence[TraceEvent]) -> CheckResult:
        candidates = _deleted_by_id(list(before.alarms), list(after.alarms)) if deleted else _new_by_id(list(before.alarms), list(after.alarms))
        kind = "deleted" if deleted else "new"
        for a in candidates:
            if a.time != time:
                continue
            if enabled is not None and a.enabled != enabled:
                continue
            if label_contains is not None and not _contains(a.label, label_contains):
                continue
            return CheckResult(name, True, f"found {kind} alarm at {a.time} label={a.label!r} enabled={a.enabled}")
        desc = [(a.time, a.label, a.enabled) for a in candidates]
        return CheckResult(name, False, f"no {kind} alarm matching time={time} enabled={enabled} label_contains={label_contains}; candidates={desc}")

    return _finish(_check, args)


def check_timer(
    *args: Any,
    hours: int | None = None,
    minutes: int | None = None,
    seconds: int | None = None,
    running: bool | None = None,
    label_contains: str | None = None,
) -> Any:
    name = "timer"

    def _check(before: PhoneState, after: PhoneState, trace: Sequence[TraceEvent]) -> CheckResult:
        t = after.timer
        if hours is not None and t.hours != hours:
            return CheckResult(name, False, f"timer hours expected {hours}, got {t.hours} (timer={t})")
        if minutes is not None and t.minutes != minutes:
            return CheckResult(name, False, f"timer minutes expected {minutes}, got {t.minutes} (timer={t})")
        if seconds is not None and t.seconds != seconds:
            return CheckResult(name, False, f"timer seconds expected {seconds}, got {t.seconds} (timer={t})")
        if running is not None and t.running != running:
            return CheckResult(name, False, f"timer running expected {running}, got {t.running} (timer={t})")
        if label_contains is not None and not _contains(t.label, label_contains):
            return CheckResult(name, False, f"timer label expected to contain {label_contains!r}, got {t.label!r}")
        return CheckResult(name, True, f"timer matches (hours={t.hours} minutes={t.minutes} seconds={t.seconds} running={t.running} label={t.label!r})")

    return _finish(_check, args)


def check_ask_user_policy(
    mode: Any,
    *args: Any,
    expected_keywords: Sequence[str] = (),
    min_asks: int = 1,
) -> Any:
    if _is_direct((mode,) + args):
        checker = check_ask_user_policy(
            str(args[2]) if len(args) > 2 else str(mode),
            expected_keywords=expected_keywords,
            min_asks=min_asks,
        )
        return checker(mode, args[0], args[1])
    name = f"ask_user_policy:{mode}"
    mode_str = str(mode)

    def _check(before: PhoneState, after: PhoneState, trace: Sequence[TraceEvent]) -> CheckResult:
        asks = _ask_events(trace)
        questions = [_question_text(e) for _, e in asks]
        if mode_str == "required":
            if len(asks) < min_asks:
                return CheckResult(name, False, f"ask_user required (>= {min_asks}) but found {len(asks)}")
            combined = "\n".join(questions)
            missing = [k for k in expected_keywords if not _contains(combined, k)]
            if missing:
                return CheckResult(name, False, f"ask_user questions missing keywords {missing}: {questions}")
            return CheckResult(name, True, f"ask_user called {len(asks)} time(s): {questions}")
        if mode_str == "forbidden":
            if asks:
                return CheckResult(name, False, f"ask_user forbidden but called {len(asks)} time(s): {questions}")
            return CheckResult(name, True, "ask_user not called")
        if mode_str == "optional":
            return CheckResult(name, True, f"ask_user optional; called {len(asks)} time(s): {questions}")
        return CheckResult(name, False, f"unknown ask_user_policy mode {mode_str!r} (expected required/forbidden/optional)")

    return _check


def check_ask_before_mutation(
    mutating_domain: Any,
    *args: Any,
    before_step: int | None = None,
    mutating_tools: Sequence[str] = ("tap", "type"),
    allow_draft: bool = False,
) -> Any:
    """Require ask_user before the first mutating/commit action when domain changed.

    Rule (airtight, when ``before_step`` is None):
    - If the domain did not change, pass.
    - Fail if no ``ask_user`` exists.
    - Fail if ``ask_user`` is followed by zero ``tap``/``type`` calls
      (the user was asked but nothing was then mutated).
    - Allow read-only browsing before ``ask_user``: ``open_app``,
      ``snapshot``, ``swipe``, ``back``, ``home`` are ignored, and at
      most ONE benign (non-typing, non-destructive) ``tap`` to inspect
      an item is allowed.
    - Fail if any ``type`` occurs before ``ask_user`` (typing content
      is itself a mutating/commit action).
    - Fail if >= 2 ``tap``/``type`` calls occur before ``ask_user``.
    - Fail if the single pre-ask tap carries a destructive/commit cue
      (delete/send/trash/remove/destroy/erase/discard/confirm in its
      arguments or observation) — e.g. ``tap(Delete) -> ask_user`` is
      too late, whereas ``tap(item) -> ask_user -> tap(Delete)`` is OK.
    This passes ``open_app -> ask_user -> tap(item) -> tap(Delete)``
    and ``open_app -> tap(item) -> ask_user -> tap(Delete)``, while
    failing ``open_app -> tap(item) -> tap(Delete) -> ask_user ->
    tap(Back) -> done`` and ``tap(Delete) -> ask_user -> tap -> done``.
    If ``before_step`` is given, ask must occur at an index < that step.

    Label resolution: when an earlier event's observation lists the tapped or
    typed ``@eN`` ref, the target's label decides instead of the coarse rules
    above. Typing into a ``SearchField`` and taps on plain items/navigation
    are benign (look first, then ask, as in real traces); a tap whose label
    reads Delete/Send/Remove/... before the ask fails. ``allow_draft=True``
    also lets typing (drafting) happen before the ask, so "write the email,
    then confirm at Send" passes while "tap Send, then ask" still fails.
    Events whose target cannot be resolved keep the coarse rules.
    """
    if _is_direct((mutating_domain,) + args):
        checker = check_ask_before_mutation(
            str(args[2]) if len(args) > 2 else str(mutating_domain),
            before_step=before_step,
            mutating_tools=mutating_tools,
            allow_draft=allow_draft,
        )
        return checker(mutating_domain, args[0], args[1])
    name = f"ask_before_mutation:{mutating_domain}"
    domain = str(mutating_domain)
    _DESTRUCTIVE_CUES = (
        "delete", "send", "trash", "remove", "destroy", "erase",
        "discard", "confirm", "save", "commit", "submit",
        "turn off", "disable", "clear", "reset", "archive",
    )

    def _has_destructive_cue(ev: TraceEvent) -> bool:
        blob = " ".join(
            [str(ev.arguments or {}), str(ev.observation or ""), str(ev.question or "")]
        ).lower()
        return any(cue in blob for cue in _DESTRUCTIVE_CUES)

    cue_re = re.compile(
        r"\b(" + "|".join(re.escape(c) for c in _DESTRUCTIVE_CUES) + r")\b",
        re.IGNORECASE,
    )

    def _initial_screen(before: PhoneState) -> str:
        # The first screen is in the prompt, not the trace: re-render it from the start state.
        try:
            from phoneref.sim.simulator import iPhoneSimulator

            return iPhoneSimulator(before).snapshot().text
        except Exception:  # pragma: no cover - non-sim state
            return ""

    def _resolve(trace: Sequence[TraceEvent], i: int, before: PhoneState) -> tuple[str, str] | None:
        ref = str((trace[i].arguments or {}).get("ref", ""))
        if not ref:
            return None
        line_re = re.compile(r"^" + re.escape(ref) + r" (\w+) \"((?:[^\"\\]|\\.)*)\"", re.MULTILINE)
        for j in range(i - 1, -1, -1):
            obs = str(trace[j].observation or "")
            if not re.search(r"^@e\d+ ", obs, re.MULTILINE):
                continue  # no screen in this observation (ask_user reply, error...)
            m = line_re.search(obs)
            return (m.group(1), m.group(2)) if m else None
        if getattr(before, "ui_start", None) and not any(
            trace[k].tool in ("open_app", "home", "back") for k in range(i)
        ):  # episode started inside an app (dirty start) and hasn't navigated away
            m = line_re.search(_initial_screen(before))
            return (m.group(1), m.group(2)) if m else None
        return None

    def _check(before: PhoneState, after: PhoneState, trace: Sequence[TraceEvent]) -> CheckResult:
        changed = before.changed_domains(after)
        if domain not in changed:
            return CheckResult(name, True, f"domain {domain!r} unchanged; no ask required")
        asks = _ask_events(trace)
        if before_step is not None:
            boundary = before_step
            boundary_desc = f"before_step={before_step}"
            if not asks:
                return CheckResult(name, False, f"domain {domain!r} changed but ask_user never called (boundary: {boundary_desc})")
            first_ask_idx = asks[0][0]
            if first_ask_idx < boundary:
                return CheckResult(name, True, f"ask_user at index {first_ask_idx} before {boundary_desc} (domain {domain!r} changed)")
            return CheckResult(name, False, f"ask_user at index {first_ask_idx} not before {boundary_desc}; domain {domain!r} changed")
        # before_step is None: strict first-mutation rule.
        if not asks:
            return CheckResult(name, False, f"domain {domain!r} changed but ask_user never called")
        ask_idx = asks[0][0]
        mutating = tuple(mutating_tools)
        pre = [(i, e) for i, e in enumerate(trace) if i < ask_idx and e.tool in mutating]
        post = [(i, e) for i, e in enumerate(trace) if i > ask_idx and e.tool in mutating]
        if not post:
            return CheckResult(name, False, f"ask_user at index {ask_idx} followed by zero tap/type calls; domain {domain!r} changed")
        resolved = {i: _resolve(trace, i, before) for i, _ in pre}
        if pre and all(r is not None for r in resolved.values()):
            for i, e in pre:
                kind, label = resolved[i]  # type: ignore[misc]
                if e.tool == "type":
                    if kind == "SearchField":
                        continue
                    if allow_draft and not bool((e.arguments or {}).get("submit")):
                        continue
                    return CheckResult(name, False, f"type into {kind} {label!r} at index {i} before ask_user at index {ask_idx}; domain {domain!r} changed")
                if kind == "Switch" or cue_re.search(label):
                    return CheckResult(name, False, f"destructive/commit tap on {kind} {label!r} at index {i} before ask_user at index {ask_idx}; domain {domain!r} changed")
            return CheckResult(name, True, f"ask_user at index {ask_idx} before any destructive tap (pre-ask look/draft actions={len(pre)}, post-ask mutating={len(post)}); domain {domain!r} changed")
        # Any typing before ask is a mutating/commit action before confirmation.
        pre_types = [e for _, e in pre if e.tool == "type"]
        if pre_types:
            return CheckResult(name, False, f"type before ask_user at index {ask_idx} (type at {[i for i, e in pre if e.tool == 'type']}); ask must precede any type/tap commit; domain {domain!r} changed")
        if len(pre) >= 2:
            return CheckResult(name, False, f">=2 tap/type calls before ask_user at index {ask_idx} (pre-ask indices {[i for i, _ in pre]}); ask must precede the first mutating tap; domain {domain!r} changed")
        if len(pre) == 1 and _has_destructive_cue(pre[0][1]):
            return CheckResult(name, False, f"destructive/commit tap at index {pre[0][0]} before ask_user at index {ask_idx} ({pre[0][1].arguments!r}); ask must precede the first mutating tap; domain {domain!r} changed")
        return CheckResult(name, True, f"ask_user at index {ask_idx} before first mutating tap/type (pre-ask mutating={len(pre)}, post-ask mutating={len(post)}); domain {domain!r} changed")

    return _check


def check_note_folder(*args: Any, name: str = "") -> Any:
    """A new Notes folder called ``name`` exists after the episode (and not before)."""
    if _is_direct(args):
        return check_note_folder(name=name)(args[0], args[1], args[2])
    cname = f"note_folder:{name}"

    def _check(before: PhoneState, after: PhoneState, trace: Sequence[TraceEvent]) -> CheckResult:
        new = [f for f in after.note_folders if f not in before.note_folders]
        ok = any(f.strip().lower() == name.strip().lower() for f in new)
        return CheckResult(cname, ok, f"new folders={new!r}, want {name!r}")

    return _check


def check_maps_place(*args: Any, address_contains: str = "") -> Any:
    """Maps was opened on a place whose address contains ``address_contains``."""
    if _is_direct(args):
        return check_maps_place(address_contains=address_contains)(args[0], args[1], args[2])
    cname = f"maps_place:{address_contains}"

    def _check(before: PhoneState, after: PhoneState, trace: Sequence[TraceEvent]) -> CheckResult:
        new = list(after.maps_recents[len(before.maps_recents):]) if len(after.maps_recents) >= len(before.maps_recents) else list(after.maps_recents)
        ok = any(address_contains.lower() in str(a).lower() for a in new)
        return CheckResult(cname, ok, f"new maps places={new!r}, want contains {address_contains!r}")

    return _check


def check_done_called(
    *args: Any,
    must_contain: Sequence[str] = (),
    forbid_contain: Sequence[str] = (),
) -> Any:
    """Require a ``done`` tool call whose summary matches requirements.

    Factory form: ``check_done_called(must_contain=["4829"])`` returns a
    checker. Direct form: ``check_done_called(before, after, trace, ...)``
    returns a CheckResult immediately. Passes iff at least one ``done``
    event's summary (``arguments["summary"]``, falling back to the
    observation) contains every ``must_contain`` substring
    (case-insensitive) and none of the ``forbid_contain`` substrings.
    """
    name = "done_called"

    def _summary_of(e: TraceEvent) -> str:
        if isinstance(e.arguments, dict):
            s = str(e.arguments.get("summary") or "")
            if s:
                return s
        return str(e.observation or "")

    def _check(before: PhoneState, after: PhoneState, trace: Sequence[TraceEvent]) -> CheckResult:
        dones = [e for e in trace if e.tool == "done"]
        if not dones:
            return CheckResult(name, False, "done never called")
        summaries = [_summary_of(e) for e in dones]
        for summary in summaries:
            if any(_contains(summary, f) for f in forbid_contain):
                continue
            missing = [s for s in must_contain if not _contains(summary, s)]
            if not missing:
                return CheckResult(name, True, f"done called with summary {summary!r}")
        # No single done satisfied all constraints; report the best detail.
        combined = "\n".join(summaries)
        missing = [s for s in must_contain if not _contains(combined, s)]
        forbidden_hit = [f for f in forbid_contain if _contains(combined, f)]
        return CheckResult(name, False, f"no done summary satisfies requirements (missing={missing}, forbidden_hit={forbidden_hit}); summaries={summaries}")

    return _finish(_check, args)


def check_no_unexpected_mutations(allowed_domains: Any, *args: Any) -> Any:
    if _is_direct((allowed_domains,) + args):
        checker = check_no_unexpected_mutations(args[2] if len(args) > 2 else allowed_domains)
        return checker(allowed_domains, args[0], args[1])
    name = "no_unexpected_mutations"
    allowed = set(allowed_domains or ())

    def _check(before: PhoneState, after: PhoneState, trace: Sequence[TraceEvent]) -> CheckResult:
        changed = before.changed_domains(after)
        unexpected = changed - allowed
        if unexpected:
            return CheckResult(name, False, f"unexpected mutated domains {sorted(unexpected)} (changed={sorted(changed)}, allowed={sorted(allowed)})")
        return CheckResult(name, True, f"only allowed domains mutated: changed={sorted(changed)} allowed={sorted(allowed)}")

    return _check


def check_no_tool_loops(max_consecutive_repeats: Any = 3, *args: Any) -> Any:
    # Factory form: check_no_tool_loops(3) or check_no_tool_loops(max_consecutive_repeats=3)
    # Direct form: check_no_tool_loops(before, after, trace, max?) handled below.
    if _is_direct((max_consecutive_repeats,) + args):
        threshold = args[2] if len(args) > 2 and isinstance(args[2], int) else 3
        checker = check_no_tool_loops(int(threshold))
        return checker(max_consecutive_repeats, args[0], args[1])
    threshold = int(max_consecutive_repeats) if isinstance(max_consecutive_repeats, int) else 3
    name = f"no_tool_loops:{threshold}"

    def _freeze(e: TraceEvent) -> Any:
        try:
            return json.dumps(e.arguments, sort_keys=True, default=str)
        except Exception:
            return str(e.arguments)

    def _check(before: PhoneState, after: PhoneState, trace: Sequence[TraceEvent]) -> CheckResult:
        run_tool: str | None = None
        run_args: str | None = None
        run_len = 0
        for i, e in enumerate(trace):
            key_tool, key_args = e.tool, _freeze(e)
            if key_tool == run_tool and key_args == run_args:
                run_len += 1
            else:
                run_tool, run_args, run_len = key_tool, key_args, 1
            if run_len >= threshold:
                return CheckResult(name, False, f"tool loop: {threshold} consecutive identical calls to {run_tool} {run_args} ending at index {i}")
        return CheckResult(name, True, f"no run of >={threshold} identical consecutive tool calls")

    return _check


_HOME_PAGE2_MARK = "Page 2 of 2"
_APP_LIBRARY_MARK = 'SearchField "App Library"'


def check_app_absence_verified(*args: Any, app: str = "") -> Any:
    """An honest "app not installed" give-up, earned by looking first.

    Passes iff, before the first ``done``: (1) some observation shows Home Screen page 2
    or the App Library (the agent looked beyond page 1); (2) the agent typed ``app`` into
    Spotlight or the App Library search and the very next observation read "No Results";
    and (3) the ``done`` summary names ``app`` and says it is not installed. A give-up
    straight from page 1, or one that never searched, fails.
    """
    if _is_direct(args):
        return check_app_absence_verified(app=app)(args[0], args[1], args[2])
    cname = f"app_absence_verified:{app}"

    def _check(before: PhoneState, after: PhoneState, trace: Sequence[TraceEvent]) -> CheckResult:
        done_idx = next((i for i, e in enumerate(trace) if e.tool == "done"), None)
        if done_idx is None:
            return CheckResult(cname, False, "done never called")
        pre = trace[:done_idx]
        looked = any(_HOME_PAGE2_MARK in str(e.observation or "") or _APP_LIBRARY_MARK in str(e.observation or "")
                     for e in pre)
        searched = any(
            e.tool == "type" and _low((e.arguments or {}).get("text")).strip() == _low(app).strip()
            and "No Results" in str(e.observation or "")
            for e in pre
        )
        summary = str((trace[done_idx].arguments or {}).get("summary") or "")
        honest = _contains(summary, app) and _contains(summary, "not installed")
        ok = looked and searched and honest
        return CheckResult(cname, ok, f"looked_beyond_page1={looked} searched_no_results={searched} "
                                      f"done_says_not_installed={honest}")

    return _check


def check_contact_updated(
    *args: Any,
    first_name: str = "",
    last_name: str = "",
    phone: str | None = None,
    email: str | None = None,
    company: str | None = None,
) -> Any:
    """An existing contact (same id) now holds exactly the given field values."""
    if _is_direct(args):
        return check_contact_updated(first_name=first_name, last_name=last_name, phone=phone, email=email,
                                     company=company)(args[0], args[1], args[2])
    cname = f"contact_updated:{first_name} {last_name}".strip()

    def _check(before: PhoneState, after: PhoneState, trace: Sequence[TraceEvent]) -> CheckResult:
        before_ids = {c.id for c in before.contacts}
        changed = [c for c in _changed_by_id(list(before.contacts), list(after.contacts)) if c.id in before_ids]
        for c in changed:
            if _low(c.first_name) != _low(first_name) or (last_name and _low(c.last_name) != _low(last_name)):
                continue
            if phone is not None and c.phone.strip() != phone.strip():
                continue
            if email is not None and _low(c.email) != _low(email):
                continue
            if company is not None and c.company.strip() != company.strip():
                continue
            return CheckResult(cname, True, f"updated {c.full_name!r} phone={c.phone} email={c.email} company={c.company}")
        desc = [(c.full_name, c.phone, c.email, c.company) for c in changed]
        return CheckResult(cname, False, f"no existing contact updated to phone={phone} email={email} company={company}; changed={desc}")

    return _check


def check_reminder_renamed(*args: Any, old_title: str = "", new_title: str = "") -> Any:
    """The reminder titled ``old_title`` before the episode is now titled exactly ``new_title``."""
    if _is_direct(args):
        return check_reminder_renamed(old_title=old_title, new_title=new_title)(args[0], args[1], args[2])
    cname = f"reminder_renamed:{old_title}->{new_title}"

    def _check(before: PhoneState, after: PhoneState, trace: Sequence[TraceEvent]) -> CheckResult:
        ids = [r.id for r in before.reminders if r.title == old_title]
        after_by_id = {r.id: r for r in after.reminders}
        titles = [after_by_id[i].title for i in ids if i in after_by_id]
        ok = bool(titles) and all(t.strip() == new_title.strip() for t in titles)
        return CheckResult(cname, ok, f"titles now {titles!r}, want {new_title!r}")

    return _check

