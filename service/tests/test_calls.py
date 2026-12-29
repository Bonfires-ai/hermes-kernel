"""The model's calls: admitted when afforded, deduped, run once; a phrase runs as a child turn on the kernel's loop."""

from __future__ import annotations

import pytest

from kernel_turns import keys
from kernel_turns.affordances import MAX_PATTERN
from kernel_turns.mk_client import Refused
from kernel_turns.models import JsonValue
from kernel_turns.store import MemoryTurnStore
from kernel_turns.turns import TurnEngine
from tests.conftest import BONFIRE
from tests.fakes import CATALOGUE, FakeMk, Script, frame, team_turn

MAKE = {"title": "onboard sam"}
PARTIAL_MAKE = Script(steps=[], partial=True, frames=[frame("make", title=None)])
TRIAGE_ROW: dict[str, JsonValue] = {
    "id": "triage.d2.0",
    "kind": "taught",
    "status": "live",
    "meaning": [["take", "?t", "?x"]],
    "provenance": {
        "teacher": "Kira Dace",
        "draft_id": "d2",
        "form": "triage {X} for {R}",
        "request": {"forms": ["triage {X} for {R}"], "body": [], "defaults": {"R": "me"}, "replace": False},
    },
}
FILE_ROW: dict[str, JsonValue] = {
    **TRIAGE_ROW,
    "id": "file.d3.0",
    "provenance": {"teacher": "Kira Dace", "draft_id": "d3", "form": "file {X}", "request": {"defaults": {}}},
}


async def _engine(mk: FakeMk, *extra: JsonValue) -> tuple[TurnEngine, MemoryTurnStore]:
    tools = CATALOGUE["tools"]
    assert isinstance(tools, list)
    store = MemoryTurnStore()
    await store.save_catalogue(BONFIRE, "telegram", "-100777", {**CATALOGUE, "tools": [*tools, *extra]})
    return TurnEngine(mk, store), store


def _post(**properties: JsonValue) -> JsonValue:
    return {
        "name": "post",
        "x-side-effect": True,
        "x-consent": "confirm",
        "input_schema": {"type": "object", "properties": properties, "required": list(properties)},
    }


async def test_call_admits_an_afforded_verb() -> None:
    mk = FakeMk({"make onboard sam": PARTIAL_MAKE})
    engine, store = await _engine(mk)
    view = await engine.begin(BONFIRE, team_turn("make onboard sam"))
    called = await engine.call(BONFIRE, view.turn_id, "make", MAKE)
    step = called.step
    assert called.kind == "step" and step is not None
    assert step.direct and step.tool == "make" and step.args == MAKE
    assert step.step_id == f"{view.turn_id}:call:0"
    assert step.effect_key == keys.effect_key(view.turn_id, "make", MAKE, 0)
    assert not step.needs_confirmation  # make's x-consent is speaker_turn
    stored = await store.get_turn(BONFIRE, view.turn_id)
    assert stored is not None and stored.calls == [step]


async def test_a_confirm_consent_verb_waits_for_the_board() -> None:
    mk = FakeMk({"archive JUJ-3": Script(steps=[], partial=True, frames=[frame("archive", ticket="JUJ-3")])})
    engine, _ = await _engine(mk)
    view = await engine.begin(BONFIRE, team_turn("archive JUJ-3"))
    called = await engine.call(BONFIRE, view.turn_id, "archive", {"ticket": "JUJ-3"})
    assert called.step is not None and called.step.needs_confirmation


async def test_repeat_call_returns_the_first_result() -> None:
    mk = FakeMk({"make onboard sam": PARTIAL_MAKE})
    engine, store = await _engine(mk)
    view = await engine.begin(BONFIRE, team_turn("make onboard sam"))
    first = await engine.call(BONFIRE, view.turn_id, "make", MAKE)
    assert first.step is not None
    again = await engine.call(BONFIRE, view.turn_id, "make", {"title": "onboard sam"})
    assert again.kind == "step" and again.step == first.step  # not committed yet: the same step, the same key
    ticket = {"id": "JUJ-9", "title": "onboard sam"}
    await engine.report(BONFIRE, view.turn_id, first.step.step_id, "committed", ticket)
    done = await engine.call(BONFIRE, view.turn_id, "make", MAKE)
    assert done.kind == "done" and done.value == ticket

    # the message is delivered again after its calls committed: the same turn, the same first result
    redelivered = await engine.begin(BONFIRE, team_turn("make onboard sam"))
    assert redelivered.turn_id == view.turn_id
    done = await engine.call(BONFIRE, redelivered.turn_id, "make", MAKE)
    assert done.kind == "done" and done.value == ticket
    assert [(r.tool, r.verdict) for r in await store.ledger(BONFIRE, view.turn_id)] == [
        ("make", "committed")
    ]  # nothing ran twice
    other = await engine.call(BONFIRE, view.turn_id, "make", {"title": "another"})  # different args: a second effect
    assert other.kind == "step" and other.step is not None and other.step.step_id.endswith(":call:1")


async def test_a_declined_call_is_final_and_a_tool_error_may_run_again() -> None:
    mk = FakeMk({"make onboard sam": PARTIAL_MAKE})
    engine, _ = await _engine(mk)
    view = await engine.begin(BONFIRE, team_turn("make onboard sam"))
    first = await engine.call(BONFIRE, view.turn_id, "make", MAKE)
    assert first.step is not None
    await engine.report(BONFIRE, view.turn_id, first.step.step_id, "tool_error", None, "the tap is down")
    again = await engine.call(BONFIRE, view.turn_id, "make", MAKE)
    assert again.kind == "step" and again.step == first.step  # the same key: it runs once
    await engine.report(BONFIRE, view.turn_id, first.step.step_id, "declined", None, "not today")
    with pytest.raises(Refused, match="already ended"):
        await engine.call(BONFIRE, view.turn_id, "make", MAKE)
    with pytest.raises(Refused, match="already reported declined"):
        await engine.report(BONFIRE, view.turn_id, first.step.step_id, "committed", {})


async def test_direct_report_writes_the_ledger_only() -> None:
    mk = FakeMk({"make onboard sam": PARTIAL_MAKE})
    engine, store = await _engine(mk)
    view = await engine.begin(BONFIRE, team_turn("make onboard sam"))
    called = await engine.call(BONFIRE, view.turn_id, "make", MAKE)
    assert called.step is not None
    after = await engine.report(BONFIRE, view.turn_id, called.step.step_id, "committed", {"id": "JUJ-9"})
    assert mk.calls_of("resume") == [] and mk.calls_of("retry") == []  # the kernel never hears of it
    [row] = await store.ledger(BONFIRE, view.turn_id)
    assert (row.step_id, row.tool, row.args, row.value) == (called.step.step_id, "make", MAKE, {"id": "JUJ-9"})
    assert after.status == "unread" and after.pending is None
    await engine.report(
        BONFIRE, view.turn_id, called.step.step_id, "committed", {"id": "JUJ-9"}
    )  # the same report again
    assert len(await store.ledger(BONFIRE, view.turn_id)) == 1


async def test_phrase_call_begins_a_child_turn() -> None:
    triage = {"ticket": "JUJ-3"}
    mk = FakeMk(
        {
            "triage JUJ-3": Script(
                steps=[], partial=True, frames=[frame("triage.d2.0", "phrase", construction="frame.triage.d2.0.triage")]
            ),
            "triage JUJ-3 for me": Script(steps=[("take", triage)], phrase="triage.d2.0"),
        }
    )
    mk.rows = [TRIAGE_ROW, FILE_ROW]
    engine, store = await _engine(mk)
    view = await engine.begin(BONFIRE, team_turn("triage JUJ-3"))
    assert view.affordances[0] == "triage.d2.0"
    called = await engine.call(BONFIRE, view.turn_id, "triage.d2.0", {"X": "JUJ-3"})
    assert called.kind == "turn" and called.turn_id is not None
    child = await store.get_turn(BONFIRE, called.turn_id)
    assert child is not None and child.text == "triage JUJ-3 for me" and child.parent == view.turn_id
    assert child.message_id == "42:call:0" and child.status == "licensed" and child.phrase == "triage.d2.0"
    assert called.step is not None and called.step == child.pending and called.step.tool == "take"
    assert not called.step.direct  # the child runs the kernel's steps: its report resumes the kernel
    assert mk.calls_of("plan")[-1]["committed"] == []

    done = await engine.report(BONFIRE, called.turn_id, called.step.step_id, "committed", {"id": "JUJ-3"})
    assert done.status == "done" and done.parent == view.turn_id
    again = await engine.call(
        BONFIRE, view.turn_id, "triage.d2.0", {"X": "JUJ-3"}
    )  # the same phrase call: the same child
    assert again.kind == "turn" and again.turn_id == called.turn_id and again.step is None
    assert len(mk.calls_of("plan")) == 2  # the message and the child, planned once each


async def test_a_phrase_call_is_its_rendered_sentence_however_the_args_are_spelled() -> None:
    """A phrase's effect is the sentence it renders, so args that render the same sentence are the
    same call (slot names ignore case; a default given explicitly is the default): one child, one effect key."""
    mk = FakeMk(
        {
            "triage JUJ-3": Script(
                steps=[], partial=True, frames=[frame("triage.d2.0", "phrase", construction="frame.triage.d2.0.triage")]
            ),
            "triage JUJ-3 for me": Script(steps=[("take", {"ticket": "JUJ-3"})], phrase="triage.d2.0"),
        }
    )
    mk.rows = [TRIAGE_ROW, FILE_ROW]
    engine, store = await _engine(mk)
    view = await engine.begin(BONFIRE, team_turn("triage JUJ-3"))
    first = await engine.call(BONFIRE, view.turn_id, "triage.d2.0", {"X": "JUJ-3"})
    assert first.kind == "turn" and first.step is not None
    for spelled in ({"x": "JUJ-3"}, {"X": "JUJ-3", "R": "me"}, {"x": "JUJ-3", "r": "me"}):
        again = await engine.call(BONFIRE, view.turn_id, "triage.d2.0", spelled)
        assert again.kind == "turn" and again.turn_id == first.turn_id, spelled
        assert again.step is not None and again.step.effect_key == first.step.effect_key
    stored = await store.get_turn(BONFIRE, view.turn_id)
    assert stored is not None and len(stored.children) == 1
    assert len(mk.calls_of("plan")) == 2  # the message and its one child, nothing planned again


async def test_a_phrase_slot_with_no_value_is_refused() -> None:
    mk = FakeMk(
        {
            "file it": Script(
                steps=[], partial=True, frames=[frame("file.d3.0", "phrase", construction="frame.file.d3.0.file")]
            )
        }
    )
    mk.rows = [FILE_ROW]
    engine, _ = await _engine(mk)
    view = await engine.begin(BONFIRE, team_turn("file it"))
    with pytest.raises(Refused, match="X has no value and no default"):
        await engine.call(BONFIRE, view.turn_id, "file.d3.0", {})
    with pytest.raises(Refused, match="file.d3.0 takes X"):
        await engine.call(BONFIRE, view.turn_id, "file.d3.0", {"Y": "z"})
    assert len(mk.calls_of("plan")) == 1  # no child turn was planned


async def test_a_phrase_the_kernel_does_not_read_is_refused_and_leaves_no_call() -> None:
    mk = FakeMk(
        {
            "file it": Script(
                steps=[], partial=True, frames=[frame("file.d3.0", "phrase", construction="frame.file.d3.0.file")]
            )
        }
    )
    mk.rows = [FILE_ROW]
    engine, store = await _engine(mk)
    view = await engine.begin(BONFIRE, team_turn("file it"))
    with pytest.raises(Refused, match="did not read as 'file JUJ-3'"):
        await engine.call(BONFIRE, view.turn_id, "file.d3.0", {"X": "JUJ-3"})
    stored = await store.get_turn(BONFIRE, view.turn_id)
    assert stored is not None and stored.children == []
    mk.scripts["file JUJ-3"] = Script(steps=[("take", {"ticket": "JUJ-3"})], phrase="file.d3.0")
    ok = await engine.call(BONFIRE, view.turn_id, "file.d3.0", {"X": "JUJ-3"})  # the same child turn, planned again
    assert ok.kind == "turn" and ok.step is not None


async def test_an_unread_phrase_call_does_not_poison_the_next_call() -> None:
    mk = FakeMk({"file it": Script(steps=[], partial=True, frames=[frame("file.d3.0", "phrase")])})
    mk.rows = [FILE_ROW]
    engine, store = await _engine(mk)
    view = await engine.begin(BONFIRE, team_turn("file it"))
    with pytest.raises(Refused, match="did not read"):
        await engine.call(
            BONFIRE, view.turn_id, "file.d3.0", {"X": "JUJ-3"}
        )  # the child is saved unread, never admitted
    mk.scripts["file JUJ-5"] = Script(steps=[("take", {"ticket": "JUJ-5"})], phrase="file.d3.0")
    ok = await engine.call(BONFIRE, view.turn_id, "file.d3.0", {"X": "JUJ-5"})
    assert ok.step is not None and ok.step.args == {"ticket": "JUJ-5"} and ok.turn_id is not None
    child = await store.get_turn(BONFIRE, ok.turn_id)
    assert child is not None and child.text == "file JUJ-5" and child.message_id.endswith(":call:1")
    again = await engine.call(BONFIRE, view.turn_id, "file.d3.0", {"X": "JUJ-5"})
    assert again.turn_id == ok.turn_id


async def test_every_form_of_a_phrase_can_be_called_and_a_staged_draft_cannot() -> None:
    forms = ["brew {X} for {R}", "brew {X}"]

    def row(k: int, draft: str, status: str) -> dict[str, JsonValue]:
        request: dict[str, JsonValue] = {"forms": list(forms), "body": [], "defaults": {}, "replace": False}
        provenance: dict[str, JsonValue] = {
            "teacher": "Kira Dace",
            "draft_id": draft,
            "form": forms[k],
            "request": request,
        }
        return {**TRIAGE_ROW, "id": f"brew.{draft}.{k}", "status": status, "provenance": provenance}

    rows = [row(0, "d1", "live"), row(1, "d1", "live")]
    staged = row(0, "d9", "staged")
    mk = FakeMk(
        {
            "brew tea": Script(
                steps=[], partial=True, frames=[frame("brew.d1.1", "phrase", construction="frame.brew.d1.1.brew")]
            ),
            "brew tea for me": Script(steps=[("take", {"ticket": "t"})], phrase="brew.d1.0"),
        }
    )
    mk.rows = [*rows, staged]
    engine, _ = await _engine(mk)
    view = await engine.begin(BONFIRE, team_turn("brew tea"))
    called = await engine.call(BONFIRE, view.turn_id, "brew.d1.1", {"X": "tea", "R": "me"})
    assert called.kind == "turn" and called.step is not None  # the second form's frame names the same draft
    mk.scripts["brew tea"] = Script(steps=[], partial=True, frames=[frame("brew.d9.0", "phrase")])
    other = await engine.begin(BONFIRE, team_turn("brew tea", message_id="43"))
    with pytest.raises(Refused, match="not a phrase this group has taught"):
        await engine.call(BONFIRE, other.turn_id, "brew.d9.0", {"X": "tea", "R": "me"})


async def test_a_phrase_the_kernel_read_as_another_is_not_called() -> None:
    mk = FakeMk(
        {
            "file it": Script(steps=[], partial=True, frames=[frame("file.d3.0", "phrase")]),
            "file JUJ-3": Script(steps=[("take", {"ticket": "JUJ-3"})], phrase="broad.d7.0"),
        }
    )
    mk.rows = [FILE_ROW]
    engine, store = await _engine(mk)
    view = await engine.begin(BONFIRE, team_turn("file it"))
    with pytest.raises(Refused, match="read it as another phrase"):
        await engine.call(BONFIRE, view.turn_id, "file.d3.0", {"X": "JUJ-3"})
    stored = await store.get_turn(BONFIRE, view.turn_id)
    assert stored is not None and stored.children == []


SECRET = "the-address-of-the-safehouse"


async def test_a_call_whose_text_breaks_its_schema_pattern_is_refused_before_it_is_a_step() -> None:
    mk = FakeMk({"post it": Script(steps=[], partial=True, frames=[frame("post", title=None)])})
    post = _post(title={"type": "string"}, script={"type": "string", "pattern": r"^\S+$"})
    engine, store = await _engine(mk, post)
    view = await engine.begin(BONFIRE, team_turn("post it"))
    with pytest.raises(Refused) as refused:
        await engine.call(BONFIRE, view.turn_id, "post", {"title": "Mend the gate", "script": "lint passes and test"})
    assert (refused.value.why, refused.value.detail) == ("bad_args", r"post: script must match ^\S+$")
    stored = await store.get_turn(BONFIRE, view.turn_id)
    assert stored is not None and stored.calls == []
    called = await engine.call(BONFIRE, view.turn_id, "post", {"title": "Mend the gate", "script": "lint"})
    assert called.step is not None and called.step.needs_confirmation


@pytest.mark.parametrize(
    ("pattern", "text"),
    [
        (r"^\S+$", "lint\n"),  # `$` is the end of the text, not the line before a last newline
        (r"^\d+$", "\u0663"),  # `\d` is an ASCII digit
        (r"^(\w+\s?)*$", "a" * 5000 + "!"),  # a backtracking engine never comes back from this one
    ],
)
async def test_a_schema_pattern_is_read_as_json_schema_reads_it(pattern: str, text: str) -> None:
    mk = FakeMk({"post it": Script(steps=[], partial=True, frames=[frame("post")])})
    engine, _ = await _engine(mk, _post(script={"type": "string", "pattern": pattern, "description": "One script."}))
    view = await engine.begin(BONFIRE, team_turn("post it"))
    with pytest.raises(Refused) as refused:
        await engine.call(BONFIRE, view.turn_id, "post", {"script": text})
    assert refused.value.detail == f"post: script must match {pattern} (One script.)"


@pytest.mark.parametrize("pattern", [r"^(?!lint)", "x" * (MAX_PATTERN + 1)])
async def test_a_schema_pattern_that_cannot_be_applied_is_skipped_and_logged(
    pattern: str, caplog: pytest.LogCaptureFixture
) -> None:
    mk = FakeMk({"post it": Script(steps=[], partial=True, frames=[frame("post")])})
    engine, _ = await _engine(mk, _post(script={"type": "string", "pattern": pattern}))
    view = await engine.begin(BONFIRE, team_turn("post it"))
    called = await engine.call(BONFIRE, view.turn_id, "post", {"script": "lint"})
    assert called.step is not None and called.step.needs_confirmation
    assert "pattern_skipped: tool=post arg=script" in caplog.text and "lint" not in caplog.text


async def test_every_refused_call_carries_a_reason_class_with_no_value_in_it() -> None:
    mk = FakeMk(
        {
            "file it": Script(
                steps=[], partial=True, frames=[frame("file.d3.0", "phrase", construction="frame.file.d3.0.file")]
            )
        }
    )
    mk.rows = [FILE_ROW]
    engine, _ = await _engine(mk)
    view = await engine.begin(BONFIRE, team_turn("file it"))
    for tool, args, reason in (
        ("file.d3.0", {}, "slot_missing"),
        ("file.d3.0", {"Y": SECRET}, "stray_arg"),
        ("file.d3.0", {"X": 7}, "stray_arg"),
        ("file.d3.0", {"X": SECRET}, "not_read"),
        ("nothing.at.all", {"X": SECRET}, "unknown"),
        ("teach_phrase", {}, "own_route"),
        ("think", {}, "think_step"),
    ):
        with pytest.raises(Refused) as refused:
            await engine.call(BONFIRE, view.turn_id, tool, args)
        assert refused.value.why == reason and SECRET not in refused.value.why
    with pytest.raises(Refused) as refused:
        await engine.call(BONFIRE, view.turn_id, "file.d3.0", {"X": SECRET})
    assert SECRET in refused.value.detail  # the sentence for the model holds it, so the log never takes the sentence


async def test_a_phrase_step_whose_text_breaks_its_schema_pattern_ends_the_phrase_before_it_runs() -> None:
    """The steps the kernel plans are held to the pattern the model's calls are, the first and any after it."""
    bad: dict[str, JsonValue] = {"script": "lint && test"}
    mk = FakeMk(
        {
            "triage JUJ-3": Script(steps=[], partial=True, frames=[frame("triage.d2.0", "phrase")]),
            "triage JUJ-3 for me": Script(steps=[("post", bad)], phrase="triage.d2.0"),
            "triage JUJ-4 for me": Script(steps=[("take", {"ticket": "JUJ-4"}), ("post", bad)], phrase="triage.d2.0"),
        }
    )
    mk.rows = [TRIAGE_ROW]
    engine, store = await _engine(mk, _post(script={"type": "string", "pattern": r"^\S+$"}))
    view = await engine.begin(BONFIRE, team_turn("triage JUJ-3"))

    first = await engine.call(BONFIRE, view.turn_id, "triage.d2.0", {"X": "JUJ-3"})
    assert first.turn_id is not None and first.step is None
    ended = await engine.get(BONFIRE, first.turn_id)
    assert (ended.status, ended.pending, ended.repair) == ("repair", None, r"post: script must match ^\S+$")

    second = await engine.call(BONFIRE, view.turn_id, "triage.d2.0", {"X": "JUJ-4"})
    assert second.turn_id is not None and second.step is not None and second.step.tool == "take"
    ended = await engine.report(BONFIRE, second.turn_id, second.step.step_id, "committed", value="taken")
    assert (ended.status, ended.pending, ended.repair) == ("repair", None, r"post: script must match ^\S+$")
    assert [r.tool for r in await store.ledger(BONFIRE, second.turn_id)] == ["take"]
    stored = await store.get_turn(BONFIRE, second.turn_id)
    assert stored is not None and [s.tool for s in stored.issued] == ["take"]
