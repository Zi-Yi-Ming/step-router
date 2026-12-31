from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from step_router import step_code
from step_router.step_code import (
    AUTO_MODEL,
    FLASH_MODEL,
    STEP5_MODEL,
    ensure_project_session_dir,
    find_project_session,
    latest_project_session,
    list_project_sessions,
    load_session_preference,
    load_session_recovery_guard,
    native_session_dir,
    product_paths,
    record_session_preference,
    record_session_recovery_guard,
    resolve_restore_model,
    session_completed_turn,
    session_dir_for_cwd,
)

ROUTER_ENV = {"STEP5_MODEL_ID": "mock-step-5", "STEP37_FLASH_MODEL_ID": "mock-flash"}


def write_session(
    directory: Path,
    name: str,
    session_id: str,
    entries: list[dict],
    cwd: Path,
    mtime: float | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    lines = [json.dumps({"type": "session", "id": session_id, "cwd": str(cwd), "timestamp": "2026-01-01T00:00:00.000Z"})]
    previous = None
    for index, entry in enumerate(entries, start=1):
        item = dict(entry)
        item.setdefault("id", f"e{index}")
        item.setdefault("parentId", previous)
        previous = item["id"]
        lines.append(json.dumps(item))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def model_change(model_id: str, ts: str = "2026-01-01T00:00:01.000Z", provider: str = "step-router-local") -> dict:
    return {"type": "model_change", "provider": provider, "modelId": model_id, "timestamp": ts}


def assistant(model: str, stop_reason: str = "stop", **extra) -> dict:
    return {
        "type": "message",
        "timestamp": "2026-01-01T00:00:02.000Z",
        "message": {
            "role": "assistant", "provider": "step-router-local", "model": model,
            "stopReason": stop_reason, **extra,
        },
    }


def native_tool_assistant(model: str, *tool_ids: str) -> dict:
    return {
        "type": "message",
        "message": {
            "role": "assistant", "model": model, "stopReason": "toolUse",
            "content": [
                {"type": "toolCall", "id": tool_id, "name": "read", "arguments": {"path": "note.txt"}}
                for tool_id in tool_ids
            ],
        },
    }


def native_tool_result(tool_id: str, *, is_error: bool = False) -> dict:
    return {
        "type": "message",
        "message": {
            "role": "toolResult", "toolCallId": tool_id, "toolName": "read",
            "content": [{"type": "text", "text": "synthetic note"}], "isError": is_error,
        },
    }


class SessionRestoreModelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.paths = product_paths(self.root / "home")
        self.project = self.root / "project"
        self.project.mkdir()
        self.other_project = self.root / "other"
        self.other_project.mkdir()
        self.session_dir = session_dir_for_cwd(self.paths, self.project)

    def resolve(self, *, session=None, session_ref=None):
        return resolve_restore_model(
            self.paths, self.project, session=session, router_env=ROUTER_ENV, session_ref=session_ref,
        )

    def test_no_session_directory_or_files_returns_none(self):
        self.assertEqual(self.resolve().model, None)
        self.session_dir.mkdir(parents=True)
        self.assertEqual(self.resolve().model, None)

    def test_auto_session_stays_auto_even_with_upstream_response_models(self):
        for upstream in ("mock-step-5", "mock-flash"):
            with self.subTest(upstream=upstream):
                session_id = f"s-auto-{upstream}"
                write_session(self.session_dir, f"auto-{upstream}.jsonl", session_id, [
                    model_change(AUTO_MODEL), assistant(upstream),
                ], self.project)
                choice = self.resolve(session=session_id)
                self.assertEqual(choice.model, AUTO_MODEL)
                self.assertEqual(choice.source, "model_change")

    def test_explicit_session_restores_its_alias(self):
        write_session(self.session_dir, "a.jsonl", "s-step5", [
            model_change(STEP5_MODEL), assistant(STEP5_MODEL),
        ], self.project)
        self.assertEqual(self.resolve().model, STEP5_MODEL)

    def test_upstream_response_model_maps_back_to_the_alias(self):
        write_session(self.session_dir, "a.jsonl", "s-flash", [
            model_change(FLASH_MODEL), assistant("mock-flash"),
        ], self.project)
        self.assertEqual(self.resolve().model, FLASH_MODEL)

    def test_default_production_upstream_ids_map_to_aliases(self):
        write_session(self.session_dir, "a.jsonl", "s-prod", [
            model_change(FLASH_MODEL), assistant("step-3.7-flash"),
        ], self.project)
        choice = resolve_restore_model(self.paths, self.project, router_env={})
        self.assertEqual(choice.model, FLASH_MODEL)

    def test_unknown_model_reports_none_and_keeps_saved_value(self):
        write_session(self.session_dir, "a.jsonl", "s-unknown", [
            model_change("some-removed-model"), assistant("some-removed-model"),
        ], self.project)
        choice = self.resolve()
        self.assertIsNone(choice.model)
        self.assertEqual(choice.saved, "some-removed-model")
        self.assertEqual(choice.source, "none")

    def test_explicit_preference_survives_auto_base(self):
        write_session(self.session_dir, "a.jsonl", "s-auto", [
            model_change(AUTO_MODEL, ts="2026-01-01T00:00:01.000Z"), assistant("mock-flash"),
        ], self.project)
        record_session_preference(
            self.paths, self.project, "s-auto", FLASH_MODEL,
            recorded_at=1_800_000_000_000,
        )
        choice = self.resolve()
        self.assertEqual(choice.model, FLASH_MODEL)
        self.assertEqual(choice.source, "preference")

    def test_preference_auto_restores_auto_after_fixed_base(self):
        write_session(self.session_dir, "a.jsonl", "s-step5", [
            model_change(STEP5_MODEL, ts="2026-01-01T00:00:01.000Z"), assistant("mock-step-5"),
        ], self.project)
        record_session_preference(
            self.paths, self.project, "s-step5", AUTO_MODEL,
            recorded_at=1_800_000_000_000,
        )
        self.assertEqual(self.resolve().model, AUTO_MODEL)

    def test_newer_native_model_change_wins_over_older_preference(self):
        write_session(self.session_dir, "a.jsonl", "s-mixed", [
            model_change(STEP5_MODEL, ts="2026-01-01T00:00:01.000Z"),
            assistant("mock-step-5"),
            model_change(FLASH_MODEL, ts="2027-01-01T00:00:00.000Z"),
        ], self.project)
        record_session_preference(
            self.paths, self.project, "s-mixed", STEP5_MODEL,
            recorded_at=1_700_000_000_000,
        )
        self.assertEqual(self.resolve().model, FLASH_MODEL)

    def test_preference_newer_than_model_change_wins(self):
        write_session(self.session_dir, "a.jsonl", "s-override", [
            model_change(STEP5_MODEL, ts="2026-01-01T00:00:01.000Z"),
            assistant("mock-step-5"),
        ], self.project)
        record_session_preference(
            self.paths, self.project, "s-override", FLASH_MODEL,
            recorded_at=1_800_000_000_000,
        )
        self.assertEqual(self.resolve().model, FLASH_MODEL)

    def test_legacy_explicit_override_without_preference_uses_assistant_mismatch(self):
        write_session(self.session_dir, "a.jsonl", "s-legacy", [
            model_change(STEP5_MODEL), assistant("mock-step-5"), assistant("mock-flash"),
        ], self.project)
        choice = self.resolve()
        self.assertEqual(choice.model, FLASH_MODEL)
        self.assertEqual(choice.source, "assistant")

    def test_legacy_auto_session_is_not_pinned_by_upstream_assistant_model(self):
        write_session(self.session_dir, "a.jsonl", "s-legacy-auto", [
            model_change(AUTO_MODEL), assistant("mock-flash"),
        ], self.project)
        self.assertEqual(self.resolve().model, AUTO_MODEL)

    def test_failed_assistant_does_not_override_fixed_or_auto_model(self):
        cases = (
            (STEP5_MODEL, "mock-step-5", "mock-flash", STEP5_MODEL),
            (FLASH_MODEL, "mock-flash", "mock-step-5", FLASH_MODEL),
            (AUTO_MODEL, "mock-step-5", "mock-flash", AUTO_MODEL),
        )
        for index, (base, successful, failed, expected) in enumerate(cases):
            with self.subTest(base=base):
                # Keep mtimes tied: each subtest must resolve its own session.
                session_id = f"s-failed-{index}"
                write_session(self.session_dir, f"failed-{index}.jsonl", session_id, [
                    model_change(base),
                    assistant(successful, "stop"),
                    {"type": "message", "message": {"role": "user", "content": "next"}},
                    assistant(failed, "error", errorMessage="boom"),
                ], self.project, mtime=1_700_000_000)
                choice = self.resolve(session=session_id)
                self.assertEqual(choice.model, expected)
                self.assertEqual(choice.source, "model_change")

    def test_non_successful_assistant_stop_reasons_do_not_override_previous_choice(self):
        for reason in ("error", "aborted", "pending", "length", "toolUse", "mystery"):
            with self.subTest(reason=reason):
                session_id = f"s-reason-{reason}"
                write_session(self.session_dir, f"reason-{reason}.jsonl", session_id, [
                    model_change(STEP5_MODEL),
                    assistant("mock-step-5", "stop"),
                    {"type": "message", "message": {"role": "user", "content": "next"}},
                    assistant("mock-flash", reason, errorMessage="boom" if reason == "error" else None),
                ], self.project)
                self.assertEqual(self.resolve(session=session_id).model, STEP5_MODEL)

    def test_existing_preference_survives_later_failed_override(self):
        write_session(self.session_dir, "a.jsonl", "s-preference-failure", [
            model_change(AUTO_MODEL), assistant("mock-step-5", "stop"),
            {"type": "message", "message": {"role": "user", "content": "next"}},
            assistant("mock-flash", "error", errorMessage="boom"),
        ], self.project)
        record_session_preference(
            self.paths, self.project, "s-preference-failure", STEP5_MODEL,
            recorded_at=1_800_000_000_000,
        )
        self.assertEqual(self.resolve().model, STEP5_MODEL)

    def test_historical_fixed_model_without_preference_ignores_failed_override(self):
        write_session(self.session_dir, "a.jsonl", "s-historical-failure", [
            model_change(FLASH_MODEL), assistant("mock-flash", "stop"),
            {"type": "message", "message": {"role": "user", "content": "next"}},
            assistant("mock-step-5", "error", errorMessage="boom"),
        ], self.project)
        self.assertEqual(self.resolve().model, FLASH_MODEL)

    def test_latest_valid_model_change_wins_over_older_successful_assistant(self):
        write_session(self.session_dir, "a.jsonl", "s-new-change", [
            model_change(STEP5_MODEL), assistant("mock-flash", "stop"),
            model_change(FLASH_MODEL, ts="2027-01-01T00:00:00.000Z"),
        ], self.project)
        self.assertEqual(self.resolve().model, FLASH_MODEL)

    def test_failed_assistant_on_abandoned_branch_does_not_affect_leaf(self):
        write_session(self.session_dir, "branch.jsonl", "s-branch-failure", [
            {"type": "model_change", "id": "e1", "parentId": None, "provider": "step-router-local",
             "modelId": STEP5_MODEL, "timestamp": "2026-01-01T00:00:01.000Z"},
            {"type": "message", "id": "e2", "parentId": "e1", "timestamp": "2026-01-01T00:00:02.000Z",
             "message": {"role": "assistant", "provider": "step-router-local", "model": "mock-step-5",
                         "stopReason": "stop"}},
            {"type": "message", "id": "e3", "parentId": "e1", "timestamp": "2026-01-01T00:00:03.000Z",
             "message": {"role": "assistant", "provider": "step-router-local", "model": "mock-flash",
                         "stopReason": "error", "errorMessage": "abandoned"}},
            {"type": "model_change", "id": "e4", "parentId": "e2", "provider": "step-router-local",
             "modelId": STEP5_MODEL, "timestamp": "2026-01-01T00:00:04.000Z"},
        ], self.project)
        self.assertEqual(self.resolve().model, STEP5_MODEL)

    def test_foreign_provider_model_change_is_ignored(self):
        write_session(self.session_dir, "a.jsonl", "s-foreign", [
            model_change("gpt-4o", provider="other-provider"), assistant("gpt-4o"),
        ], self.project)
        choice = self.resolve()
        self.assertIsNone(choice.model)
        self.assertEqual(choice.source, "none")

    def test_most_recent_session_is_selected_by_mtime_with_deterministic_tie_break(self):
        older = write_session(self.session_dir, "older.jsonl", "s-old", [model_change(STEP5_MODEL)], self.project)
        newer = write_session(self.session_dir, "newer.jsonl", "s-new", [model_change(FLASH_MODEL)], self.project)
        os.utime(older, (1_700_000_000, 1_700_000_000))
        os.utime(newer, (1_700_000_100, 1_700_000_100))
        self.assertEqual(self.resolve().model, FLASH_MODEL)
        os.utime(older, (1_700_000_200, 1_700_000_200))
        self.assertEqual(self.resolve().model, STEP5_MODEL)
        # Equal mtimes resolve deterministically by name.
        os.utime(older, (1_700_000_300, 1_700_000_300))
        os.utime(newer, (1_700_000_300, 1_700_000_300))
        self.assertEqual(self.resolve().model, FLASH_MODEL)  # "newer.jsonl" < "older.jsonl"

    def test_session_id_lookup_supports_exact_prefix_and_reports_ambiguity(self):
        write_session(self.session_dir, "a.jsonl", "11111111-aaaa", [model_change(STEP5_MODEL)], self.project)
        write_session(self.session_dir, "b.jsonl", "22222222-bbbb", [model_change(FLASH_MODEL)], self.project)
        write_session(self.session_dir, "c.jsonl", "22222222-cccc", [model_change(STEP5_MODEL)], self.project)
        self.assertEqual(self.resolve(session="22222222-bbbb").model, FLASH_MODEL)
        self.assertEqual(self.resolve(session="1111").model, STEP5_MODEL)
        match, ambiguous = find_project_session(self.paths, self.project, "22222222-b")
        self.assertIsNotNone(match)
        self.assertEqual(ambiguous, [])
        match, ambiguous = find_project_session(self.paths, self.project, "2222")
        self.assertIsNone(match)
        self.assertEqual(sorted(ref.session_id for ref in ambiguous), ["22222222-bbbb", "22222222-cccc"])
        self.assertIsNone(self.resolve(session="3333").model)

    def test_sessions_with_mismatched_or_missing_header_cwd_are_ignored(self):
        write_session(self.session_dir, "other.jsonl", "s-other", [model_change(FLASH_MODEL)], self.other_project)
        write_session(self.session_dir, "empty-cwd.jsonl", "s-empty", [model_change(FLASH_MODEL)], self.project)
        path = self.session_dir / "empty-cwd.jsonl"
        header = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
        header["cwd"] = ""
        path.write_text(json.dumps(header) + "\n" + json.dumps(model_change(FLASH_MODEL)) + "\n", encoding="utf-8")
        self.assertEqual(list_project_sessions(self.paths, self.project), [])
        self.assertIsNone(latest_project_session(self.paths, self.project))
        self.assertIsNone(self.resolve().model)

    def test_leaf_path_ignores_abandoned_branches(self):
        write_session(self.session_dir, "branch.jsonl", "s-branch", [
            {"type": "model_change", "id": "e1", "parentId": None, "provider": "step-router-local",
             "modelId": STEP5_MODEL, "timestamp": "2026-01-01T00:00:01.000Z"},
            {"type": "message", "id": "e2", "parentId": "e1", "timestamp": "2026-01-01T00:00:02.000Z",
             "message": {"role": "assistant", "provider": "step-router-local", "model": "mock-step-5", "stopReason": "stop"}},
            {"type": "model_change", "id": "e3", "parentId": "e1", "provider": "step-router-local",
             "modelId": FLASH_MODEL, "timestamp": "2026-01-01T00:00:03.000Z"},
            {"type": "model_change", "id": "e4", "parentId": "e2", "provider": "step-router-local",
             "modelId": STEP5_MODEL, "timestamp": "2026-01-01T00:00:04.000Z"},
        ], self.project)
        self.assertEqual(self.resolve().model, STEP5_MODEL)

    def test_corrupt_session_lines_are_ignored(self):
        self.session_dir.mkdir(parents=True)
        path = self.session_dir / "broken.jsonl"
        path.write_text(
            json.dumps({"type": "session", "id": "s-broken", "cwd": str(self.project)}) + "\n"
            + "not json\n"
            + json.dumps(model_change(FLASH_MODEL)) + "\n"
            + "{broken\n",
            encoding="utf-8",
        )
        self.assertEqual(self.resolve().model, FLASH_MODEL)

    def test_empty_or_headerless_files_are_ignored(self):
        self.session_dir.mkdir(parents=True)
        (self.session_dir / "empty.jsonl").write_text("", encoding="utf-8")
        (self.session_dir / "noheader.jsonl").write_text(json.dumps(model_change(FLASH_MODEL)) + "\n", encoding="utf-8")
        self.assertIsNone(self.resolve().model)

    def test_projects_are_isolated_even_when_legacy_encoding_collides(self):
        # D:\...\foo-bar and D:\...\foo\bar collide under Step Code's native encoding.
        parent = self.root / "collide"
        project_dash = parent / "foo-bar"
        project_nested = parent / "foo" / "bar"
        project_dash.mkdir(parents=True)
        project_nested.mkdir(parents=True)
        self.assertEqual(
            native_session_dir(self.paths, project_dash).name,
            native_session_dir(self.paths, project_nested).name,
        )
        dir_dash = ensure_project_session_dir(self.paths, project_dash)
        dir_nested = ensure_project_session_dir(self.paths, project_nested)
        self.assertNotEqual(dir_dash, dir_nested)
        write_session(dir_dash, "a.jsonl", "s-a", [model_change(STEP5_MODEL), assistant("mock-step-5")], project_dash)
        write_session(dir_nested, "b.jsonl", "s-b", [model_change(FLASH_MODEL), assistant("mock-flash")], project_nested)
        self.assertEqual(resolve_restore_model(self.paths, project_dash, router_env=ROUTER_ENV).model, STEP5_MODEL)
        self.assertEqual(resolve_restore_model(self.paths, project_nested, router_env=ROUTER_ENV).model, FLASH_MODEL)

    def test_legacy_session_migration_copies_only_matching_project_sessions(self):
        legacy = native_session_dir(self.paths, self.project)
        write_session(legacy, "match.jsonl", "s-match", [model_change(FLASH_MODEL)], self.project)
        write_session(legacy, "foreign.jsonl", "s-foreign", [model_change(STEP5_MODEL)], self.other_project)
        target = ensure_project_session_dir(self.paths, self.project)
        self.assertTrue((target / "match.jsonl").exists())
        self.assertFalse((target / "foreign.jsonl").exists())
        self.assertTrue((legacy / "match.jsonl").exists())  # source is never modified or deleted
        self.assertTrue((legacy / "foreign.jsonl").exists())
        # Idempotent and does not overwrite an existing target session.
        (target / "match.jsonl").write_text("kept", encoding="utf-8")
        ensure_project_session_dir(self.paths, self.project)
        self.assertEqual((target / "match.jsonl").read_text(encoding="utf-8"), "kept")

    def test_legacy_session_migration_is_one_time_after_target_deletion(self):
        legacy = native_session_dir(self.paths, self.project)
        write_session(legacy, "match.jsonl", "s-match", [model_change(FLASH_MODEL)], self.project)
        target = ensure_project_session_dir(self.paths, self.project)
        imported = target / "match.jsonl"
        self.assertTrue(imported.exists())
        imported.unlink()
        ensure_project_session_dir(self.paths, self.project)
        self.assertFalse(imported.exists())
        self.assertTrue((legacy / "match.jsonl").exists())

    def test_session_directory_is_stable_across_path_spellings(self):
        with_spaces = self.root / "项目 with space"
        with_spaces.mkdir()
        self.assertEqual(session_dir_for_cwd(self.paths, with_spaces), session_dir_for_cwd(self.paths, Path(str(with_spaces))))
        self.assertNotEqual(session_dir_for_cwd(self.paths, with_spaces), self.paths.sessions_dir)
        self.assertTrue(session_dir_for_cwd(self.paths, with_spaces).name.startswith("p-"))
        self.assertNotIn(":", session_dir_for_cwd(self.paths, with_spaces).name)

    def test_preference_store_is_bounded_and_tolerates_corruption(self):
        self.paths.runtime_root.mkdir(parents=True, exist_ok=True)
        self.paths.session_models_path.write_text("{broken", encoding="utf-8")
        self.assertIsNone(load_session_preference(self.paths, self.project, "s1"))
        for index in range(105):
            record_session_preference(
                self.paths, self.project, f"s-{index}", FLASH_MODEL, recorded_at=1_800_000_000_000 + index,
            )
        document = json.loads(self.paths.session_models_path.read_text(encoding="utf-8"))
        project = document["projects"][step_code.project_key(self.paths, self.project)]
        self.assertEqual(len(project), 100)
        self.assertIn("s-104", project)
        self.assertNotIn("s-0", project)
        leftovers = [p.name for p in self.paths.runtime_root.iterdir() if p.name.endswith(".tmp")]
        self.assertEqual(leftovers, [])

    def test_recovery_guard_store_is_bounded_and_contains_only_recovery_metadata(self):
        for index in range(105):
            record_session_recovery_guard(
                self.paths, self.project, f"s-{index}", model_change_id=f"m-{index}",
                requested_model=AUTO_MODEL, recorded_at=1_800_000_000_000 + index,
            )
        document = json.loads(self.paths.session_models_path.read_text(encoding="utf-8"))
        guards = document["recoveryGuards"][step_code.project_key(self.paths, self.project)]
        self.assertEqual(len(guards), 100)
        self.assertIn("s-104", guards)
        self.assertNotIn("s-0", guards)
        self.assertEqual(
            set(guards["s-104"]),
            {"modelChangeId", "previousResolvedModel", "requestedModel", "recordedAt"},
        )

    def test_recovery_guard_is_project_and_session_scoped_and_new_change_supersedes_it(self):
        target = write_session(
            self.session_dir, "target.jsonl", "s-target",
            [model_change(STEP5_MODEL), assistant("mock-step-5")], self.project,
        )
        other_entries = [model_change(STEP5_MODEL), assistant("mock-step-5"), assistant("mock-flash")]
        write_session(self.session_dir, "other.jsonl", "s-other", other_entries, self.project)
        other_dir = session_dir_for_cwd(self.paths, self.other_project)
        write_session(other_dir, "target.jsonl", "s-target", other_entries, self.other_project)
        record_session_recovery_guard(
            self.paths, self.project, "s-target", model_change_id="e1",
            previous_resolved_model=STEP5_MODEL, requested_model=AUTO_MODEL,
            recorded_at=1_800_000_000_000,
        )
        self.assertEqual(self.resolve(session="s-target").model, STEP5_MODEL)
        self.assertEqual(self.resolve(session="s-other").model, FLASH_MODEL)
        self.assertEqual(
            resolve_restore_model(self.paths, self.other_project, router_env=ROUTER_ENV).model,
            FLASH_MODEL,
        )
        with target.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "type": "model_change", "id": "e4", "parentId": "e3",
                "provider": "step-router-local", "modelId": FLASH_MODEL,
                "timestamp": "2027-01-01T00:00:00.000Z",
            }) + "\n")
        self.assertEqual(self.resolve(session="s-target").model, FLASH_MODEL)

    def test_successful_preference_clears_only_its_matching_recovery_guard(self):
        record_session_recovery_guard(
            self.paths, self.project, "s1", model_change_id="e1",
            requested_model=FLASH_MODEL, recorded_at=100,
        )
        record_session_preference(
            self.paths, self.project, "s1", FLASH_MODEL,
            recorded_at=200, recovery_recorded_at=100,
        )
        self.assertIsNone(load_session_recovery_guard(self.paths, self.project, "s1"))
        record_session_recovery_guard(
            self.paths, self.project, "s1", model_change_id="e1",
            requested_model=AUTO_MODEL, recorded_at=300,
        )
        record_session_preference(
            self.paths, self.project, "s1", STEP5_MODEL,
            recorded_at=400, recovery_recorded_at=100,
        )
        guard = load_session_recovery_guard(self.paths, self.project, "s1")
        self.assertEqual(guard.model_change_id, "e1")
        self.assertEqual(guard.requested_model, AUTO_MODEL)
        self.assertIsNone(guard.previous_resolved_model)
        self.assertTrue(guard.has_previous_resolved_model)

    def test_old_recovery_guard_without_previous_model_uses_conservative_native_choice(self):
        write_session(
            self.session_dir, "old-guard.jsonl", "s-old-guard",
            [model_change(STEP5_MODEL), assistant("mock-step-5"), assistant("mock-flash")],
            self.project,
        )
        self.paths.runtime_root.mkdir(parents=True, exist_ok=True)
        self.paths.session_models_path.write_text(json.dumps({
            "version": 1,
            "projects": {},
            "recoveryGuards": {
                step_code.project_key(self.paths, self.project): {
                    "s-old-guard": {
                        "modelChangeId": "e1",
                        "requestedModel": AUTO_MODEL,
                        "recordedAt": 1_800_000_000_000,
                    },
                },
            },
        }), encoding="utf-8")
        guard = load_session_recovery_guard(self.paths, self.project, "s-old-guard")
        self.assertIsNotNone(guard)
        self.assertFalse(guard.has_previous_resolved_model)
        choice = self.resolve(session="s-old-guard")
        self.assertEqual(choice.model, STEP5_MODEL)
        self.assertEqual(choice.source, "model_change")

    def test_session_completed_turn_detects_only_successful_assistant_messages(self):
        self.session_dir.mkdir(parents=True)
        path = self.session_dir / "turn.jsonl"
        header = json.dumps({"type": "session", "id": "s-turn", "cwd": str(self.project)}) + "\n"
        path.write_text(header, encoding="utf-8")
        start = path.stat().st_size
        self.assertFalse(session_completed_turn(path, start))
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"type": "message", "message": {"role": "user", "content": "hi"}}) + "\n")
        self.assertFalse(session_completed_turn(path, start))
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(assistant("mock-step-5", "error", errorMessage="boom")) + "\n")
        self.assertFalse(session_completed_turn(path, start))
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(assistant("mock-step-5", "aborted")) + "\n")
        self.assertFalse(session_completed_turn(path, start))
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(assistant("mock-step-5", "toolUse")) + "\n")
        self.assertFalse(session_completed_turn(path, start))
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "type": "message",
                "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1"}]},
            }) + "\n")
            handle.write(json.dumps(assistant("mock-step-5", "stop")) + "\n")
        self.assertFalse(session_completed_turn(path, start))

    def test_session_completed_turn_accepts_tool_loop_with_final_reply(self):
        self.session_dir.mkdir(parents=True, exist_ok=True)
        path = self.session_dir / "tool-success.jsonl"
        path.write_text(json.dumps({"type": "session", "id": "s-tool", "cwd": str(self.project)}) + "\n",
                        encoding="utf-8")
        start = path.stat().st_size
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(assistant("mock-step-5", "toolUse")) + "\n")
            handle.write(json.dumps({
                "type": "message",
                "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1"}]},
            }) + "\n")
            handle.write(json.dumps(assistant("mock-step-5", "stop")) + "\n")
        self.assertTrue(session_completed_turn(path, start))

    def test_session_completed_turn_accepts_native_tool_result_loop(self):
        self.session_dir.mkdir(parents=True, exist_ok=True)
        path = self.session_dir / "native-tool.jsonl"
        path.write_text(json.dumps({"type": "session", "id": "s-native", "cwd": str(self.project)}) + "\n",
                        encoding="utf-8")
        start = path.stat().st_size
        with path.open("a", encoding="utf-8") as handle:
            for entry in (
                {"type": "message", "message": {"role": "user", "content": "read note.txt"}},
                native_tool_assistant("mock-flash", "call_1"),
                native_tool_result("call_1"),
                assistant("mock-flash", "stop"),
            ):
                handle.write(json.dumps(entry) + "\n")
        self.assertTrue(session_completed_turn(path, start))

    def test_session_completed_turn_native_tool_error_can_finish_successfully(self):
        self.session_dir.mkdir(parents=True, exist_ok=True)
        path = self.session_dir / "native-tool-error.jsonl"
        path.write_text(json.dumps({"type": "session", "id": "s-native-error", "cwd": str(self.project)}) + "\n",
                        encoding="utf-8")
        start = path.stat().st_size
        with path.open("a", encoding="utf-8") as handle:
            for entry in (
                native_tool_assistant("mock-flash", "call_1"),
                native_tool_result("call_1", is_error=True),
                assistant("mock-flash", "stop"),
            ):
                handle.write(json.dumps(entry) + "\n")
        self.assertTrue(session_completed_turn(path, start))

    def test_session_completed_turn_matches_parallel_native_tool_ids(self):
        self.session_dir.mkdir(parents=True, exist_ok=True)
        path = self.session_dir / "native-parallel.jsonl"
        path.write_text(json.dumps({"type": "session", "id": "s-parallel", "cwd": str(self.project)}) + "\n",
                        encoding="utf-8")
        start = path.stat().st_size
        with path.open("a", encoding="utf-8") as handle:
            for entry in (
                native_tool_assistant("mock-flash", "call_1", "call_2"),
                native_tool_result("call_2"),
                native_tool_result("call_1"),
                assistant("mock-flash", "stop"),
            ):
                handle.write(json.dumps(entry) + "\n")
        self.assertTrue(session_completed_turn(path, start))

    def test_session_completed_turn_rejects_missing_or_mismatched_native_tool_results(self):
        cases = {
            "missing-one": [
                native_tool_assistant("mock-flash", "call_1", "call_2"),
                native_tool_result("call_1"),
                assistant("mock-flash", "stop"),
            ],
            "wrong-id": [
                native_tool_assistant("mock-flash", "call_1"),
                native_tool_result("call_other"),
                assistant("mock-flash", "stop"),
            ],
            "no-final": [
                native_tool_assistant("mock-flash", "call_1"),
                native_tool_result("call_1"),
            ],
            "tool-only": [native_tool_assistant("mock-flash", "call_1")],
            "aborted": [
                native_tool_assistant("mock-flash", "call_1"),
                native_tool_result("call_1"),
                assistant("mock-flash", "aborted"),
            ],
            "model-error": [
                native_tool_assistant("mock-flash", "call_1"),
                native_tool_result("call_1"),
                assistant("mock-flash", "error", errorMessage="boom"),
            ],
        }
        for name, entries in cases.items():
            with self.subTest(case=name):
                self.session_dir.mkdir(parents=True, exist_ok=True)
                path = self.session_dir / f"native-{name}.jsonl"
                path.write_text(json.dumps({"type": "session", "id": f"s-{name}", "cwd": str(self.project)}) + "\n",
                                encoding="utf-8")
                start = path.stat().st_size
                with path.open("a", encoding="utf-8") as handle:
                    for entry in entries:
                        handle.write(json.dumps(entry) + "\n")
                self.assertFalse(session_completed_turn(path, start))

    def test_session_completed_turn_accepts_multiple_native_tool_rounds(self):
        self.session_dir.mkdir(parents=True, exist_ok=True)
        path = self.session_dir / "native-multi-round.jsonl"
        path.write_text(json.dumps({"type": "session", "id": "s-multi-round", "cwd": str(self.project)}) + "\n",
                        encoding="utf-8")
        start = path.stat().st_size
        with path.open("a", encoding="utf-8") as handle:
            for entry in (
                native_tool_assistant("mock-flash", "call_1"),
                native_tool_result("call_1"),
                native_tool_assistant("mock-flash", "call_2"),
                native_tool_result("call_2", is_error=True),
                assistant("mock-flash", "stop"),
            ):
                handle.write(json.dumps(entry) + "\n")
        self.assertTrue(session_completed_turn(path, start))

    def test_session_completed_turn_rejects_incomplete_unknown_truncated_and_failed_turns(self):
        cases = {
            "tool-only": [assistant("mock-step-5", "toolUse")],
            "unknown": [assistant("mock-step-5", "mystery")],
            "truncated": [assistant("mock-step-5", "length")],
            "failed": [assistant("mock-step-5", "error", errorMessage="boom")],
            "cancelled": [assistant("mock-step-5", "aborted")],
            "success-then-open-turn": [
                assistant("mock-step-5", "stop"),
                {"type": "message", "message": {"role": "user", "content": "next"}},
            ],
            "success-then-failure": [
                assistant("mock-step-5", "stop"),
                assistant("mock-step-5", "error", errorMessage="later"),
            ],
        }
        for name, entries in cases.items():
            with self.subTest(case=name):
                self.session_dir.mkdir(parents=True, exist_ok=True)
                path = self.session_dir / f"{name}.jsonl"
                header = json.dumps({"type": "session", "id": f"s-{name}", "cwd": str(self.project)}) + "\n"
                path.write_text(header, encoding="utf-8")
                start = path.stat().st_size
                with path.open("a", encoding="utf-8") as handle:
                    for entry in entries:
                        handle.write(json.dumps(entry) + "\n")
                self.assertFalse(session_completed_turn(path, start))

    def test_session_completed_turn_accepts_multiple_completed_turns(self):
        self.session_dir.mkdir(parents=True, exist_ok=True)
        path = self.session_dir / "multi.jsonl"
        path.write_text(json.dumps({"type": "session", "id": "s-multi", "cwd": str(self.project)}) + "\n",
                        encoding="utf-8")
        start = path.stat().st_size
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"type": "message", "message": {"role": "user", "content": "one"}}) + "\n")
            handle.write(json.dumps(assistant("mock-step-5", "stop")) + "\n")
            handle.write(json.dumps({"type": "message", "message": {"role": "user", "content": "two"}}) + "\n")
            handle.write(json.dumps(assistant("mock-step-5", "stop")) + "\n")
        self.assertTrue(session_completed_turn(path, start))

    def test_session_completed_turn_rejects_truncated_json_and_empty_append(self):
        self.session_dir.mkdir(parents=True, exist_ok=True)
        path = self.session_dir / "truncated.jsonl"
        path.write_text(json.dumps({"type": "session", "id": "s-truncated", "cwd": str(self.project)}) + "\n",
                        encoding="utf-8")
        start = path.stat().st_size
        self.assertFalse(session_completed_turn(path, start))
        with path.open("a", encoding="utf-8") as handle:
            handle.write('{"type":"message","message":')
        self.assertFalse(session_completed_turn(path, start))


if __name__ == "__main__":
    unittest.main()
