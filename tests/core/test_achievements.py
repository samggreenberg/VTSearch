"""Tests for the Achievement system.

Covers:
- record_* helpers (vote, dataset load, detector import, find)
- counter → tier index mapping
- pending_announcements computation (notification dot)
- pending_toasts computation (one-time unlock toast)
- acknowledge / mark_toasted tracking (independent watermarks)
- importer exclusion for datasets_loaded
- /api/achievements and /api/achievements/<id>/{acknowledge,mark-toasted} routes
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

from vtsearch import achievements, achievements_catalog
from vtsearch import settings as settings_mod


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _by_id(state: dict, category: str) -> dict:
    for a in state["achievements"]:
        if a["id"] == category:
            return a
    raise KeyError(category)


def _pending_for(state: dict, category: str) -> list[dict]:
    return [p for p in state["pending_announcements"] if p["id"] == category]


def _toasts_for(state: dict, category: str) -> list[dict]:
    return [p for p in state["pending_toasts"] if p["id"] == category]


# ---------------------------------------------------------------------------
# Empty / defaults
# ---------------------------------------------------------------------------


class TestEmptyState:
    def test_empty_state_when_no_history(self):
        state = achievements.get_full_state()
        assert state["tier_names"] == ["Bronze", "Silver", "Gold", "Platinum"]
        assert state["pending_announcements"] == []
        assert state["pending_toasts"] == []
        assert len(state["achievements"]) == 10
        for a in state["achievements"]:
            assert a["counter"] == 0
            assert a["tier_idx"] == -1
            assert a["next_threshold"] == a["tiers"][0]
        # docs field is always present, with read=False for every doc.
        assert {d["id"] for d in state["docs"]} == {
            "readme",
            "user_guide",
            "cli",
            "api",
        }
        assert all(d["read"] is False for d in state["docs"])
        # media_types / hours breakdowns are present and all-unticked.
        assert [m["id"] for m in state["media_types"]] == [
            "audio",
            "image",
            "text",
            "video",
            "document",
        ]
        assert all(m["seen"] is False for m in state["media_types"])
        assert [h["hour"] for h in state["hours"]] == list(range(24))
        assert all(h["seen"] is False for h in state["hours"])

    def test_known_categories_present(self):
        ids = {a["id"] for a in achievements.get_full_state()["achievements"]}
        assert ids == {
            "datasets_loaded",
            "votes_cast",
            "detectors_trained",
            "detectors_imported",
            "find_media",
            "days_active",
            "media_types_touched",
            "vote_streak",
            "hours_voted",
            "docs_read",
        }


# ---------------------------------------------------------------------------
# record_vote
# ---------------------------------------------------------------------------


class TestRecordVote:
    def test_vote_increments_votes_cast(self):
        for _ in range(3):
            achievements.record_vote("det-1")
        state = achievements.get_full_state()
        votes = _by_id(state, "votes_cast")
        assert votes["counter"] == 3
        assert votes["tier_idx"] == -1  # 3 < 100

    def test_first_vote_credits_detector_trained(self):
        achievements.record_vote("det-1")
        state = achievements.get_full_state()
        assert _by_id(state, "detectors_trained")["counter"] == 1

    def test_subsequent_votes_same_detector_dont_double_count(self):
        for _ in range(5):
            achievements.record_vote("det-1")
        state = achievements.get_full_state()
        assert _by_id(state, "detectors_trained")["counter"] == 1
        assert _by_id(state, "votes_cast")["counter"] == 5

    def test_distinct_detectors_each_count_once(self):
        for did in ("a", "b", "c"):
            for _ in range(2):
                achievements.record_vote(did)
        state = achievements.get_full_state()
        assert _by_id(state, "detectors_trained")["counter"] == 3
        assert _by_id(state, "votes_cast")["counter"] == 6

    def test_empty_detector_id_does_not_credit(self):
        achievements.record_vote("")
        state = achievements.get_full_state()
        assert _by_id(state, "votes_cast")["counter"] == 1
        assert _by_id(state, "detectors_trained")["counter"] == 0


# ---------------------------------------------------------------------------
# record_dataset_load
# ---------------------------------------------------------------------------


class TestRecordDatasetLoad:
    def test_real_importer_counts(self):
        achievements.record_dataset_load("server_folder")
        state = achievements.get_full_state()
        ds = _by_id(state, "datasets_loaded")
        assert ds["counter"] == 1
        assert ds["tier_idx"] == 0  # Bronze threshold is 1

    def test_demo_does_not_count(self):
        achievements.record_dataset_load("demo")
        assert _by_id(achievements.get_full_state(), "datasets_loaded")["counter"] == 0

    def test_synthetic_does_not_count(self):
        achievements.record_dataset_load("synthetic")
        assert _by_id(achievements.get_full_state(), "datasets_loaded")["counter"] == 0

    def test_mixed_runs(self):
        for name in ["server_folder", "demo", "pickle", "synthetic", "http_archive", "server_files"]:
            achievements.record_dataset_load(name)
        # server_folder + pickle + http_archive + server_files = 4
        assert _by_id(achievements.get_full_state(), "datasets_loaded")["counter"] == 4


# ---------------------------------------------------------------------------
# record_detector_import / record_find
# ---------------------------------------------------------------------------


class TestImportAndFind:
    def test_import_dedupes_by_detector_id(self):
        for _ in range(3):
            achievements.record_detector_import("det-X")
        assert _by_id(achievements.get_full_state(), "detectors_imported")["counter"] == 1

    def test_import_distinct_detectors_count_separately(self):
        for did in ("a", "b", "c"):
            achievements.record_detector_import(did)
        assert _by_id(achievements.get_full_state(), "detectors_imported")["counter"] == 3

    def test_import_empty_id_is_noop(self):
        achievements.record_detector_import("")
        assert _by_id(achievements.get_full_state(), "detectors_imported")["counter"] == 0

    def test_find_accumulates(self):
        achievements.record_find(50)
        achievements.record_find(150)
        assert _by_id(achievements.get_full_state(), "find_media")["counter"] == 200

    def test_find_zero_or_negative_is_noop(self):
        achievements.record_find(0)
        achievements.record_find(-5)
        assert _by_id(achievements.get_full_state(), "find_media")["counter"] == 0


# ---------------------------------------------------------------------------
# Vote-driven achievements: days_active / hours_voted / media_types / streak
# ---------------------------------------------------------------------------


def _ts(year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: int = 0) -> float:
    """Build a UTC unix timestamp without pulling in test-only dependencies."""
    from datetime import datetime, timezone

    return datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc).timestamp()


class TestDaysActive:
    def test_first_vote_credits_first_day(self):
        achievements.record_vote("det", "audio", now=_ts(2026, 5, 13, 12))
        assert _by_id(achievements.get_full_state(), "days_active")["counter"] == 1

    def test_same_day_does_not_double_count(self):
        achievements.record_vote("det", "audio", now=_ts(2026, 5, 13, 8))
        achievements.record_vote("det", "audio", now=_ts(2026, 5, 13, 23, 59, 59))
        assert _by_id(achievements.get_full_state(), "days_active")["counter"] == 1

    def test_different_days_each_count_once(self):
        for day in (10, 11, 12):
            achievements.record_vote("det", "audio", now=_ts(2026, 5, day, 9))
        assert _by_id(achievements.get_full_state(), "days_active")["counter"] == 3

    def test_bronze_threshold_at_two_days(self):
        achievements.record_vote("det", "audio", now=_ts(2026, 5, 10))
        achievements.record_vote("det", "audio", now=_ts(2026, 5, 11))
        day_state = _by_id(achievements.get_full_state(), "days_active")
        assert day_state["tier_idx"] == 0
        assert day_state["next_threshold"] == 20


class TestMediaTypesTouched:
    def test_each_distinct_type_counts_once(self):
        for mt in ("audio", "image", "text", "audio"):
            achievements.record_vote("det", mt)
        assert _by_id(achievements.get_full_state(), "media_types_touched")["counter"] == 3

    def test_empty_media_type_does_not_credit(self):
        achievements.record_vote("det", "")
        assert _by_id(achievements.get_full_state(), "media_types_touched")["counter"] == 0

    def test_bronze_at_two_types(self):
        achievements.record_vote("det", "audio")
        achievements.record_vote("det", "image")
        mt_state = _by_id(achievements.get_full_state(), "media_types_touched")
        assert mt_state["tier_idx"] == 0
        assert mt_state["next_threshold"] == 3

    def test_platinum_at_all_five_types(self):
        for mt in ("audio", "image", "text", "video", "document"):
            achievements.record_vote("det", mt)
        mt_state = _by_id(achievements.get_full_state(), "media_types_touched")
        assert mt_state["counter"] == 5
        assert mt_state["tier_idx"] == 3  # Platinum
        assert mt_state["next_threshold"] is None

    def test_media_types_breakdown_marks_seen(self):
        achievements.record_vote("det", "audio")
        achievements.record_vote("det", "video")
        seen = {m["id"]: m["seen"] for m in achievements.get_full_state()["media_types"]}
        assert seen == {
            "audio": True,
            "image": False,
            "text": False,
            "video": True,
            "document": False,
        }


class TestHoursVoted:
    def test_first_vote_credits_one_hour(self):
        achievements.record_vote("det", "audio", now=_ts(2026, 5, 13, 14, 30))
        assert _by_id(achievements.get_full_state(), "hours_voted")["counter"] == 1

    def test_same_hour_across_days_dedupes(self):
        achievements.record_vote("det", "audio", now=_ts(2026, 5, 13, 14, 0))
        achievements.record_vote("det", "audio", now=_ts(2026, 5, 14, 14, 59))
        assert _by_id(achievements.get_full_state(), "hours_voted")["counter"] == 1

    def test_distinct_hours_count(self):
        for hour in (0, 5, 10, 15, 20):
            achievements.record_vote("det", "audio", now=_ts(2026, 5, 13, hour))
        assert _by_id(achievements.get_full_state(), "hours_voted")["counter"] == 5

    def test_around_the_clock_platinum_at_24_hours(self):
        for hour in range(24):
            achievements.record_vote("det", "audio", now=_ts(2026, 5, 13, hour))
        hv = _by_id(achievements.get_full_state(), "hours_voted")
        assert hv["counter"] == 24
        assert hv["tier_idx"] == 3  # Platinum at 24
        assert hv["next_threshold"] is None

    def test_hours_breakdown_marks_seen(self):
        for hour in (0, 9, 23):
            achievements.record_vote("det", "audio", now=_ts(2026, 5, 13, hour))
        hours = achievements.get_full_state()["hours"]
        assert [h["hour"] for h in hours] == list(range(24))
        seen_hours = {h["hour"] for h in hours if h["seen"]}
        assert seen_hours == {0, 9, 23}


class TestLocalTimezoneBucketing:
    """days_active / hours_voted bucket by the voter's local wall clock.

    ``tz_offset_minutes`` follows the JS ``getTimezoneOffset`` convention
    (UTC minus local, in minutes): positive west of UTC, negative east.
    """

    def test_hour_shifts_into_local_time_east(self):
        # 02:00 UTC at UTC+2 (offset -120) is 04:00 local.
        achievements.record_vote("det", "audio", now=_ts(2026, 5, 13, 2), tz_offset_minutes=-120)
        hours = achievements.get_full_state()["hours"]
        assert {h["hour"] for h in hours if h["seen"]} == {4}

    def test_hour_shifts_into_local_time_west(self):
        # 02:00 UTC at UTC-3 (offset 180) is 23:00 local on the prior day.
        achievements.record_vote("det", "audio", now=_ts(2026, 5, 13, 2), tz_offset_minutes=180)
        state = achievements.get_full_state()
        assert {h["hour"] for h in state["hours"] if h["seen"]} == {23}

    def test_day_rolls_back_across_local_midnight(self):
        # 02:00 UTC on the 13th at UTC-3 lands on the 12th locally, while
        # 12:00 UTC the same day is still the 13th locally — two distinct
        # local days even though they share a UTC date.
        achievements.record_vote("det", "audio", now=_ts(2026, 5, 13, 2), tz_offset_minutes=180)
        achievements.record_vote("det", "audio", now=_ts(2026, 5, 13, 12), tz_offset_minutes=180)
        assert _by_id(achievements.get_full_state(), "days_active")["counter"] == 2

    def test_offset_defaults_to_utc_without_request(self):
        # No tz_offset_minutes and no request context → UTC bucketing.
        achievements.record_vote("det", "audio", now=_ts(2026, 5, 13, 2))
        hours = achievements.get_full_state()["hours"]
        assert {h["hour"] for h in hours if h["seen"]} == {2}


class TestVoteStreak:
    def test_single_vote_streak_is_one(self):
        achievements.record_vote("det", "audio", now=_ts(2026, 5, 13, 12))
        assert _by_id(achievements.get_full_state(), "vote_streak")["counter"] == 1

    def test_gap_within_10min_extends_streak(self):
        base = _ts(2026, 5, 13, 12, 0, 0)
        achievements.record_vote("det", "audio", now=base)
        achievements.record_vote("det", "audio", now=base + 60)  # 1 min
        achievements.record_vote("det", "audio", now=base + 120)  # 2 min
        assert _by_id(achievements.get_full_state(), "vote_streak")["counter"] == 3

    def test_exactly_10min_gap_still_extends(self):
        # The spec is "at most a 10min gap", so gap == 600s continues the streak.
        base = _ts(2026, 5, 13, 12, 0, 0)
        achievements.record_vote("det", "audio", now=base)
        achievements.record_vote("det", "audio", now=base + 600)
        assert _by_id(achievements.get_full_state(), "vote_streak")["counter"] == 2

    def test_gap_over_10min_resets_current_but_preserves_max(self):
        base = _ts(2026, 5, 13, 12, 0, 0)
        # Run of 3 within 10-min gaps.
        achievements.record_vote("det", "audio", now=base)
        achievements.record_vote("det", "audio", now=base + 300)
        achievements.record_vote("det", "audio", now=base + 600)
        # 11-minute gap → resets the running streak to 1.
        achievements.record_vote("det", "audio", now=base + 600 + 660)
        achievements.record_vote("det", "audio", now=base + 600 + 660 + 60)
        streak = _by_id(achievements.get_full_state(), "vote_streak")
        assert streak["counter"] == 3  # max watermark, not current

    def test_streak_watermark_climbs_during_run(self):
        # Cross the Bronze threshold of 200 votes within tight gaps.
        ts = _ts(2026, 5, 13, 12, 0, 0)
        for _ in range(200):
            achievements.record_vote("det", "audio", now=ts)
            ts += 60  # 1-min gaps; well under 10 min
        streak = _by_id(achievements.get_full_state(), "vote_streak")
        assert streak["counter"] == 200
        assert streak["tier_idx"] == 0  # Bronze at 200

    def test_long_pause_then_new_streak_does_not_combine(self):
        # 50 in a row, hour-long break, 30 more; watermark stays at 50.
        ts = _ts(2026, 5, 13, 8, 0, 0)
        for _ in range(50):
            achievements.record_vote("det", "audio", now=ts)
            ts += 30
        ts += 60 * 60  # 1-hour gap
        for _ in range(30):
            achievements.record_vote("det", "audio", now=ts)
            ts += 30
        streak = _by_id(achievements.get_full_state(), "vote_streak")
        assert streak["counter"] == 50

    def test_bulk_votes_do_not_advance_streak(self):
        # A batch of 500 non-individual votes (count_streak=False) must not
        # manufacture a 500-long Marathoner streak, even though it credits
        # every other vote achievement.
        ts = _ts(2026, 5, 13, 12, 0, 0)
        for _ in range(500):
            achievements.record_vote("det", "audio", now=ts, count_streak=False)
            ts += 1
        state = achievements.get_full_state()
        assert _by_id(state, "vote_streak")["counter"] == 0
        assert _by_id(state, "votes_cast")["counter"] == 500

    def test_bulk_votes_are_transparent_to_an_individual_streak(self):
        # An individual hand-click on either side of a bulk batch forms one
        # continuous streak: the bulk votes neither extend nor reset it, and
        # leave the gap clock alone so the two hand-clicks read as consecutive.
        base = _ts(2026, 5, 13, 12, 0, 0)
        achievements.record_vote("det", "audio", now=base)
        for i in range(100):
            achievements.record_vote("det", "audio", now=base + 30 + i, count_streak=False)
        achievements.record_vote("det", "audio", now=base + 200)
        assert _by_id(achievements.get_full_state(), "vote_streak")["counter"] == 2

    def test_bulk_vote_does_not_reset_a_live_streak(self):
        # A bulk batch separated from a hand-click by more than the 10-min gap
        # still must not reset the running streak — bulk is simply invisible.
        base = _ts(2026, 5, 13, 12, 0, 0)
        achievements.record_vote("det", "audio", now=base)
        achievements.record_vote("det", "audio", now=base + 60)
        # Bulk batch an hour later: would blow the gap if it touched the clock.
        for i in range(10):
            achievements.record_vote("det", "audio", now=base + 3600 + i, count_streak=False)
        # Next hand-click is within 10 min of the *second hand-click*, so the
        # streak continues to 3 rather than resetting.
        achievements.record_vote("det", "audio", now=base + 120)
        assert _by_id(achievements.get_full_state(), "vote_streak")["counter"] == 3


class TestVoteStateRoundTrip:
    def test_new_state_keys_persisted(self, isolated_settings):
        achievements.record_vote("det", "audio", now=_ts(2026, 5, 13, 9))
        achievements.flush_pending_votes()
        raw = json.loads(isolated_settings.read_text())
        state = raw["achievement_state"]
        assert state["days_seen"] == ["2026-05-13"]
        assert state["hours_seen"] == [9]
        assert state["media_types_seen"] == ["audio"]
        assert state["current_streak"] == 1
        assert state["counters"]["vote_streak"] == 1
        assert state["last_vote_ts"] > 0.0


# ---------------------------------------------------------------------------
# The vote buffer (#5792): votes credit memory, a timed flush writes the file
# ---------------------------------------------------------------------------


def _count_achievement_writes(monkeypatch) -> list[int]:
    """Count the settings writes ``vtsearch.achievements`` makes from here on."""
    calls = [0]
    real = achievements.mutate_user

    def _counting(mutator):
        calls[0] += 1
        real(mutator)

    monkeypatch.setattr(achievements, "mutate_user", _counting)
    return calls


def _has_stored_state(username: str = "default") -> bool:
    from vtsearch.settings import snapshot_user

    return "achievement_state" in snapshot_user(username)


def _stored_state(username: str = "default") -> dict:
    from vtsearch.settings import snapshot_user

    state = snapshot_user(username).get("achievement_state")
    assert isinstance(state, dict), f"no achievement_state stored for {username!r}"
    return state


def _fold_streak(events: list[tuple[float, bool]]) -> tuple[float, int, int]:
    """The vote-by-vote streak fold ``record_vote`` ran before the buffer: the oracle.

    Returns ``(last_vote_ts, current_streak, vote_streak)``.
    """
    last, current, best = 0.0, 0, 0
    for ts, counted in events:
        if not counted:
            continue
        current = 1 if last <= 0.0 or ts - last > achievements.STREAK_GAP_SECONDS else current + 1
        last = ts
        best = max(best, current)
    return last, current, best


def _random_clicks(rng, n: int) -> list[tuple[float, bool]]:
    """*n* clicks with gaps either side of the streak limit, some of them bulk."""
    ts = _ts(2026, 5, 13, 8)
    events = []
    for _ in range(n):
        ts += float(rng.choice([1, 30, 599, 600, 601, 3600]))
        events.append((ts, bool(rng.random() < 0.8)))
    return events


class TestVoteBuffer:
    def test_votes_write_nothing_until_flushed(self, monkeypatch):
        writes = _count_achievement_writes(monkeypatch)
        for i in range(50):
            achievements.record_vote(f"det-{i % 3}", "audio", now=_ts(2026, 5, 13, 9, 0, i))
        assert writes[0] == 0
        assert not _has_stored_state()
        # The panel reads through the buffer, and reading leaves the cache alone.
        state = achievements.get_full_state()
        assert _by_id(state, "votes_cast")["counter"] == 50
        assert _by_id(state, "detectors_trained")["counter"] == 3
        assert not _has_stored_state()

    def test_flush_writes_every_credit_in_one_write(self, monkeypatch):
        writes = _count_achievement_writes(monkeypatch)
        for day in (13, 14, 15):
            for i, media_type in enumerate(("audio", "image")):
                achievements.record_vote(f"det-{day}", media_type, now=_ts(2026, 5, day, 9 + i))
        before = achievements.get_full_state()

        achievements.flush_pending_votes()

        assert writes[0] == 1
        assert achievements.get_full_state() == before
        stored = _stored_state()
        assert stored["counters"]["votes_cast"] == 6
        assert stored["trained_detector_ids"] == ["det-13", "det-14", "det-15"]
        assert stored["media_types_seen"] == ["audio", "image"]
        assert stored["days_seen"] == ["2026-05-13", "2026-05-14", "2026-05-15"]
        assert stored["hours_seen"] == [9, 10]
        assert stored["current_streak"] == 1
        # A second flush with nothing buffered writes nothing.
        achievements.flush_pending_votes()
        assert writes[0] == 1

    def test_flush_adds_to_what_the_file_holds_when_it_lands(self):
        achievements.record_vote("det-1", "audio", now=_ts(2026, 5, 13, 9))
        achievements.record_vote("det-1", "audio", now=_ts(2026, 5, 13, 9, 1))

        # Another writer (a second process, a settings-source pull) moves the
        # stored state on before the flush lands.
        def _other_writer(cache):
            state = achievements._ensure_state(cache)
            state["counters"]["votes_cast"] = 100
            state["counters"]["days_active"] = 1
            state["days_seen"] = ["2026-05-13"]

        settings_mod.mutate_user(_other_writer)
        achievements.flush_pending_votes()

        stored = _stored_state()
        assert stored["counters"]["votes_cast"] == 102
        assert stored["counters"]["days_active"] == 1  # already seen: no second credit
        assert stored["days_seen"] == ["2026-05-13"]

    def test_buffered_streak_matches_the_vote_by_vote_fold(self):
        rng = np.random.default_rng(42)
        events = _random_clicks(rng, 400)
        for ts, counted in events:
            achievements.record_vote("det", "audio", now=ts, count_streak=counted)
            if rng.random() < 0.05:
                achievements.flush_pending_votes()
        achievements.flush_pending_votes()

        stored = _stored_state()
        last, current, best = _fold_streak(events)
        assert stored["last_vote_ts"] == last
        assert stored["current_streak"] == current
        assert stored["counters"]["vote_streak"] == best
        assert stored["counters"]["votes_cast"] == len(events)

    def test_streak_spans_compose_in_any_grouping(self):
        """Combining spans of any length gives the same streak as one click at a time.

        A failed flush puts its credits back ahead of the votes buffered
        since, which joins two multi-click spans; this pins that join.
        """
        rng = np.random.default_rng(7)
        for _ in range(50):
            clicks = [ts for ts, counted in _random_clicks(rng, 40) if counted]
            cuts = sorted({int(c) for c in rng.integers(1, len(clicks), size=4)})
            chunks = [clicks[a:b] for a, b in zip([0, *cuts], [*cuts, len(clicks)])]
            spans = []
            for chunk in chunks:
                span = achievements._StreakRun.single(chunk[0])
                for ts in chunk[1:]:
                    span = span.then(achievements._StreakRun.single(ts))
                spans.append(span)
            joined = spans[0]
            for span in spans[1:]:
                joined = joined.then(span)
            last, current, best = _fold_streak([(ts, True) for ts in clicks])
            assert (joined.last_ts, joined.tail, joined.best) == (last, current, best)

    def test_the_timer_flushes_without_being_asked(self, monkeypatch):
        import threading

        fired = threading.Event()
        real_flush = achievements._flush_on_timer

        def _flush_then_signal():
            real_flush()
            fired.set()

        monkeypatch.setattr(achievements, "_flush_on_timer", _flush_then_signal)
        monkeypatch.setattr(achievements, "FLUSH_INTERVAL_SECONDS", 0.0)

        achievements.record_vote("det-1", "audio")
        assert fired.wait(timeout=30)
        assert _stored_state()["counters"]["votes_cast"] == 1

        # The fired timer cleared its slot, so the next vote schedules another.
        fired.clear()
        achievements.record_vote("det-1", "audio")
        assert fired.wait(timeout=30)
        assert _stored_state()["counters"]["votes_cast"] == 2

    def test_a_failed_flush_keeps_the_credits_for_the_next_one(self, monkeypatch):
        real = achievements.mutate_user

        def _disk_full(mutator):
            raise OSError("No space left on device")

        achievements.record_vote("det-1", "audio", now=_ts(2026, 5, 13, 9))
        monkeypatch.setattr(achievements, "mutate_user", _disk_full)
        achievements.flush_pending_votes()
        # A vote between the failure and the retry joins the kept credits.
        achievements.record_vote("det-2", "image", now=_ts(2026, 5, 13, 9, 1))
        assert _by_id(achievements.get_full_state(), "votes_cast")["counter"] == 2

        monkeypatch.setattr(achievements, "mutate_user", real)
        achievements.flush_pending_votes()
        stored = _stored_state()
        assert stored["counters"]["votes_cast"] == 2
        assert stored["trained_detector_ids"] == ["det-1", "det-2"]
        assert stored["current_streak"] == 2

    def test_each_user_is_flushed_into_their_own_file(self):
        from vtsearch.auth import thread_user

        with thread_user("alice"):
            achievements.record_vote("det-a", "audio")
            achievements.record_vote("det-a", "audio")
        with thread_user("bob"):
            achievements.record_vote("det-b", "image")

        achievements.flush_pending_votes()

        assert _stored_state("alice")["counters"]["votes_cast"] == 2
        assert _stored_state("alice")["trained_detector_ids"] == ["det-a"]
        assert _stored_state("bob")["counters"]["votes_cast"] == 1
        assert _stored_state("bob")["media_types_seen"] == ["image"]
        assert not _has_stored_state("default")

    def test_wipe_drops_buffered_votes(self):
        achievements.record_vote("det-1", "audio")
        achievements.wipe_state()
        achievements.flush_pending_votes()
        assert not _has_stored_state()
        assert _by_id(achievements.get_full_state(), "votes_cast")["counter"] == 0

    def test_a_flush_racing_an_opt_out_does_not_restore_the_state(self):
        """The flush took the buffer before the opt-out wiped it: its write must not land."""
        achievements.record_vote("det-1", "audio")
        taken = achievements._take_pending()
        settings_mod.set_enable_achievements(False)
        achievements.wipe_state()

        achievements._write_pending("default", taken["default"])

        assert not _has_stored_state()

    def test_bulk_vote_endpoint_writes_no_settings(self, client, monkeypatch):
        writes = _count_achievement_writes(monkeypatch)
        ids = [m["id"] for m in client.get("/api/medias/ids").get_json()][:5]
        resp = client.post("/api/medias/vote-bulk", json={"target": "good", "ids": ids})
        assert resp.status_code == 200, resp.get_json()
        client.post(f"/api/medias/{ids[0]}/vote", json={"target": "bad"})
        assert writes[0] == 0
        assert _by_id(achievements.get_full_state(), "votes_cast")["counter"] == 6


# ---------------------------------------------------------------------------
# Readme Reader: record_doc_phrase + docs in get_full_state
# ---------------------------------------------------------------------------


class TestReadmeReader:
    """Behavioural tests for the docs_read achievement."""

    def _phrase_for(self, doc_id: str) -> str:
        """Lookup the canonical phrase for *doc_id* from the private list."""
        for d in achievements_catalog._DOCS_RAW:
            if d["id"] == doc_id:
                return d["phrase"]
        raise KeyError(doc_id)

    def test_correct_phrase_credits_doc(self):
        result = achievements.record_doc_phrase(self._phrase_for("readme"))
        assert result["matched"] is True
        assert result["doc_id"] == "readme"
        assert result["already_read"] is False
        state = achievements.get_full_state()
        assert _by_id(state, "docs_read")["counter"] == 1
        assert [d for d in state["docs"] if d["id"] == "readme"][0]["read"] is True

    def test_wrong_phrase_is_no_op(self):
        result = achievements.record_doc_phrase("definitely not a real phrase")
        assert result["matched"] is False
        assert result["doc_id"] is None
        state = achievements.get_full_state()
        assert _by_id(state, "docs_read")["counter"] == 0
        assert all(d["read"] is False for d in state["docs"])

    def test_case_insensitive_match(self):
        phrase = self._phrase_for("cli").upper()
        result = achievements.record_doc_phrase(phrase)
        assert result["matched"] is True
        assert result["doc_id"] == "cli"

    def test_whitespace_tolerant_match(self):
        phrase = "  " + self._phrase_for("api").replace(" ", "   ") + "\n"
        result = achievements.record_doc_phrase(phrase)
        assert result["matched"] is True
        assert result["doc_id"] == "api"

    def test_duplicate_credit_reports_already_read(self):
        phrase = self._phrase_for("user_guide")
        first = achievements.record_doc_phrase(phrase)
        assert first["already_read"] is False
        second = achievements.record_doc_phrase(phrase)
        assert second["matched"] is True
        assert second["already_read"] is True
        # Counter stays at 1, not 2.
        assert _by_id(achievements.get_full_state(), "docs_read")["counter"] == 1

    def test_all_four_docs_unlock_platinum(self):
        for doc_id in ("readme", "user_guide", "cli", "api"):
            achievements.record_doc_phrase(self._phrase_for(doc_id))
        state = achievements.get_full_state()
        docs_read = _by_id(state, "docs_read")
        assert docs_read["counter"] == 4
        assert docs_read["tier_idx"] == 3  # Platinum
        assert docs_read["next_threshold"] is None

    def test_state_round_trips_via_settings(self, isolated_settings):
        achievements.record_doc_phrase(self._phrase_for("readme"))
        achievements.record_doc_phrase(self._phrase_for("api"))
        raw = json.loads(isolated_settings.read_text())
        state = raw["achievement_state"]
        assert sorted(state["docs_read_ids"]) == ["api", "readme"]
        assert state["counters"]["docs_read"] == 2


class TestReadmeReaderDocsDriftGuard:
    """Each doc file must actually contain the phrase listed in the registry.

    This catches silent drift where someone edits one side (the doc or the
    DOCS_RAW table) without updating the other.
    """

    def test_each_doc_contains_its_phrase(self):
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        for doc in achievements_catalog._DOCS_RAW:
            text = (repo_root / doc["path"]).read_text(encoding="utf-8")
            assert achievements_catalog._normalize_phrase(doc["phrase"]) in achievements_catalog._normalize_phrase(
                text
            ), (
                f"Doc {doc['path']} is missing its Readme Reader phrase "
                f"{doc['phrase']!r}; update either the doc footer or "
                f"_DOCS_RAW in vtsearch/achievements_catalog.py."
            )

    def test_no_two_docs_share_a_phrase(self):
        phrases = [achievements_catalog._normalize_phrase(d["phrase"]) for d in achievements_catalog._DOCS_RAW]
        assert len(phrases) == len(set(phrases))


# ---------------------------------------------------------------------------
# Readme Reader: API routes
# ---------------------------------------------------------------------------


class TestReadmeReaderApi:
    def _phrase_for(self, doc_id: str) -> str:
        for d in achievements_catalog._DOCS_RAW:
            if d["id"] == doc_id:
                return d["phrase"]
        raise KeyError(doc_id)

    def test_check_phrase_correct(self, client):
        resp = client.post(
            "/api/achievements/check-phrase",
            json={"phrase": self._phrase_for("readme")},
        )
        assert resp.status_code == 200
        body = resp.get_json()
        assert body["matched"] is True
        assert body["doc_id"] == "readme"
        assert body["already_read"] is False

    def test_check_phrase_wrong(self, client):
        resp = client.post("/api/achievements/check-phrase", json={"phrase": "nope"})
        assert resp.status_code == 200
        body = resp.get_json()
        assert body["matched"] is False
        assert body["doc_id"] is None

    def test_check_phrase_missing_body(self, client):
        resp = client.post("/api/achievements/check-phrase", json={})
        # Schema validation: missing required "phrase" → 422.
        assert resp.status_code == 422

    def test_check_phrase_non_string(self, client):
        resp = client.post("/api/achievements/check-phrase", json={"phrase": 42})
        # Schema validation: "phrase" must be a string → 422.
        assert resp.status_code == 422

    def test_docs_raw_returns_markdown(self, client):
        resp = client.get("/api/achievements/docs/readme/raw")
        assert resp.status_code == 200
        assert resp.mimetype == "text/plain"
        body = resp.get_data(as_text=True)
        # Should contain the README's phrase footer.
        assert "all aboard the embedding express" in body.lower()

    def test_docs_raw_unknown_id(self, client):
        resp = client.get("/api/achievements/docs/not-a-doc/raw")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Tier progression and announcements
# ---------------------------------------------------------------------------


class TestTiers:
    def test_bronze_at_first_threshold(self):
        # votes_cast: Bronze=100
        for _ in range(100):
            achievements.record_vote("d")
        state = achievements.get_full_state()
        votes = _by_id(state, "votes_cast")
        assert votes["tier_idx"] == 0
        assert votes["next_threshold"] == 1000

    def test_pending_announcements_for_unannounced_tiers(self):
        achievements.record_dataset_load("server_folder")  # Bronze
        state = achievements.get_full_state()
        pending = _pending_for(state, "datasets_loaded")
        assert len(pending) == 1
        assert pending[0]["tier_idx"] == 0
        assert pending[0]["tier_name"] == "Bronze"
        assert pending[0]["threshold"] == 1

    def test_acknowledge_clears_pending(self):
        achievements.record_dataset_load("server_folder")
        achievements.acknowledge("datasets_loaded", 0)
        state = achievements.get_full_state()
        assert _pending_for(state, "datasets_loaded") == []

    def test_acknowledge_lower_tier_is_noop(self):
        achievements.record_dataset_load("server_folder")
        achievements.acknowledge("datasets_loaded", 0)
        # Acknowledging the same tier again should not change anything.
        assert achievements.acknowledge("datasets_loaded", 0) is False

    def test_jumping_multiple_tiers_pends_each(self):
        # find_media: 2000 / 20000 / 200000 / 2000000
        achievements.record_find(25000)  # Bronze + Silver in one go
        state = achievements.get_full_state()
        pending = _pending_for(state, "find_media")
        assert [p["tier_idx"] for p in pending] == [0, 1]

    def test_invalid_category_acknowledge_returns_false(self):
        assert achievements.acknowledge("not_a_real_category", 0) is False

    def test_invalid_tier_idx_acknowledge_returns_false(self):
        assert achievements.acknowledge("datasets_loaded", 99) is False
        assert achievements.acknowledge("datasets_loaded", -1) is False


# ---------------------------------------------------------------------------
# One-time toast watermark (independent of the notification dot)
# ---------------------------------------------------------------------------


class TestToasts:
    def test_new_unlock_pends_a_toast(self):
        achievements.record_dataset_load("server_folder")  # Bronze
        state = achievements.get_full_state()
        toasts = _toasts_for(state, "datasets_loaded")
        assert len(toasts) == 1
        assert toasts[0]["tier_idx"] == 0
        assert toasts[0]["tier_name"] == "Bronze"
        assert toasts[0]["threshold"] == 1

    def test_mark_toasted_clears_toast_but_keeps_dot(self):
        # The whole point: toasting once must NOT clear the notification dot.
        achievements.record_dataset_load("server_folder")
        assert achievements.mark_toasted("datasets_loaded", 0) is True
        state = achievements.get_full_state()
        assert _toasts_for(state, "datasets_loaded") == []
        # The dot (pending_announcements) stays lit until the panel is opened.
        assert [p["tier_idx"] for p in _pending_for(state, "datasets_loaded")] == [0]

    def test_acknowledge_does_not_clear_an_unseen_toast_after_marking(self):
        # Marking toasted leaves the dot; opening the panel then clears it,
        # and a re-toast never happens (toasted stays advanced).
        achievements.record_dataset_load("server_folder")
        achievements.mark_toasted("datasets_loaded", 0)
        achievements.acknowledge("datasets_loaded", 0)
        state = achievements.get_full_state()
        assert _toasts_for(state, "datasets_loaded") == []
        assert _pending_for(state, "datasets_loaded") == []

    def test_acknowledge_also_advances_toasted(self):
        # Opening the panel (acknowledge) implies the toast need not fire later.
        achievements.record_dataset_load("server_folder")
        achievements.acknowledge("datasets_loaded", 0)
        state = achievements.get_full_state()
        assert _toasts_for(state, "datasets_loaded") == []

    def test_mark_toasted_lower_tier_is_noop(self):
        achievements.record_dataset_load("server_folder")
        assert achievements.mark_toasted("datasets_loaded", 0) is True
        assert achievements.mark_toasted("datasets_loaded", 0) is False

    def test_jumping_multiple_tiers_pends_each_toast(self):
        achievements.record_find(25000)  # Bronze + Silver in one go
        state = achievements.get_full_state()
        assert [p["tier_idx"] for p in _toasts_for(state, "find_media")] == [0, 1]

    def test_invalid_category_mark_toasted_returns_false(self):
        assert achievements.mark_toasted("not_a_real_category", 0) is False

    def test_invalid_tier_idx_mark_toasted_returns_false(self):
        assert achievements.mark_toasted("datasets_loaded", 99) is False
        assert achievements.mark_toasted("datasets_loaded", -1) is False


# ---------------------------------------------------------------------------
# Persistence in settings.json
# ---------------------------------------------------------------------------


class TestPersistence:
    def test_state_round_trips_via_settings(self, isolated_settings):
        achievements.record_vote("det-1")
        achievements.record_find(50)
        achievements.flush_pending_votes()
        raw = json.loads(isolated_settings.read_text())
        state = raw["achievement_state"]
        assert state["counters"]["votes_cast"] == 1
        assert state["counters"]["detectors_trained"] == 1
        assert state["counters"]["find_media"] == 50
        assert state["trained_detector_ids"] == ["det-1"]

    def test_load_reads_existing_state(self, isolated_settings):
        # Write directly and reload.
        isolated_settings.write_text(
            json.dumps(
                {
                    "achievement_state": {
                        "counters": {"votes_cast": 500},
                        "announced": {"votes_cast": 0},
                        "trained_detector_ids": [],
                        "imported_detector_ids": [],
                    }
                }
            )
        )
        settings_mod.reset()
        state = achievements.get_full_state()
        votes = _by_id(state, "votes_cast")
        assert votes["counter"] == 500
        # Bronze already announced; no pending for tier 0.
        pending = _pending_for(state, "votes_cast")
        assert [p["tier_idx"] for p in pending] == []


# ---------------------------------------------------------------------------
# Flask API routes
# ---------------------------------------------------------------------------


class TestAchievementsApi:
    def test_get_endpoint_returns_state(self, client):
        achievements.record_vote("d")
        resp = client.get("/api/achievements")
        assert resp.status_code == 200
        body = resp.get_json()
        assert body["tier_names"] == ["Bronze", "Silver", "Gold", "Platinum"]
        ids = {a["id"] for a in body["achievements"]}
        assert "votes_cast" in ids

    def test_acknowledge_endpoint(self, client):
        achievements.record_dataset_load("server_folder")
        resp = client.post(
            "/api/achievements/datasets_loaded/acknowledge",
            json={"tier_idx": 0},
        )
        assert resp.status_code == 200
        assert resp.get_json()["changed"] is True

        # Second call returns changed=False.
        resp = client.post(
            "/api/achievements/datasets_loaded/acknowledge",
            json={"tier_idx": 0},
        )
        assert resp.get_json()["changed"] is False

    def test_acknowledge_requires_tier_idx(self, client):
        resp = client.post("/api/achievements/votes_cast/acknowledge", json={})
        # Schema validation: missing required "tier_idx" → 422.
        assert resp.status_code == 422

    def test_mark_toasted_endpoint(self, client):
        achievements.record_dataset_load("server_folder")
        resp = client.post(
            "/api/achievements/datasets_loaded/mark-toasted",
            json={"tier_idx": 0},
        )
        assert resp.status_code == 200
        assert resp.get_json()["changed"] is True

        # The toast is gone, but the dot remains for the panel to clear.
        body = client.get("/api/achievements").get_json()
        assert _toasts_for(body, "datasets_loaded") == []
        assert [p["tier_idx"] for p in _pending_for(body, "datasets_loaded")] == [0]

        # Second call returns changed=False.
        resp = client.post(
            "/api/achievements/datasets_loaded/mark-toasted",
            json={"tier_idx": 0},
        )
        assert resp.get_json()["changed"] is False


# ---------------------------------------------------------------------------
# Integration hooks via real action endpoints
# ---------------------------------------------------------------------------


class TestActionHooks:
    def test_vote_endpoint_increments_counter(self, client):
        # Find any media id from the test fixture.
        listing = client.get("/api/medias/ids").get_json()
        media_id = listing[0]["id"]
        resp = client.post(f"/api/medias/{media_id}/vote", json={"target": "good"})
        assert resp.status_code == 200
        state = achievements.get_full_state()
        assert _by_id(state, "votes_cast")["counter"] == 1

    def test_unvote_does_not_decrement(self, client):
        listing = client.get("/api/medias/ids").get_json()
        media_id = listing[0]["id"]
        client.post(f"/api/medias/{media_id}/vote", json={"target": "good"})
        client.post(f"/api/medias/{media_id}/vote", json={"target": "none"})  # un-vote
        # Counter should be 1: only the add counts, not the remove.
        assert _by_id(achievements.get_full_state(), "votes_cast")["counter"] == 1

    def test_idempotent_re_vote_does_not_increment(self, client):
        """H1 fix: sending target=good on an already-good media is idempotent
        and must not credit a second vote.  This is the achievement-counter
        side of the inflation race; two stale-view tabs each POSTing the
        same target collapse into one increment on the server."""
        listing = client.get("/api/medias/ids").get_json()
        media_id = listing[0]["id"]
        client.post(f"/api/medias/{media_id}/vote", json={"target": "good"})
        client.post(f"/api/medias/{media_id}/vote", json={"target": "good"})
        client.post(f"/api/medias/{media_id}/vote", json={"target": "good"})
        assert _by_id(achievements.get_full_state(), "votes_cast")["counter"] == 1

    def test_bulk_vote_credits_votes_but_not_streak(self, client):
        """Bulk "Verified Good" over a hand-selected set must not build a
        Marathoner streak.

        The user-facing action selects multiple items in the Browser and marks
        them good/bad in one request (``/api/medias/vote-bulk``).  That is not a
        run of consecutive *individual* hand-clicks, so it credits votes_cast
        (the votes were cast) but leaves the vote_streak watermark at zero.
        """
        ids = [m["id"] for m in client.get("/api/medias/ids").get_json()][:5]
        assert len(ids) == 5
        resp = client.post("/api/medias/vote-bulk", json={"target": "good", "ids": ids})
        assert resp.status_code == 200, resp.get_json()
        assert resp.get_json()["changed"] == 5
        state = achievements.get_full_state()
        assert _by_id(state, "votes_cast")["counter"] == 5
        assert _by_id(state, "vote_streak")["counter"] == 0

    def test_bulk_vote_does_not_break_an_individual_streak(self, client):
        """A single hand-click before and after a bulk batch still reads as a
        2-long streak: the bulk votes are transparent to the streak clock."""
        ids = [m["id"] for m in client.get("/api/medias/ids").get_json()]
        # One real hand-click.
        client.post(f"/api/medias/{ids[0]}/vote", json={"target": "good"})
        # Bulk-verify a hand-selected set in between.
        client.post("/api/medias/vote-bulk", json={"target": "good", "ids": ids[1:6]})
        # Another real hand-click.
        client.post(f"/api/medias/{ids[6]}/vote", json={"target": "good"})
        assert _by_id(achievements.get_full_state(), "vote_streak")["counter"] == 2

    def test_find_label_does_not_credit_votes_cast(self, client):
        """Find-mode auto-labels must not count toward votes_cast or vote_streak.

        The app applies labels to every media item in Find mode, but those are
        system-generated scores (the user did not cast them), so they must not
        inflate the Get Out the Vote or Marathoner achievements.
        """
        from tests.helpers import setup_trainable_model_in_registry
        from vtsearch.state import snapshot_medias

        detector_id = setup_trainable_model_in_registry(
            "find-label-achievement-test",
            good_ids=[1, 2, 3],
            bad_ids=[18, 19, 20],
            snap=snapshot_medias(),
        )
        resp = client.post("/api/find-label", json={"detector_id": detector_id})
        assert resp.status_code == 200, resp.get_json()
        state = achievements.get_full_state()
        assert _by_id(state, "votes_cast")["counter"] == 0
        assert _by_id(state, "vote_streak")["counter"] == 0


# ---------------------------------------------------------------------------
# enable_achievements opt-out
# ---------------------------------------------------------------------------


class TestAchievementSchemas:
    """Direct serialization tests for ``vtsearch/schemas/achievements.py``.

    The routes dump/validate through these schemas, but exercising them
    against a real :func:`get_full_state` payload pins their field contract
    (and their ``required`` flags) independently of the HTTP layer.
    """

    def test_state_schema_dumps_full_state(self):
        from typing import cast

        from vtsearch.schemas.achievements import AchievementStateSchema

        achievements.record_vote("det-1", media_type="audio")
        achievements.record_find(50)
        dumped = cast(dict, AchievementStateSchema().dump(achievements.get_full_state()))
        assert dumped["tier_names"] == ["Bronze", "Silver", "Gold", "Platinum"]
        entry = next(a for a in dumped["achievements"] if a["id"] == "votes_cast")
        assert set(entry) == {
            "id",
            "name",
            "description",
            "icon",
            "tiers",
            "counter",
            "tier_idx",
            "next_threshold",
        }
        assert {d["id"] for d in dumped["docs"]} == {"readme", "user_guide", "cli", "api"}
        assert [h["hour"] for h in dumped["hours"]] == list(range(24))

    def test_state_schema_round_trips_via_load(self):
        from typing import cast

        from vtsearch.schemas.achievements import AchievementStateSchema

        schema = AchievementStateSchema()
        state = achievements.get_full_state()
        # dump → load must not raise ValidationError (every required field present).
        loaded = cast(dict, schema.load(cast(dict, schema.dump(state))))
        assert loaded["tier_names"] == ["Bronze", "Silver", "Gold", "Platinum"]

    def test_acknowledge_request_rejects_missing_tier_idx(self):
        from marshmallow import ValidationError

        from vtsearch.schemas.achievements import AcknowledgeRequestSchema

        with pytest.raises(ValidationError):
            AcknowledgeRequestSchema().load({})

    def test_acknowledge_request_rejects_non_int_tier_idx(self):
        from marshmallow import ValidationError

        from vtsearch.schemas.achievements import AcknowledgeRequestSchema

        # strict=True forbids a float/bool masquerading as the integer index.
        with pytest.raises(ValidationError):
            AcknowledgeRequestSchema().load({"tier_idx": "2"})

    def test_check_phrase_response_allows_null_doc_fields(self):
        from vtsearch.schemas.achievements import CheckPhraseResponseSchema

        dumped = CheckPhraseResponseSchema().dump(
            {"matched": False, "doc_id": None, "doc_name": None, "already_read": False}
        )
        assert dumped == {
            "matched": False,
            "doc_id": None,
            "doc_name": None,
            "already_read": False,
        }


class TestDisableAchievements:
    def test_record_hooks_are_noops_when_disabled(self):
        settings_mod.set_enable_achievements(False)
        achievements.record_vote("det-1", media_type="audio")
        achievements.record_dataset_load("server_folder")
        achievements.record_detector_import("det-X")
        achievements.record_find(500)
        result = achievements.record_doc_phrase("all aboard the embedding express")
        assert result["matched"] is False  # disabled blocks credit
        state = achievements.get_full_state()
        for a in state["achievements"]:
            assert a["counter"] == 0
            assert a["tier_idx"] == -1
        assert state["pending_announcements"] == []
        assert all(d["read"] is False for d in state["docs"])

    def test_disabled_payload_is_identical_to_a_fresh_enabled_one(self):
        """The opted-out shell and a zero-progress real user agree exactly.

        Both branches of ``get_full_state`` used to hand-build the response
        dict, and the disabled one hardcoded ``next_threshold`` instead of
        computing it. They happened to agree, but nothing held them there.
        This pins the invariant: a user with no progress and a user who opted
        out see byte-identical payloads.
        """
        fresh = achievements.get_full_state()
        settings_mod.set_enable_achievements(False)
        disabled = achievements.get_full_state()
        assert disabled == fresh

    def test_disabled_payload_reports_the_real_first_threshold(self):
        settings_mod.set_enable_achievements(False)
        state = achievements.get_full_state()
        by_id = {a["id"]: a for a in state["achievements"]}
        for a in achievements.ACHIEVEMENTS:
            assert by_id[a["id"]]["next_threshold"] == a["tiers"][0]

    def test_get_full_state_zeroes_existing_counters_when_disabled(self):
        # Accrue real progress first.
        achievements.record_vote("det-1", media_type="audio")
        achievements.record_dataset_load("server_folder")
        achievements.record_find(500)
        # Flip the toggle through the same code path the route uses.
        settings_mod.set_enable_achievements(False)
        state = achievements.get_full_state()
        for a in state["achievements"]:
            assert a["counter"] == 0
            assert a["tier_idx"] == -1
        assert state["pending_announcements"] == []

    def test_wipe_state_clears_stored_counters(self):
        achievements.record_vote("det-1", media_type="audio")
        achievements.record_find(123)
        achievements.flush_pending_votes()
        # Sanity check that something was stored.
        from vtsearch.auth import get_current_user
        from vtsearch.settings.tiers import _user_caches

        username = get_current_user()
        assert "achievement_state" in _user_caches.get(username, {})

        achievements.wipe_state()
        assert "achievement_state" not in _user_caches.get(username, {})

    def test_settings_route_wipes_on_true_to_false_transition(self, client):
        # Build up some real progress.
        achievements.record_vote("det-1", media_type="audio")
        achievements.record_find(50)
        # Flip via the public PUT endpoint.
        resp = client.put("/api/settings", json={"enable_achievements": False})
        assert resp.status_code == 200
        assert resp.get_json()["enable_achievements"] is False

        # State on disk is gone; the public read returns a zeroed shell.
        from vtsearch.auth import get_current_user
        from vtsearch.settings.tiers import _user_caches

        username = get_current_user()
        assert "achievement_state" not in _user_caches.get(username, {})

        state = achievements.get_full_state()
        for a in state["achievements"]:
            assert a["counter"] == 0

    def test_re_enabling_does_not_restore_old_counters(self, client):
        achievements.record_vote("det-1", media_type="audio")
        client.put("/api/settings", json={"enable_achievements": False})
        client.put("/api/settings", json={"enable_achievements": True})
        # Counters should still be zero; the wipe is permanent.
        state = achievements.get_full_state()
        for a in state["achievements"]:
            assert a["counter"] == 0
