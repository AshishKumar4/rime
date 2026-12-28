"""Tests for `tools/rime_fs_trace.py` durability-trace conversion."""

from __future__ import annotations

from unittest import TestCase

from tools import rime_fs_trace as _TRACE


class RimeFsTraceTests(TestCase):
    def test_steps_tracks_publications_and_rejects_unsynced_tails_or_wrong_dir(self):
        cache = "/cache/v1"
        good = [
            f'100 openat(3<{cache}>, ".rime.1.tmp", O_WRONLY|O_CREAT|O_EXCL) = 4<{cache}/.rime.1.tmp>',
            f'100 write(4<{cache}/.rime.1.tmp>, "abc", 3) = 3',
            f'100 write(4<{cache}/.rime.1.tmp>, "def", 3) = 3',
            f'100 fsync(4<{cache}/.rime.1.tmp>) = 0',
            f'100 renameat(3<{cache}>, ".rime.1.tmp", 3<{cache}>, "aa.rimecubin") = 0',
            f'100 fsync(3<{cache}>) = 0',
            f'200 openat(5<{cache}>, "aa.rimecubin", O_RDONLY) = 6<{cache}/aa.rimecubin>',
            f'200 fsync(6<{cache}/aa.rimecubin>) = 0',
            f'200 fsync(5<{cache}>) = 0',
        ]
        self.assertEqual(
            _TRACE.steps(good, cache, expected=2),
            [
                ("create", "Cubin"),
                ("write", "Cubin"),
                ("sync", "Cubin"),
                ("rename", "Cubin"),
                ("sync_dir", "Cubin"),
                ("sync_found", "Cubin"),
            ],
        )
        # Write after the last fsync leaves an unsynced tail and must fail on rename.
        unsynced_tail = [good[0], good[1], good[3], good[2], good[4], good[5]]
        with self.assertRaises(_TRACE.TraceError):
            _TRACE.steps(unsynced_tail, cache, expected=1)
        # Suffix-matching directory must not be confused with the exact requested path.
        other_prefix = [line.replace(cache, f"/other{cache}") for line in good]
        with self.assertRaises(_TRACE.TraceError):
            _TRACE.steps(other_prefix, cache)
        # Cross-directory rename into another directory must not be credited to `cache`.
        cross_dir = [
            good[0],
            good[1],
            good[3],
            f'100 renameat(3<{cache}>, ".rime.1.tmp", 9</other/dir>, "aa.rimecubin") = 0',
            good[5],
        ]
        with self.assertRaises(_TRACE.TraceError):
            _TRACE.steps(cross_dir, cache)
        with self.assertRaises(_TRACE.TraceError):
            _TRACE.steps(good, cache, expected=3)
        with self.assertRaises(_TRACE.TraceError):
            _TRACE.steps(good[:-4], cache)
        with self.assertRaises(_TRACE.TraceError):
            _TRACE.steps(good[:-1], cache)
        with self.assertRaises(_TRACE.TraceError):
            _TRACE.steps(good[:3], cache)
        with self.assertRaises(_TRACE.TraceError):
            _TRACE.steps([], cache)
        with self.assertRaises(_TRACE.TraceError):
            _TRACE.steps(good, "/cache/other")

    def test_dir_steps_preserves_observer_first_order_and_rejects_missing_sync(self):
        parent = "/cache"
        made = "/cache/v1"
        # Writer 100 creates `made` and pauses; writer 200 observes, syncs parent, and publishes first.
        race = [
            f'100 mkdirat(3<{parent}>, "v1", 0755) = 0',
            f'100 openat(3<{parent}>, "v1", O_RDONLY|O_DIRECTORY) = 4<{made}>',
            f'200 openat(5<{parent}>, "v1", O_RDONLY|O_DIRECTORY) = 6<{made}>',
            f'200 fsync(5<{parent}>) = 0',
            f'200 fsync(6<{made}>) = 0',
            f'100 fsync(3<{parent}>) = 0',
            f'100 fsync(4<{made}>) = 0',
            # Read-only lookup thread (opens directory only, never mutates or syncs) is ignored.
            f'300 openat(7<{parent}>, "v1", O_RDONLY|O_DIRECTORY) = 8<{made}>',
        ]
        self.assertEqual(
            _TRACE.dir_steps(race, made, made, expected=2),
            [
                ("make", "A"),
                ("observe", "B"),
                ("sync_parent", "B"),
                ("publish", "B"),
                ("sync_parent", "A"),
                ("publish", "A"),
                ("ack", "A"),
                ("ack", "B"),
            ],
        )
        with self.assertRaises(_TRACE.TraceError):
            _TRACE.dir_steps(race, made, made, expected=3)
        # Missing directory fsync on a writer that renamed a file in `made` must fail loudly.
        missing_dir_sync = [
            *race[:7],
            f'400 openat(9<{parent}>, "v1", O_RDONLY|O_DIRECTORY) = 10<{made}>',
            f'400 fsync(9<{parent}>) = 0',
            f'400 openat(10<{made}>, ".rime.2.tmp", O_WRONLY|O_CREAT|O_EXCL) = 11<{made}/.rime.2.tmp>',
            f'400 renameat(10<{made}>, ".rime.2.tmp", 10<{made}>, "bb.rimeref") = 0',
        ]
        with self.assertRaises(_TRACE.TraceError):
            _TRACE.dir_steps(missing_dir_sync, made, made)
        with self.assertRaises(_TRACE.TraceError):
            _TRACE.dir_steps([], made, made)
        with self.assertRaises(_TRACE.TraceError):
            _TRACE.dir_steps(race, "/other/v1", "/other/v1")

    def test_entry_steps_preserves_order_and_requires_file_sync_and_creation(self):
        cache = "/cache/v1"
        ref = "abcd.rimeref"
        # Writer 100 renames over `ref` and pauses; writer 200 opens `ref`, fsyncs file and dir first.
        race = [
            f'100 renameat(3<{cache}>, ".rime.1.tmp", 3<{cache}>, "{ref}") = 0',
            f'200 openat(5<{cache}>, "{ref}", O_RDONLY) = 6<{cache}/{ref}>',
            f'200 fsync(6<{cache}/{ref}>) = 0',
            f'200 fsync(5<{cache}>) = 0',
            f'100 fsync(3<{cache}>) = 0',
            # Read-only lookup opens `ref` without fsyncing file or directory: ignored.
            f'300 openat(7<{cache}>, "{ref}", O_RDONLY) = 8<{cache}/{ref}>',
        ]
        self.assertEqual(
            _TRACE.entry_steps(race, ref, cache, expected=2),
            [
                ("make", "A"),
                ("observe", "B"),
                ("sync_parent", "B"),
                ("ack", "B"),
                ("sync_parent", "A"),
                ("ack", "A"),
            ],
        )
        # Omitted or failed (EIO) observer file fsync must not fabricate a second completed publication.
        omitted_file_sync = [race[0], race[1], race[3], race[4]]
        self.assertEqual(
            _TRACE.entry_steps(omitted_file_sync, ref, cache, expected=1),
            [("make", "A"), ("sync_parent", "A"), ("ack", "A")],
        )
        with self.assertRaises(_TRACE.TraceError):
            _TRACE.entry_steps(omitted_file_sync, ref, cache, expected=2)
        failed_file_sync = [
            race[0],
            race[1],
            f'200 fsync(6<{cache}/{ref}>) = -1 EIO',
            race[3],
            race[4],
        ]
        with self.assertRaises(_TRACE.TraceError):
            _TRACE.entry_steps(failed_file_sync, ref, cache, expected=2)
        # Read-only lookup of `ref` followed by publishing an unrelated entry on that thread is ignored.
        unrelated_entry = [
            race[0],
            race[4],
            f'200 openat(5<{cache}>, "{ref}", O_RDONLY) = 6<{cache}/{ref}>',
            f'200 renameat(5<{cache}>, ".rime.2.tmp", 5<{cache}>, "other.rimeref") = 0',
            f'200 fsync(5<{cache}>) = 0',
        ]
        self.assertEqual(
            _TRACE.entry_steps(unrelated_entry, ref, cache, expected=1),
            [("make", "A"), ("sync_parent", "A"), ("ack", "A")],
        )
        # Observation without any actual creation rename must not fabricate `make`.
        observe_only = [
            f'200 openat(5<{cache}>, "{ref}", O_RDONLY) = 6<{cache}/{ref}>',
            f'200 fsync(6<{cache}/{ref}>) = 0',
            f'200 fsync(5<{cache}>) = 0',
        ]
        with self.assertRaises(_TRACE.TraceError):
            _TRACE.entry_steps(observe_only, ref, cache)
        # Missing parent sync mutation: A completes `ref`, B opens and fsyncs `ref` but omits dir fsync.
        missing_parent_sync = [
            f'100 renameat(3<{cache}>, ".rime.1.tmp", 3<{cache}>, "{ref}") = 0',
            f'100 fsync(3<{cache}>) = 0',
            f'200 openat(5<{cache}>, "{ref}", O_RDONLY) = 6<{cache}/{ref}>',
            f'200 fsync(6<{cache}/{ref}>) = 0',
        ]
        with self.assertRaises(_TRACE.TraceError):
            _TRACE.entry_steps(missing_parent_sync, ref, cache)
        with self.assertRaises(_TRACE.TraceError):
            _TRACE.entry_steps([], ref, cache)
        with self.assertRaises(_TRACE.TraceError):
            _TRACE.entry_steps(race, ref, "/cache/other")
