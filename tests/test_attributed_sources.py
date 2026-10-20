"""Offline checks for pinned inputs, bounded downloads, and verified caches."""

import hashlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import build_attributed_data as builder


class Response(io.BytesIO):
    def __init__(self, content, *, status=200, content_range=None):
        super().__init__(content)
        self.status = status
        self.headers = {} if content_range is None else {"Content-Range": content_range}
        self.read_sizes = []

    def read(self, size=-1):
        self.read_sizes.append(size)
        if size < 0:
            raise AssertionError("Downloads must use bounded reads")
        return super().read(size)


class AttributedSourceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "source.bin"
        self.content = b"known source bytes"
        self.digest = hashlib.sha256(self.content).hexdigest()

    def fetch(self, **kwargs):
        return builder.fetch(
            "https://example.invalid/source", self.path, expected_digest=self.digest, **kwargs
        )

    def test_full_download_is_verified_and_reused_without_network(self):
        response = Response(self.content)
        with patch.object(builder.urllib.request, "urlopen", return_value=response) as download:
            self.assertEqual(self.fetch(max_bytes=32), self.path)
            self.assertEqual(self.path.read_bytes(), self.content)
            self.fetch(max_bytes=32)
            download.assert_called_once()
        self.assertEqual(response.read_sizes, [33])

    def test_corrupt_cache_is_rejected_without_network_or_overwrite(self):
        corrupted = b"x" * len(self.content)
        self.path.write_bytes(corrupted)
        with patch.object(builder.urllib.request, "urlopen") as download:
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                self.fetch()
            download.assert_not_called()
        self.assertEqual(self.path.read_bytes(), corrupted)

    def test_oversized_cached_prefix_is_rejected_before_hashing(self):
        self.path.write_bytes(self.content + b"extra")
        with patch.object(builder.hashlib, "file_digest") as digest:
            with self.assertRaisesRegex(ValueError, "size mismatch"):
                self.fetch(byte_range=len(self.content))
            digest.assert_not_called()

    def test_range_download_requires_exact_requested_prefix(self):
        size = len(self.content)
        response = Response(self.content, status=206, content_range=f"bytes 0-{size - 1}/1000")
        with patch.object(builder.urllib.request, "urlopen", return_value=response) as download:
            self.fetch(byte_range=size)
            request = download.call_args.args[0]
            self.assertEqual(request.get_header("Range"), f"bytes=0-{size - 1}")
            self.assertEqual(request.get_header("Accept-encoding"), "identity")
        self.assertEqual(response.read_sizes, [size + 1])
        self.assertEqual(self.path.read_bytes(), self.content)

    def test_server_ignoring_range_is_rejected_before_body_read(self):
        response = Response(self.content * 100)
        with patch.object(builder.urllib.request, "urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "byte range"):
                self.fetch(byte_range=len(self.content))
        self.assertEqual(response.read_sizes, [])
        self.assertFalse(self.path.exists())

    def test_wrong_or_missing_content_range_is_rejected(self):
        for content_range in (None, "bytes 1-18/1000", "bytes 0-1000/1000"):
            with self.subTest(content_range=content_range):
                response = Response(self.content, status=206, content_range=content_range)
                with patch.object(builder.urllib.request, "urlopen", return_value=response):
                    with self.assertRaisesRegex(ValueError, "byte range"):
                        self.fetch(byte_range=len(self.content))
                self.assertEqual(response.read_sizes, [])
                self.assertFalse(self.path.exists())

    def test_short_range_and_wrong_digest_leave_no_cache_or_temporary(self):
        size = len(self.content)
        for content in (self.content[:-1], b"x" * size):
            with self.subTest(content=content):
                response = Response(content, status=206, content_range=f"bytes 0-{size - 1}/1000")
                with patch.object(builder.urllib.request, "urlopen", return_value=response):
                    with self.assertRaisesRegex(ValueError, "mismatch"):
                        self.fetch(byte_range=size)
                self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_oversized_response_is_bounded_and_not_cached(self):
        response = Response(self.content * 100)
        with patch.object(builder.urllib.request, "urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "byte limit"):
                self.fetch(max_bytes=8)
        self.assertEqual(response.read_sizes, [9])
        self.assertFalse(self.path.exists())

    def test_casas_md5_is_checked_for_download_and_cache(self):
        digest = hashlib.md5(self.content).hexdigest()
        with patch.object(builder.urllib.request, "urlopen", return_value=Response(self.content)):
            builder.fetch(
                "https://example.invalid/casas",
                self.path,
                expected_digest=digest,
                digest_algorithm="md5",
            )
        self.path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            builder.fetch(
                "https://example.invalid/casas",
                self.path,
                expected_digest=digest,
                digest_algorithm="md5",
            )

    def test_expected_digests_match_committed_provenance(self):
        def manifest(name):
            return json.loads((builder.OUT / name).read_text(encoding="utf-8"))["source"][
                "datasets"
            ]

        refit, casas = manifest("home_appliances.json")
        for entry in refit["files"]:
            house = int(entry["file"].removeprefix("CLEAN_House").removesuffix(".csv"))
            self.assertEqual(builder.REFIT_SHA256[house], entry["sha256_of_slice"])
        self.assertEqual(builder.CASAS_MD5, casas["files"][0]["md5"])
        air = manifest("air_quality_flags.json")[0]
        self.assertEqual(builder.BEIJING_SHA256, air["files"][0]["sha256"])
        proposals = manifest("proposal_sections.json")[0]
        self.assertEqual(builder.OGRANTS_COMMIT, proposals["repository_commit"])
        for entry in proposals["files"]:
            name = Path(entry["file"]).stem
            self.assertEqual(builder.OGRANTS_SHA256[name], entry["sha256"])
            self.assertEqual(builder.OGRANTS_URL.format(name=name), entry["url"])
            self.assertIn(builder.OGRANTS_COMMIT, entry["url"])
        requests = manifest("git_branches.json")[0]
        self.assertEqual(builder.REQUESTS_COMMIT, requests["files"][0]["commit"])

    def test_requests_generation_does_not_follow_cached_head(self):
        cache = Path(self.directory.name)
        (cache / "requests.git").mkdir()
        runner = Mock(
            side_effect=[
                SimpleNamespace(stdout=builder.REQUESTS_COMMIT),
                SimpleNamespace(stdout=""),
            ]
        )
        with (
            patch.object(builder, "CACHE", cache),
            patch.object(builder.subprocess, "run", runner),
            patch.object(builder, "write") as write,
        ):
            builder.build_git()
        self.assertEqual(runner.call_args_list[1].args[0][-1], builder.REQUESTS_COMMIT)
        self.assertNotIn("HEAD", str(runner.call_args_list))
        source = write.call_args.args[1]
        self.assertEqual(source["datasets"][0]["files"][0]["commit"], builder.REQUESTS_COMMIT)

    def test_requests_old_cache_fetches_selected_commit_not_a_moving_ref(self):
        cache = Path(self.directory.name)
        (cache / "requests.git").mkdir()
        runner = Mock(
            side_effect=[
                subprocess.CalledProcessError(1, ["git", "rev-parse"]),
                SimpleNamespace(stdout=""),
                SimpleNamespace(stdout=builder.REQUESTS_COMMIT),
                SimpleNamespace(stdout=""),
            ]
        )
        with (
            patch.object(builder, "CACHE", cache),
            patch.object(builder.subprocess, "run", runner),
            patch.object(builder, "write"),
        ):
            builder.build_git()
        self.assertEqual(
            runner.call_args_list[1].args[0][2:],
            [
                "fetch",
                "--no-tags",
                "--filter=blob:none",
                builder.REQUESTS_URL,
                builder.REQUESTS_COMMIT,
            ],
        )


if __name__ == "__main__":
    unittest.main()
