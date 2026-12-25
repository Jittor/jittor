"""What Jittor does when it fetches a third-party binary.

Three habits this pins down, each of which reached beyond Jittor itself:

* the import used to run ``ssl._create_default_https_context =
  ssl._create_unverified_context``, which disarms certificate verification for
  *every* use of stdlib ssl in the process, not just Jittor's downloads;
* ``tarfile.extractall`` follows ``../`` in member names and writes outside the
  directory it was given;
* a checksum mismatch raised but kept the corrupt file, so every later run
  recomputed the same hash of the same bytes and failed the same way.
"""

import hashlib
import io
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest import mock

from jittor_utils import manifest, misc


REPO = Path(__file__).resolve().parents[2]


class TestNoGlobalTlsDowngrade(unittest.TestCase):

    def test_the_repository_does_not_disarm_certificate_verification(self):
        offenders = []
        for path in (REPO / "python").rglob("*.py"):
            text = path.read_text(encoding="utf8", errors="replace")
            for number, line in enumerate(text.splitlines(), 1):
                if "_create_unverified_context" in line and \
                        not line.lstrip().startswith("#"):
                    offenders.append(f"{path}:{number}")
        self.assertEqual(offenders, [],
                         "a process-wide TLS downgrade is back")

    def test_importing_jittor_leaves_ssl_alone(self):
        import ssl
        import jittor  # noqa: F401
        self.assertIs(ssl._create_default_https_context,
                      ssl.create_default_context)


class TestArchiveExtraction(unittest.TestCase):

    def _tar_with_escape(self, path):
        with tarfile.open(path, "w") as tar:
            payload = b"owned"
            info = tarfile.TarInfo("../escaped.txt")
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))

    def test_a_member_cannot_write_outside_the_target(self):
        with tempfile.TemporaryDirectory() as d:
            archive = os.path.join(d, "evil.tar")
            self._tar_with_escape(archive)
            target = os.path.join(d, "target")
            os.makedirs(target)
            with tarfile.open(archive) as tar:
                try:
                    misc.safe_tar_extractall(tar, target)
                except Exception:
                    pass  # refusing outright is also a correct answer
            self.assertFalse(os.path.exists(os.path.join(d, "escaped.txt")),
                             "the archive wrote outside the target directory")


    def test_missing_filter_refuses_before_touching_the_target(self):
        archive = mock.Mock()
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "data"
            with mock.patch.object(tarfile, "data_filter", None, create=True):
                with self.assertRaisesRegex(RuntimeError, "tarfile.data_filter"):
                    misc.safe_tar_extractall(archive, target)
            archive.extractall.assert_not_called()
            self.assertFalse(target.exists())

    def test_internal_type_error_does_not_retry_or_publish_partial_files(self):
        def interrupted(*, path, members, filter):
            (Path(path) / "partial").write_bytes(b"partial")
            raise TypeError("inside extractall")

        archive = mock.Mock(errorlevel=1)
        archive.extractall.side_effect = interrupted
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(tarfile, "data_filter", mock.Mock(), create=True) as policy:
                with self.assertRaisesRegex(TypeError, "inside extractall"):
                    misc.safe_tar_extractall(archive, d)
            archive.extractall.assert_called_once()
            self.assertIs(archive.extractall.call_args[1]["filter"], policy)
            self.assertEqual(os.listdir(d), [])

    def test_a_failed_member_does_not_publish_previous_members(self):
        with tempfile.TemporaryDirectory() as d:
            archive = Path(d) / "sample.tar"
            with tarfile.open(archive, "w") as tar:
                tar.addfile(tarfile.TarInfo("first"))
                tar.addfile(tarfile.TarInfo("../outside"))
            target = Path(d) / "install"
            target.mkdir()
            with tarfile.open(archive) as tar:
                with self.assertRaises((tarfile.TarError, RuntimeError)):
                    misc.safe_tar_extractall(tar, target)
            self.assertEqual(list(target.iterdir()), [])
            self.assertFalse((Path(d) / "outside").exists())

    def test_normal_archive_preserves_unrelated_cache_entries_and_member_selection(self):
        with tempfile.TemporaryDirectory() as d:
            archive = Path(d) / "sample.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                tar.addfile(tarfile.TarInfo("lib/skipped"))
                info = tarfile.TarInfo("lib/selected")
                info.size = 2
                tar.addfile(info, io.BytesIO(b"ok"))
            cache = Path(d) / "lib"
            cache.mkdir()
            (cache / "keep").write_bytes(b"keep")
            with tarfile.open(archive) as tar:
                if hasattr(tarfile, "data_filter"):
                    misc.safe_tar_extractall(tar, d, [tar.getmember("lib/selected")])
                    self.assertEqual((cache / "selected").read_bytes(), b"ok")
                else:
                    with self.assertRaisesRegex(RuntimeError, "data_filter"):
                        misc.safe_tar_extractall(tar, d)
                    self.assertFalse((cache / "selected").exists())
            self.assertEqual((cache / "keep").read_bytes(), b"keep")
            self.assertFalse((cache / "skipped").exists())

    @unittest.skipUnless(hasattr(tarfile, "data_filter"), "requires tarfile.data_filter")
    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks are unavailable")
    def test_symlink_target_and_ancestor_chain_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            outside = base / "outside"
            outside.mkdir()
            link = base / "link"
            os.symlink(outside, link)
            archive = base / "ok.tar"
            with tarfile.open(archive, "w") as tar:
                info = tarfile.TarInfo("payload.txt")
                info.size = 2
                tar.addfile(info, io.BytesIO(b"hi"))
            for bad_target in (link, link / "nested" / "dir"):
                with self.subTest(target=str(bad_target)), tarfile.open(archive) as tar:
                    with self.assertRaisesRegex(tarfile.ExtractError, "link"):
                        misc.safe_tar_extractall(tar, bad_target)
            self.assertEqual(list(outside.iterdir()), [])

    @unittest.skipUnless(hasattr(tarfile, "data_filter"), "requires tarfile.data_filter")
    def test_publish_failure_rolls_back_overwritten_and_new_files(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            target = base / "cache"
            target.mkdir()
            existing = target / "a.txt"
            existing.write_bytes(b"original-a")
            archive = base / "update.tar"
            with tarfile.open(archive, "w") as tar:
                for name, body in (("a.txt", b"new-a"), ("b.txt", b"new-b")):
                    info = tarfile.TarInfo(name)
                    info.size = len(body)
                    tar.addfile(info, io.BytesIO(body))

            real_replace = os.replace
            calls = [0]

            def fail_second_publish(src, dst):
                calls[0] += 1
                if calls[0] == 2:
                    raise OSError("simulated publish failure")
                return real_replace(src, dst)

            with tarfile.open(archive) as tar,                  mock.patch.object(misc.os, "replace", side_effect=fail_second_publish):
                with self.assertRaisesRegex(OSError, "simulated publish failure"):
                    misc.safe_tar_extractall(tar, target)
            self.assertEqual(existing.read_bytes(), b"original-a")
            self.assertFalse((target / "b.txt").exists())


    @unittest.skipUnless(hasattr(tarfile, "data_filter"), "requires tarfile.data_filter")
    def test_rollback_failure_preserves_backups_and_reports_both_errors(self):
        import re

        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            target = base / "cache"
            target.mkdir()
            existing = target / "a.txt"
            existing.write_bytes(b"original-a")

            archive = base / "update.tar"
            with tarfile.open(archive, "w") as tar:
                for name, payload in (("a.txt", b"new-a"), ("b.txt", b"new-b")):
                    info = tarfile.TarInfo(name)
                    info.size = len(payload)
                    tar.addfile(info, io.BytesIO(payload))

            real_replace = os.replace
            target_a = str(existing)
            target_b = str(target / "b.txt")
            a_replaced = False

            def failing_publish_and_restore(src, dst):
                nonlocal a_replaced
                if dst == target_a and not a_replaced:
                    a_replaced = True
                    return real_replace(src, dst)
                if dst == target_b:
                    raise OSError("disk full during publish")
                if dst == target_a and a_replaced:
                    raise OSError("restore denied")
                return real_replace(src, dst)

            with tarfile.open(archive) as tar, mock.patch.object(
                misc.os, "replace", side_effect=failing_publish_and_restore
            ):
                with self.assertRaises(RuntimeError) as caught:
                    misc.safe_tar_extractall(tar, target)

            exc = caught.exception
            self.assertIsInstance(exc.__cause__, OSError)
            self.assertIn("disk full during publish", str(exc.__cause__))
            message = str(exc)
            self.assertIn("disk full during publish", message)
            self.assertIn("restore denied", message)
            self.assertIn("preserved backups in ", message)

            match = re.search(r"preserved backups in ([^ ]+)", message)
            self.assertIsNotNone(match, message)
            recovery_dir = Path(match.group(1))
            self.assertTrue(recovery_dir.is_dir())
            recovered_files = list(recovery_dir.iterdir())
            self.assertEqual(len(recovered_files), 1)
            self.assertEqual(recovered_files[0].read_bytes(), b"original-a")

    @unittest.skipUnless(hasattr(tarfile, "data_filter"), "requires tarfile.data_filter")
    def test_concurrent_writers_serialize_publication_and_rollback(self):
        import threading
        import time

        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            target = base / "cache"
            target.mkdir()
            (target / "a.txt").write_bytes(b"initial-a")

            def _make_tar(path, entries):
                with tarfile.open(path, "w") as tar:
                    for name, payload in entries:
                        info = tarfile.TarInfo(name)
                        info.size = len(payload)
                        tar.addfile(info, io.BytesIO(payload))

            tar_a = base / "writer_a.tar"
            tar_b = base / "writer_b.tar"
            _make_tar(tar_a, (("a.txt", b"writer-a"), ("b.txt", b"writer-a-b")))
            _make_tar(tar_b, (("a.txt", b"writer-b"), ("b.txt", b"writer-b-b")))

            real_replace = os.replace
            writer_a_in_publish = threading.Event()
            release_writer_a = threading.Event()
            events = []
            events_lock = threading.Lock()
            os_lock_contested = []

            def record(item):
                with events_lock:
                    events.append(item)

            def coordinated_replace(src, dst):
                thread_name = threading.current_thread().name
                dst_name = Path(dst).name
                if thread_name == "writer-a":
                    if dst_name == "a.txt" and "backup" not in str(src):
                        record(("a", "publish", dst_name))
                        res = real_replace(src, dst)
                        if os.name == "posix":
                            import fcntl
                            lock_path = misc._extract_publish_lock_path(str(target))
                            probe_fd = os.open(lock_path, os.O_RDWR)
                            try:
                                try:
                                    fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                                    os_lock_contested.append(False)
                                    fcntl.flock(probe_fd, fcntl.LOCK_UN)
                                except BlockingIOError:
                                    os_lock_contested.append(True)
                            finally:
                                os.close(probe_fd)
                        writer_a_in_publish.set()
                        assert release_writer_a.wait(timeout=5.0)
                        return res
                    if dst_name == "b.txt":
                        record(("a", "fail", dst_name))
                        raise OSError("writer-a publish failure")
                    if dst_name == "a.txt" and "backup" in str(src):
                        record(("a", "rollback", dst_name))
                        return real_replace(src, dst)
                elif thread_name == "writer-b":
                    record(("b", "publish", dst_name))
                return real_replace(src, dst)

            errors = {}

            def run_a():
                try:
                    with tarfile.open(tar_a) as tar:
                        misc.safe_tar_extractall(tar, target)
                except BaseException as exc:
                    errors["a"] = exc

            def run_b():
                assert writer_a_in_publish.wait(timeout=5.0)
                try:
                    with tarfile.open(tar_b) as tar:
                        misc.safe_tar_extractall(tar, target)
                except BaseException as exc:
                    errors["b"] = exc

            with mock.patch.object(misc.os, "replace", side_effect=coordinated_replace):
                t_a = threading.Thread(target=run_a, name="writer-a")
                t_b = threading.Thread(target=run_b, name="writer-b")
                t_a.start()
                t_b.start()
                self.assertTrue(writer_a_in_publish.wait(timeout=5.0))
                time.sleep(0.05)
                with events_lock:
                    self.assertFalse(any(ev[0] == "b" for ev in events), events)
                release_writer_a.set()
                t_a.join(timeout=10.0)
                t_b.join(timeout=10.0)

            self.assertIsInstance(errors.get("a"), OSError)
            self.assertNotIn("b", errors)
            if os.name == "posix":
                self.assertEqual(os_lock_contested, [True])
            a_indices = [i for i, ev in enumerate(events) if ev[0] == "a"]
            b_indices = [i for i, ev in enumerate(events) if ev[0] == "b"]
            self.assertTrue(a_indices and b_indices, events)
            self.assertLess(max(a_indices), min(b_indices), events)
            self.assertEqual((target / "a.txt").read_bytes(), b"writer-b")
            self.assertEqual((target / "b.txt").read_bytes(), b"writer-b-b")

    @unittest.skipUnless(hasattr(tarfile, "data_filter"), "requires tarfile.data_filter")
    @unittest.skipUnless(os.name == "posix", "POSIX permissions required")
    def test_two_processes_different_tmpdir_readonly_parent_share_lock(self):
        import json
        import subprocess
        from _helpers.child_process import PYTHON, child_env

        if hasattr(os, "geteuid") and os.geteuid() == 0:
            self.skipTest("root bypasses read-only directory permissions")

        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            parent = base / "readonly_parent"
            target = parent / "cache"
            target.mkdir(parents=True)
            tmp_a = base / "tmp_a"
            tmp_b = base / "tmp_b"
            tmp_a.mkdir()
            tmp_b.mkdir()
            ready_file = base / "a_ready"
            out_a = base / "out_a.json"
            out_b = base / "out_b.json"

            worker = (
                "import json, os, sys, time\n"
                "from jittor_utils import misc\n"
                "target, ready, out_path, mode = sys.argv[1:5]\n"
                "if mode == 'b':\n"
                "    deadline = time.monotonic() + 10.0\n"
                "    while not os.path.exists(ready) and time.monotonic() < deadline:\n"
                "        time.sleep(0.01)\n"
                "    assert os.path.exists(ready)\n"
                "with misc._extract_publish_lock(target) as lock_path:\n"
                "    entered = time.monotonic()\n"
                "    if mode == 'a':\n"
                "        open(ready, 'w').close()\n"
                "        time.sleep(0.25)\n"
                "    exited = time.monotonic()\n"
                "with open(out_path, 'w') as fh:\n"
                "    json.dump({'lock_path': lock_path, 'entered': entered, 'exited': exited}, fh)\n"
            )

            parent.chmod(0o555)
            try:
                proc_a = subprocess.Popen(
                    [PYTHON, "-c", worker, str(target), str(ready_file), str(out_a), "a"],
                    env=child_env({"TMPDIR": str(tmp_a)}),
                )
                proc_b = subprocess.Popen(
                    [PYTHON, "-c", worker, str(target), str(ready_file), str(out_b), "b"],
                    env=child_env({"TMPDIR": str(tmp_b)}),
                )
                self.assertEqual(proc_a.wait(timeout=15), 0)
                self.assertEqual(proc_b.wait(timeout=15), 0)
            finally:
                parent.chmod(0o755)

            res_a = json.loads(out_a.read_text(encoding="utf-8"))
            res_b = json.loads(out_b.read_text(encoding="utf-8"))
            expected_lock = str(target / ".unpack-publish.lock")
            self.assertEqual(res_a["lock_path"], expected_lock)
            self.assertEqual(res_b["lock_path"], expected_lock)
            self.assertGreaterEqual(res_b["entered"], res_a["exited"])

    @unittest.skipUnless(hasattr(tarfile, "data_filter"), "requires tarfile.data_filter")
    @unittest.skipUnless(os.name == "posix", "POSIX permissions required")
    def test_mixed_parent_permissions_writers_share_same_canonical_lock(self):
        import json
        import subprocess
        import time
        from _helpers.child_process import PYTHON, child_env

        if hasattr(os, "geteuid") and os.geteuid() == 0:
            self.skipTest("root bypasses read-only directory permissions")

        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            parent = base / "shared_parent"
            target = parent / "cache"
            target.mkdir(parents=True)
            ready_file = base / "a_ready"
            out_a = base / "out_a.json"
            out_b = base / "out_b.json"

            worker = (
                "import json, os, sys, time\n"
                "from jittor_utils import misc\n"
                "target, ready, out_path, mode = sys.argv[1:5]\n"
                "with misc._extract_publish_lock(target) as lock_path:\n"
                "    entered = time.monotonic()\n"
                "    if mode == 'a':\n"
                "        open(ready, 'w').close()\n"
                "        time.sleep(0.30)\n"
                "    exited = time.monotonic()\n"
                "with open(out_path, 'w') as fh:\n"
                "    json.dump({'lock_path': lock_path, 'entered': entered, 'exited': exited}, fh)\n"
            )

            # Writer A starts while parent is read-only (0o555); once Writer A holds
            # the lock, restore parent to writable (0o755) BEFORE starting Writer B so
            # Writer B has full parent write permission while Writer A still holds lock.
            parent.chmod(0o555)
            try:
                proc_a = subprocess.Popen(
                    [PYTHON, "-c", worker, str(target), str(ready_file), str(out_a), "a"],
                    env=child_env(),
                )
                deadline = time.monotonic() + 10.0
                while not ready_file.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(ready_file.exists(), "Writer A did not acquire lock in time")
                parent.chmod(0o755)
                proc_b = subprocess.Popen(
                    [PYTHON, "-c", worker, str(target), str(ready_file), str(out_b), "b"],
                    env=child_env(),
                )
                self.assertEqual(proc_a.wait(timeout=15), 0)
                self.assertEqual(proc_b.wait(timeout=15), 0)
            finally:
                parent.chmod(0o755)

            res_a = json.loads(out_a.read_text(encoding="utf-8"))
            res_b = json.loads(out_b.read_text(encoding="utf-8"))
            expected_lock = str(target / ".unpack-publish.lock")
            self.assertEqual(res_a["lock_path"], expected_lock)
            self.assertEqual(res_b["lock_path"], expected_lock)
            self.assertGreaterEqual(res_b["entered"], res_a["exited"])

class TestManifest(unittest.TestCase):

    def test_every_asset_has_a_url_a_name_and_a_digest(self):
        for asset in manifest.offline_assets():
            self.assertTrue(asset.url.startswith("https://"), asset)
            self.assertTrue(asset.filename, asset)
            algorithm, digest = manifest.digest_of(asset)
            if asset.key == "mnist":
                continue  # upstream publishes no checksum for these
            self.assertIn(algorithm, ("sha256", "md5"), asset)
            self.assertTrue(digest, asset)

    def test_sha256_wins_when_both_are_recorded(self):
        asset = manifest.CUTT
        self.assertTrue(asset.sha256 and asset.md5)
        self.assertEqual(manifest.digest_of(asset)[0], "sha256")

    def test_the_offline_package_covers_what_an_install_downloads(self):
        """pack_offline.py's own list was missing msvc.zip and every jtcuda."""
        names = {asset.filename for asset in manifest.offline_assets()}
        self.assertIn("msvc.zip", names)
        self.assertIn("cuda12.2_cudnn8_linux.tgz", names)
        self.assertIn(manifest.CUTT.filename, names)
        self.assertIn(manifest.NCCL.filename, names)


class TestDigestChecking(unittest.TestCase):

    def test_algorithm_is_chosen_by_length(self):
        self.assertEqual(misc.digest_algorithm("a" * 64), "sha256")
        self.assertEqual(misc.digest_algorithm("a" * 32), "md5")
        self.assertIsNone(misc.digest_algorithm(None))
        with self.assertRaises(ValueError):
            misc.digest_algorithm("abc")

    def test_a_corrupt_file_is_removed_and_reported(self):
        with tempfile.TemporaryDirectory() as d:
            payload = b"an error page, not the archive you asked for"
            source = os.path.join(d, "server.bin")
            with open(source, "wb") as f:
                f.write(payload)
            expected = hashlib.sha256(b"the real thing").hexdigest()
            with self.assertRaises(RuntimeError) as caught:
                misc.download_url_to_local(
                    Path(source).as_uri(), "downloaded.bin", d, expected)
            message = str(caught.exception)
            self.assertIn("sha256", message)
            self.assertIn(expected, message)
            self.assertFalse(os.path.exists(os.path.join(d, "downloaded.bin")))
            self.assertFalse(os.path.exists(
                os.path.join(d, "downloaded.bin.part")),
                "the partial download was left behind")

    def test_a_good_file_is_installed(self):
        with tempfile.TemporaryDirectory() as d:
            payload = b"the real thing"
            source = os.path.join(d, "server.bin")
            with open(source, "wb") as f:
                f.write(payload)
            digest = hashlib.sha256(payload).hexdigest()
            misc.download_url_to_local(
                Path(source).as_uri(), "downloaded.bin", d, digest)
            target = os.path.join(d, "downloaded.bin")
            self.assertTrue(os.path.isfile(target))
            with open(target, "rb") as f:
                self.assertEqual(f.read(), payload)
            # A second call is a no-op rather than a re-download.
            os.remove(source)
            misc.download_url_to_local(
                Path(source).as_uri(), "downloaded.bin", d, digest)


class TestMklCheckedByLoadingIt(unittest.TestCase):
    """Installing MKL used to compile *and run* an upstream example.

    On the import path, with the user's compiler, and with
    ``assert 0 == os.system(...)`` as the whole diagnostic. Loading the
    library and resolving the symbol jittor's own operators call answers the
    same question -- is this archive usable from this process -- without
    building and executing a third-party program.
    """

    def test_a_missing_library_is_named(self):
        from jittor.compile_extern import check_mkl_usable
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError) as caught:
                check_mkl_usable(d)
            self.assertIn(d, str(caught.exception))

    def test_a_library_without_the_symbol_is_rejected(self):
        from jittor.compile_extern import check_mkl_usable
        import shutil
        # Removed leniently: the probe loads the copy, a loaded object stays
        # mapped for the life of the process, and on NFS deleting it leaves a
        # `.nfs*` placeholder that makes the directory "not empty".
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        lib = os.path.join(d, "lib")
        os.makedirs(lib)
        # A real, loadable shared object that simply is not oneDNN.
        import ctypes.util
        source = ctypes.util.find_library("m")
        self.assertIsNotNone(source, "libm not found")
        found = None
        for root in ("/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu",
                     "/lib64", "/usr/lib"):
            candidate = os.path.join(root, source)
            if os.path.isfile(candidate):
                found = candidate
                break
        if found is None:
            self.skipTest("no plain shared object to stand in for oneDNN")
        shutil.copy(found, os.path.join(lib, "libmkldnn.so"))
        with self.assertRaises(RuntimeError) as caught:
            check_mkl_usable(d)
        # The probe reads the library's own version entry point first.
        self.assertIn("is not a usable oneDNN library", str(caught.exception))
        self.assertIn("missing dnnl_version", str(caught.exception))

    def test_the_real_one_passes(self):
        from jittor.compile_extern import check_mkl_usable
        import jittor_utils as jit_utils
        root = os.path.join(jit_utils.home(), ".cache", "jittor", "mkl")
        installed = [name for name in sorted(os.listdir(root))
                     if name.startswith("dnnl")
                     and os.path.isdir(os.path.join(root, name))] \
            if os.path.isdir(root) else []
        if not installed:
            self.skipTest("MKL is not installed in this cache")
        check_mkl_usable(os.path.join(root, installed[0]))


class TestCutlassIsGone(unittest.TestCase):
    """Downloaded on every CUDA machine; referenced by nothing."""

    def test_the_build_no_longer_fetches_or_sets_up_cutlass(self):
        """Unrelated mentions elsewhere (the vLLM shim names CUTLASS kernels)
        are not this: what had to go is the download and the setup hook."""
        import jittor.compile_extern as compile_extern
        for name in ("install_cutlass", "setup_cutlass", "use_cutlass",
                     "cutlass_ops"):
            self.assertFalse(hasattr(compile_extern, name),
                             f"compile_extern.{name} is back")
        source = (REPO / "python" / "jittor" / "build" / "compile_extern.py").read_text(
            encoding="utf8")
        self.assertNotIn("cutlass", source.lower())

    def test_nccl_is_not_fetched_before_the_conditions_are_checked(self):
        """The device-count and MPI checks used to come after the download."""
        source = (REPO / "python" / "jittor" / "build" / "compile_extern.py").read_text(
            encoding="utf8")
        body = source[source.index("def install_nccl("):]
        body = body[:body.index("\ndef ")]
        self.assertLess(body.index("get_device_count"),
                        body.index("download_url_to_local"))
        self.assertLess(body.index("inside_mpi"),
                        body.index("download_url_to_local"))


if __name__ == "__main__":
    unittest.main()
