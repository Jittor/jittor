# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# Maintainers:
#     Meng-Hao Guo <guomenghao1997@gmail.com>
#     Dun Liang <randonlang@gmail.com>.
#
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import os
import hashlib
import urllib.request
from tqdm import tqdm
from jittor_utils import lock, LOG
import gzip
import shutil
import sys
import contextlib
import errno
import tarfile
import tempfile
import threading
import time
import zipfile
# A directory of already-fetched third-party archives to copy from instead of
# downloading. JITTOR_OFFLINE_PATH names one directly; the `jittor_offline`
# package is the older way to ship one. Naming a directory is what lets a CI
# job, or several test sessions on one machine, share a single mirror that was
# populated once -- see `nox -s prefetch`.
jittor_offline_path = os.environ.get("JITTOR_OFFLINE_PATH") or None
if jittor_offline_path is None:
    try:
        import jittor_offline
        jittor_offline_path = os.path.dirname(jittor_offline.__file__)
    except ImportError:
        pass


def ensure_dir(dir_path):
    if not os.path.isdir(dir_path):
        os.makedirs(dir_path)

def _progress():
    pbar = tqdm(total=None,
        unit="B",
        unit_scale=True,
        unit_divisor=1024)

    def bar_update(block_num, block_size, total_size):
        """ reporthook
        @block_num: the num of downloaded data block
        @block_size: the size of data block
        @total_size: the total size of remote file
        """
        if pbar.total is None and total_size:
            pbar.total = total_size
        progress_bytes = block_num * block_size
        pbar.update(progress_bytes - pbar.n)

    return bar_update

def digest_algorithm(digest):
    """Which hash a hex string is, by length. None for "do not check"."""
    if not digest:
        return None
    if len(digest) == 64:
        return "sha256"
    if len(digest) == 32:
        return "md5"
    raise ValueError(f"unrecognised digest {digest!r}: expected 64 hex "
                     f"characters (sha256) or 32 (md5)")


def calculate_digest(file_path, algorithm="sha256", chunk_size=1024 * 1024):
    h = hashlib.new(algorithm)
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(chunk_size), b''):
            h.update(chunk)
    value = h.hexdigest()
    LOG.v(f"file {file_path} {algorithm}: {value}")
    return value


def calculate_md5(file_path, chunk_size=1024 * 1024):
    return calculate_digest(file_path, "md5", chunk_size)


def check_md5(file_path, md5, **kwargs):
    return md5 == calculate_md5(file_path, **kwargs)


def check_file_exist(file_path, digest):
    """Is this file present and does it match ``digest``?

    ``digest`` may be a SHA-256 or an MD5 hex string; which one is decided by
    its length, so callers that still pass an MD5 keep working while the
    manifest moves to SHA-256.
    """
    if not os.path.isfile(file_path):
        return False
    algorithm = digest_algorithm(digest)
    if algorithm is None:
        return True
    return digest == calculate_digest(file_path, algorithm)


def check_integrity(fpath, md5=None):
    return check_file_exist(fpath, md5)


@lock.lock_scope()
def download_url_to_local(url, filename, root_folder, digest):
    """Fetch ``url`` to ``root_folder/filename`` and verify it.

    Two things this did not use to do. It downloaded straight onto the final
    path, so an interrupted transfer left a truncated file that looked
    complete to the next run; the transfer now lands on ``<name>.part`` and is
    renamed into place only after it verifies. And a checksum mismatch raised
    but *kept* the bad file, so every later run recomputed the same hash of the
    same corrupt bytes and failed the same way -- the usual cause being a
    captive portal or proxy that returned an HTML error page.
    """
    ensure_dir(root_folder)
    file_path = os.path.join(root_folder, filename)
    if check_file_exist(file_path, digest):
        return
    if os.path.isfile(file_path):
        LOG.w(f"{file_path} does not match its recorded checksum; "
              f"removing it and fetching again")
        os.remove(file_path)
    if jittor_offline_path:
        offpath = os.path.join(jittor_offline_path, filename)
        if check_file_exist(offpath, digest):
            import shutil
            print('Using offline jittor', file_path)
            shutil.copy(offpath, file_path)
            return
    print('Downloading ' + url + ' to ' + file_path)
    part_path = file_path + ".part"
    try:
        urllib.request.urlretrieve(url, part_path, reporthook=_progress())
    except Exception as e:
        if os.path.isfile(part_path):
            os.remove(part_path)
        # Raised once, chained: printing it first as well showed every failed
        # download twice.
        raise RuntimeError(f"Download failed: {e}\nurl: {url}\npath: {file_path}") from e
    if not check_file_exist(part_path, digest):
        algorithm = digest_algorithm(digest)
        got = calculate_digest(part_path, algorithm)
        os.remove(part_path)
        raise RuntimeError(
            f"{filename} downloaded from {url} has {algorithm} {got}, "
            f"expected {digest}. The partial file has been removed. A proxy "
            f"or captive portal returning an error page is the usual cause; "
            f"check that {url} is reachable and try again.")
    os.replace(part_path, file_path)


def _is_tarxz(filename):
    return filename.endswith(".tar.xz")


def _is_tar(filename):
    return filename.endswith(".tar")


def _is_targz(filename):
    return filename.endswith(".tar.gz")


def _is_tgz(filename):
    return filename.endswith(".tgz")


def _is_gzip(filename):
    return filename.endswith(".gz") and not filename.endswith(".tar.gz")


def _is_zip(filename):
    return filename.endswith(".zip")


def _assert_no_symlink_in_chain(target):
    """Refuse extraction when target or an existing ancestor component is a symlink."""
    # macOS maps /tmp, /var, and /etc through top-level system symlinks.
    system_links = {"/tmp", "/var", "/etc"} if sys.platform == "darwin" else ()
    drive, tail = os.path.splitdrive(target)
    parts = [part for part in tail.split(os.sep) if part]
    current = (drive + os.sep) if target.startswith(drive + os.sep) else drive
    for part in parts:
        current = os.path.join(current, part)
        if current in system_links:
            continue
        if os.path.islink(current):
            raise tarfile.ExtractError(f"Refusing to extract through a link: {current}")


_PUBLISH_LOCK_NAME = ".unpack-publish.lock"


def _archive_moves(staged, target):
    """Plan the merge without traversing links left in an existing cache."""
    with os.scandir(staged) as entries:
        ordered = sorted(entries, key=lambda entry: entry.name)
    for entry in ordered:
        if entry.name == _PUBLISH_LOCK_NAME:
            raise tarfile.ExtractError(f"Refusing to overwrite archive lock file: {entry.name}")
        dest = os.path.join(target, entry.name)
        if os.path.islink(dest):
            raise tarfile.ExtractError(f"Refusing to merge through a link: {dest}")
        if not os.path.lexists(dest):
            yield entry.path, dest
        elif entry.is_dir(follow_symlinks=False) and os.path.isdir(dest):
            yield from _archive_moves(entry.path, dest)
        elif entry.is_file(follow_symlinks=False) and os.path.isfile(dest):
            yield entry.path, dest
        else:
            raise tarfile.ExtractError(f"Incompatible archive destination: {dest}")

_EXTRACT_PUBLISH_LOCKS = {}
_EXTRACT_PUBLISH_LOCKS_GUARD = threading.Lock()
_WIN_LOCK_RETRY_ERRNOS = frozenset(
    code for code in (
        getattr(errno, "EACCES", None),
        getattr(errno, "EAGAIN", None),
        getattr(errno, "EDEADLK", None),
    ) if code is not None
)
_WIN_LOCK_RETRY_WINERRORS = frozenset((33, 36))


def _extract_publish_lock_path(target):
    """Return the single canonical publish lock path for an existing ``target``."""
    return os.path.join(target, _PUBLISH_LOCK_NAME)


def _get_publish_thread_lock(lock_key):
    with _EXTRACT_PUBLISH_LOCKS_GUARD:
        thread_lock = _EXTRACT_PUBLISH_LOCKS.get(lock_key)
        if thread_lock is None:
            thread_lock = threading.Lock()
            _EXTRACT_PUBLISH_LOCKS[lock_key] = thread_lock
        return thread_lock


@contextlib.contextmanager
def _extract_publish_lock(target):
    """Serialize inspection, planning, publication, and rollback for an existing ``target``.

    Every writer targeting an existing directory uses the single canonical lock
    ``<target>/.unpack-publish.lock`` regardless of individual parent-directory
    permissions, ``TMPDIR``, or UID. After acquiring the OS lock, the opened
    descriptor's inode is re-verified against the live path so a directory
    transition can never split exclusion. Fails explicitly if shared exclusion
    cannot be established.
    """
    _assert_no_symlink_in_chain(target)
    if not os.path.isdir(target):
        raise tarfile.ExtractError(f"Archive target is not a directory: {target}")
    lock_path = _extract_publish_lock_path(target)
    open_flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_NOFOLLOW"):
        open_flags |= os.O_NOFOLLOW

    def _acquire_os_lock(fd):
        if sys.platform == "win32":
            import msvcrt
            timeout = getattr(lock, "lock_timeout", 1800.0)
            deadline = (time.monotonic() + timeout) if timeout and timeout > 0 else None
            while True:
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    return
                except OSError as win_exc:
                    retryable = (
                        win_exc.errno in _WIN_LOCK_RETRY_ERRNOS
                        or getattr(win_exc, "winerror", None) in _WIN_LOCK_RETRY_WINERRORS
                    )
                    if not retryable:
                        raise OSError(
                            win_exc.errno,
                            f"Failed to lock {lock_path}: {win_exc}",
                        ) from win_exc
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"Timed out waiting for archive publish lock {lock_path}"
                        ) from win_exc
                    time.sleep(0.01)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX)

    def _release_os_lock(fd):
        if sys.platform == "win32":
            import msvcrt
            with contextlib.suppress(OSError):
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_UN)

    # Open, lock, and verify inode identity against the live lock path so no
    # writer can hold a lock on an unlinked/replaced directory inode.
    fd = None
    thread_lock = None
    for _attempt in range(8):
        _assert_no_symlink_in_chain(target)
        if os.path.islink(lock_path):
            raise tarfile.ExtractError(f"Refusing to lock through a link: {lock_path}")
        try:
            candidate_fd = os.open(lock_path, open_flags, 0o666)
        except OSError as exc:
            raise RuntimeError(
                f"Unable to establish shared archive publish lock at {lock_path}: {exc}"
            ) from exc
        st_fd = os.fstat(candidate_fd)
        thread_key = (st_fd.st_dev, st_fd.st_ino) if st_fd.st_ino else os.path.realpath(lock_path)
        candidate_thread_lock = _get_publish_thread_lock(thread_key)
        candidate_thread_lock.acquire()
        try:
            _acquire_os_lock(candidate_fd)
        except BaseException:
            candidate_thread_lock.release()
            os.close(candidate_fd)
            raise
        try:
            st_live = os.lstat(lock_path)
        except OSError:
            st_live = None
        if st_live is not None and (
            not st_fd.st_ino or (st_live.st_dev == st_fd.st_dev and st_live.st_ino == st_fd.st_ino)
        ):
            fd = candidate_fd
            thread_lock = candidate_thread_lock
            break
        _release_os_lock(candidate_fd)
        candidate_thread_lock.release()
        os.close(candidate_fd)
    if fd is None:
        raise RuntimeError(
            f"Unable to stabilize shared archive publish lock at {lock_path}"
        )

    try:
        yield lock_path
    finally:
        try:
            _release_os_lock(fd)
        finally:
            thread_lock.release()
            os.close(fd)

def _preserve_unrecovered_backups(unrecovered, target):
    """Persist unrecovered backup files outside TemporaryDirectory auto-cleanup."""
    candidates = [target]
    parent = os.path.dirname(target)
    if parent:
        candidates.append(parent)
    candidates.append(tempfile.gettempdir())

    recovery_root = None
    last_exc = None
    for candidate in candidates:
        if not candidate or not os.path.isdir(candidate):
            continue
        try:
            recovery_root = tempfile.mkdtemp(prefix=".unpack-recovery-", dir=candidate)
            break
        except OSError as exc:
            last_exc = exc
    if recovery_root is None:
        raise last_exc or OSError("Unable to create rollback recovery directory")

    preserved = []
    for idx, (dest, saved) in enumerate(unrecovered):
        if saved is None or not os.path.lexists(saved):
            continue
        rel = os.path.relpath(dest, target)
        dst = os.path.join(recovery_root, f"{idx}_{os.path.basename(dest)}")
        try:
            os.replace(saved, dst)
        except OSError:
            shutil.copy2(saved, dst)
        preserved.append((rel, dst))
    return recovery_root, preserved


def _publish_moves_with_rollback(moves, backup_root, target):
    """Publish staged entries atomically per path, rolling back on any failure."""
    applied = []
    try:
        for idx, (source, dest) in enumerate(moves):
            if os.path.islink(dest):
                raise tarfile.ExtractError(f"Refusing to merge through a link: {dest}")
            saved = None
            if os.path.lexists(dest):
                saved = os.path.join(backup_root, str(idx))
                try:
                    os.link(dest, saved)
                except OSError:
                    shutil.copy2(dest, saved)
            os.replace(source, dest)
            applied.append((dest, saved))
    except BaseException as publish_exc:
        rollback_errors = []
        unrecovered = []
        for dest, saved in reversed(applied):
            try:
                if saved is not None:
                    os.replace(saved, dest)
                elif os.path.isdir(dest) and not os.path.islink(dest):
                    shutil.rmtree(dest)
                elif os.path.lexists(dest):
                    os.unlink(dest)
            except OSError as restore_exc:
                rollback_errors.append((dest, restore_exc))
                if saved is not None and os.path.lexists(saved):
                    unrecovered.append((dest, saved))
        if rollback_errors:
            recovery_note = ""
            if unrecovered:
                try:
                    recovery_root, preserved = _preserve_unrecovered_backups(
                        unrecovered, target
                    )
                    mapping = "; ".join(f"{rel} -> {dst}" for rel, dst in preserved)
                    recovery_note = f"; preserved backups in {recovery_root} ({mapping})"
                except OSError as preserve_exc:
                    recovery_note = f"; failed to preserve backups: {preserve_exc}"
            details = "; ".join(f"{dest}: {err}" for dest, err in rollback_errors)
            raise RuntimeError(
                f"Archive publication failed ({publish_exc}) and rollback failed for "
                f"{len(rollback_errors)} path(s): {details}{recovery_note}"
            ) from publish_exc
        raise


def safe_tar_extractall(tar, path, members=None):
    """Extract downloaded data privately, then publish only a complete extraction."""
    # Security fixes are backported independently of the Python minor version.
    # Never retry a failed filter or a TypeError with unrestricted extraction.
    data_filter = getattr(tarfile, "data_filter", None)
    if not callable(data_filter):
        raise RuntimeError(
            "Safe tar extraction requires tarfile.data_filter. "
            "Update Python to a maintenance release with extraction filters.")
    if tar.errorlevel == 0:
        raise tarfile.ExtractError("Archive extraction requires fatal filter errors")

    target = os.path.abspath(os.fspath(path))
    _assert_no_symlink_in_chain(target)

    parent = os.path.dirname(target)
    if not os.path.lexists(target):
        if parent:
            _assert_no_symlink_in_chain(parent)
            os.makedirs(parent, exist_ok=True)
        stage_parent = parent or target
    else:
        if not os.path.isdir(target):
            raise tarfile.ExtractError(f"Archive target is not a directory: {target}")
        stage_parent = target

    # Extract privately outside the publish lock. For a fresh target, publish
    # via one kernel-atomic rename (which fails with ENOTEMPTY/EEXIST if any
    # locked destination already exists). For an existing target or a lost
    # creation race, every writer serializes on the single canonical lock
    # `<target>/.unpack-publish.lock`.
    with tempfile.TemporaryDirectory(prefix=".unpack-", dir=stage_parent) as wrapper:
        stage_root = os.path.join(wrapper, "stage")
        os.mkdir(stage_root)
        tar.extractall(path=stage_root, members=members, filter=data_filter)

        if not os.path.lexists(target):
            _assert_no_symlink_in_chain(target)
            try:
                os.rename(stage_root, target)
                return
            except OSError:
                _assert_no_symlink_in_chain(target)
                if not os.path.isdir(target):
                    raise

        with _extract_publish_lock(target):
            _assert_no_symlink_in_chain(target)
            if not os.path.isdir(target):
                raise tarfile.ExtractError(f"Archive target is not a directory: {target}")
            backup_root = os.path.join(wrapper, "backup")
            os.mkdir(backup_root)
            moves = list(_archive_moves(stage_root, target))
            _publish_moves_with_rollback(moves, backup_root, target)


def extract_archive(from_path, to_path=None, remove_finished=False):
    if to_path is None:
        to_path = os.path.dirname(from_path)

    if _is_tar(from_path):
        with tarfile.open(from_path, 'r') as tar:
            safe_tar_extractall(tar, to_path)
    elif _is_targz(from_path) or _is_tgz(from_path):
        with tarfile.open(from_path, 'r:gz') as tar:
            safe_tar_extractall(tar, to_path)
    elif _is_tarxz(from_path):
        # .tar.xz archive only supported in Python 3.x
        with tarfile.open(from_path, 'r:xz') as tar:
            safe_tar_extractall(tar, to_path)
    elif _is_gzip(from_path):
        to_path = os.path.join(to_path, os.path.splitext(os.path.basename(from_path))[0])
        with open(to_path, "wb") as out_f, gzip.GzipFile(from_path) as zip_f:
            out_f.write(zip_f.read())
    elif _is_zip(from_path):
        with zipfile.ZipFile(from_path, 'r') as z:
            z.extractall(to_path)
    else:
        raise ValueError("Extraction of {} not supported".format(from_path))

    if remove_finished:
        os.remove(from_path)


def download_and_extract_archive(url, download_root, extract_root=None, filename=None,
                                 md5=None, remove_finished=False):
    # ``md5`` is kept as the parameter name for callers outside the repository;
    # any hex digest length that digest_algorithm() recognises works.
    download_root = os.path.expanduser(download_root)
    if extract_root is None:
        extract_root = download_root
    if not filename:
        filename = os.path.basename(url)

    download_url_to_local(url, filename, download_root, md5)

    archive = os.path.join(download_root, filename)
    print("Extracting {} to {}".format(archive, extract_root))
    extract_archive(archive, extract_root, remove_finished)
