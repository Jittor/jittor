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
import shutil
import sys
import urllib.request
from tqdm import tqdm
from jittor_utils import lock, LOG
import gzip
import tarfile
import tempfile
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


def _is_macos_system_symlink(path):
    return (
        sys.platform == "darwin"
        and path in ("/var", "/tmp", "/etc")
        and os.path.islink(path)
        and os.path.realpath(path) == "/private" + path
    )


def _check_no_symlink_chain(path):
    """Reject a symlink at ``path`` or any existing ancestor component."""
    current = os.path.abspath(path)
    while True:
        if os.path.islink(current) and not _is_macos_system_symlink(current):
            raise tarfile.ExtractError(f"Refusing to extract through a symlink: {current}")
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent


def _verify_no_symlink_under(root, dest):
    """Reject any symlink component introduced under ``root`` up to ``dest``."""
    relative = os.path.relpath(dest, root)
    if relative == os.pardir or relative.startswith(os.pardir + os.path.sep):
        raise tarfile.ExtractError(f"Archive destination escapes target: {dest}")
    current = root
    for part in relative.split(os.path.sep):
        if not part or part == os.curdir:
            continue
        current = os.path.join(current, part)
        if os.path.islink(current):
            raise tarfile.ExtractError(f"Refusing to merge through a link: {current}")


def _archive_moves(staged, target):
    """Plan the merge without traversing links left in an existing cache."""
    with os.scandir(staged) as entries:
        for entry in entries:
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


def _merge_staged_transactionally(staged, target):
    """Publish staged entries into an existing directory, rolling back on any failure."""
    moves = list(_archive_moves(staged, target))
    with tempfile.TemporaryDirectory(prefix=".backup-", dir=target) as backup:
        applied = []
        try:
            for idx, (source, dest) in enumerate(moves):
                _verify_no_symlink_under(target, dest)
                backup_path = None
                if os.path.lexists(dest):
                    if os.path.islink(dest):
                        raise tarfile.ExtractError(f"Refusing to merge through a link: {dest}")
                    if os.path.isdir(dest) != os.path.isdir(source):
                        raise tarfile.ExtractError(f"Incompatible archive destination: {dest}")
                    backup_path = os.path.join(backup, f"item_{idx}")
                    os.replace(dest, backup_path)
                applied.append((dest, backup_path))
                os.replace(source, dest)
        except Exception:
            for dest, backup_path in reversed(applied):
                try:
                    if os.path.lexists(dest):
                        if os.path.isdir(dest) and not os.path.islink(dest):
                            shutil.rmtree(dest)
                        else:
                            os.unlink(dest)
                    if backup_path is not None and os.path.lexists(backup_path):
                        os.replace(backup_path, dest)
                except OSError:
                    pass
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

    target = os.path.abspath(path)
    _check_no_symlink_chain(target)
    if os.path.lexists(target) and not os.path.isdir(target):
        raise tarfile.ExtractError(f"Archive target is not a directory: {target}")

    if not os.path.lexists(target):
        parent = os.path.dirname(target)
        os.makedirs(parent, exist_ok=True)
        _check_no_symlink_chain(parent)
        staged = tempfile.mkdtemp(prefix=".unpack-", dir=parent)
        try:
            tar.extractall(path=staged, members=members, filter=data_filter)
            _check_no_symlink_chain(target)
            if not os.path.lexists(target):
                os.rename(staged, target)
                staged = None
            elif not os.path.isdir(target):
                raise tarfile.ExtractError(f"Archive target is not a directory: {target}")
            else:
                _merge_staged_transactionally(staged, target)
        finally:
            if staged is not None and os.path.exists(staged):
                shutil.rmtree(staged, ignore_errors=True)
        return

    with tempfile.TemporaryDirectory(prefix=".unpack-", dir=target) as staged:
        tar.extractall(path=staged, members=members, filter=data_filter)
        _check_no_symlink_chain(target)
        _merge_staged_transactionally(staged, target)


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
