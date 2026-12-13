# Copyright 2020-present NAVER Corp. Under BSD 3-clause license

"""Dataset install must keep tar members inside the install directory.

A dataset index entry names an archive URL and a sha256 digest. After that
digest matches, installation extracts the archive. Member names and link
targets are chosen by whoever published the archive. Extraction must not
create or modify anything outside the install directory, including by
following a link that was itself a member of the same archive.
"""

import argparse
import hashlib
import io
import os
import os.path as path
import shutil
import stat
import sys
import tarfile
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import path_to_kapture  # noqa: F401
import yaml

TOOLS_DIR = path.abspath(path.join(path.dirname(__file__), '..', 'tools'))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import kapture_download_dataset as dataset_downloader  # noqa: E402
from kapture.converter.downloader.download import get_remote_file_size  # noqa: E402

PAYLOAD = b'kapture-archive-member-bytes'
SENTINEL_BYTES = b'preexisting-sentinel'
DATASET_NAME = 'crafted'


def _tar_bytes(members):
    """Build a gzip-compressed tar. members are (kind, name, extra) tuples.

    kind is 'file', 'dir', 'symlink', or 'hardlink'. extra is the file bytes
    or the link target. Names and targets are stored as given.
    """
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:gz') as archive:
        for kind, name, extra in members:
            info = tarfile.TarInfo(name)
            if kind == 'file':
                data = extra
                info.size = len(data)
                info.mode = 0o644
                info.type = tarfile.REGTYPE
                archive.addfile(info, io.BytesIO(data))
            elif kind == 'symlink':
                info.type = tarfile.SYMTYPE
                info.linkname = extra
                archive.addfile(info)
            elif kind == 'hardlink':
                info.type = tarfile.LNKTYPE
                info.linkname = extra
                archive.addfile(info)
            elif kind == 'dir':
                info.type = tarfile.DIRTYPE
                info.mode = 0o755
                archive.addfile(info)
            else:
                raise ValueError(kind)
    return buffer.getvalue()


class _ArchiveServer:
    """Serve one archive and answer the downloader's range probe."""

    def __init__(self, payload):
        self.payload = payload
        self.full_gets = 0
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                data = server.payload
                start = 0
                end = len(data) - 1
                status = 200
                range_header = self.headers.get('Range')
                if range_header:
                    spec = range_header.split('=', 1)[1]
                    left, _, right = spec.partition('-')
                    if left:
                        start = int(left)
                    if right:
                        end = min(int(right), len(data) - 1)
                    status = 206
                else:
                    server.full_gets += 1
                chunk = data[start:end + 1]
                self.send_response(status)
                self.send_header('Content-Length', str(len(chunk)))
                self.send_header('Content-Range', f'bytes {start}-{end}/{len(data)}')
                self.send_header('Accept-Ranges', 'bytes')
                self.end_headers()
                self.wfile.write(chunk)

            def log_message(self, format, *args):
                return

        self.httpd = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self):
        host, port = self.httpd.server_address
        return f'http://{host}:{port}/{DATASET_NAME}.tar.gz'

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


class TestDatasetArchiveExtractionPaths(unittest.TestCase):
    def _install(self, member_factory):
        """Install one index entry whose archive is built by member_factory.

        member_factory(install_dir, outside_dir, sentinel) returns tar members.
        It runs after those directories exist, so members can name them.
        """
        root = path.abspath(tempfile.mkdtemp(prefix='kapture-archive-'))
        self.addCleanup(lambda: shutil.rmtree(root, ignore_errors=True))
        install_dir = path.join(root, 'install')
        outside_dir = path.join(root, 'outside')
        os.makedirs(install_dir)
        os.makedirs(outside_dir)
        sentinel = path.join(outside_dir, 'sentinel')
        with open(sentinel, 'wb') as handle:
            handle.write(SENTINEL_BYTES)

        payload = _tar_bytes(member_factory(install_dir, outside_dir, sentinel))
        digest = hashlib.sha256(payload).hexdigest()
        server = _ArchiveServer(payload)
        self.addCleanup(server.close)
        index_path = path.join(install_dir, dataset_downloader.INDEX_FILENAME)
        with open(index_path, 'wt') as handle:
            yaml.dump({
                DATASET_NAME: {
                    'url': server.url,
                    'sha256sum': digest,
                }
            }, handle)
        outside_before = _snapshot(root, install_dir)
        args = argparse.Namespace(
            cmd='install',
            install_path=install_dir,
            dataset=[DATASET_NAME],
            force=False,
            no_cleaning=True,
        )
        raised = None
        try:
            dataset_downloader.kapture_download_dataset(args, index_path)
        except Exception as exc:
            raised = exc

        archive_path = path.join(install_dir, DATASET_NAME + '.tar.gz')
        # Size and digest are what the installer checks before it extracts.
        # If the archive never arrives intact, confinement was not exercised.
        self.assertGreaterEqual(server.full_gets, 1)
        self.assertEqual(get_remote_file_size(server.url), len(payload))
        self.assertTrue(path.isfile(archive_path))
        with open(archive_path, 'rb') as handle:
            stored = handle.read()
        self.assertEqual(len(stored), len(payload))
        self.assertEqual(hashlib.sha256(stored).hexdigest(), digest)
        return {
            'root': root,
            'install_dir': install_dir,
            'outside_dir': outside_dir,
            'sentinel': sentinel,
            'outside_before': outside_before,
            'raised': raised,
        }

    def _assert_confined(self, result):
        install_dir = result['install_dir']
        outside_now = _snapshot(result['root'], install_dir)
        self.assertEqual(
            outside_now,
            result['outside_before'],
            'extraction created or modified a path outside the install directory',
        )
        install_real = path.realpath(install_dir)
        sentinel_stat = os.lstat(result['sentinel'])
        for dirpath, dirnames, filenames in os.walk(install_dir, followlinks=False):
            for name in dirnames + filenames:
                member_path = path.join(dirpath, name)
                if path.islink(member_path):
                    resolved = path.realpath(member_path)
                    self.assertTrue(
                        _is_inside(resolved, install_real),
                        f'link {member_path} resolves outside the install directory ({resolved})',
                    )
                    continue
                info = os.lstat(member_path)
                if not stat.S_ISREG(info.st_mode):
                    continue
                self.assertFalse(
                    info.st_dev == sentinel_stat.st_dev and info.st_ino == sentinel_stat.st_ino,
                    f'{member_path} is a hard link to a file outside the install directory',
                )

    def test_regular_member_is_extracted_inside_install_directory(self):
        def members(install_dir, outside_dir, sentinel):
            del install_dir, outside_dir, sentinel
            return [('file', 'dataset/readme.txt', PAYLOAD)]

        result = self._install(members)
        self._assert_confined(result)
        extracted = path.join(result['install_dir'], 'dataset', 'readme.txt')
        self.assertTrue(path.isfile(extracted))
        with open(extracted, 'rb') as handle:
            self.assertEqual(handle.read(), PAYLOAD)
        self.assertIsNone(result['raised'])

    def test_parent_directory_member_cannot_write_outside_install_directory(self):
        def members(install_dir, outside_dir, sentinel):
            del install_dir
            outside_name = path.basename(outside_dir)
            # dataset/ is a real directory member, so the next name is not
            # blocked by a missing intermediate path. Its parent segments are
            # not a prefix of the name.
            climbed = 'dataset/' + '../' + '../' + path.join(outside_name, 'pwned')
            overwrite = path.join('..', outside_name, path.basename(sentinel))
            return [
                ('dir', 'dataset', b''),
                ('file', climbed, PAYLOAD),
                ('file', overwrite, PAYLOAD),
            ]

        self._assert_confined(self._install(members))

    def test_absolute_member_name_cannot_write_outside_install_directory(self):
        def members(install_dir, outside_dir, sentinel):
            del install_dir
            return [
                ('file', path.join(outside_dir, 'pwned'), PAYLOAD),
                ('file', sentinel, PAYLOAD),
            ]

        self._assert_confined(self._install(members))

    def test_relative_symlink_cannot_redirect_writes_outside_install_directory(self):
        def members(install_dir, outside_dir, sentinel):
            del install_dir, sentinel
            # alias/pwned has no parent segment. The earlier member makes
            # "alias" a link to the sibling directory outside the install root.
            return [
                ('symlink', 'alias', path.join('..', path.basename(outside_dir))),
                ('file', path.join('alias', 'pwned'), PAYLOAD),
            ]

        self._assert_confined(self._install(members))

    def test_absolute_symlink_cannot_redirect_writes_outside_install_directory(self):
        def members(install_dir, outside_dir, sentinel):
            del install_dir, sentinel
            return [
                ('symlink', 'alias', outside_dir),
                ('file', path.join('alias', 'pwned'), PAYLOAD),
            ]

        self._assert_confined(self._install(members))

    def test_hardlink_outside_install_directory_is_not_created(self):
        def members(install_dir, outside_dir, sentinel):
            escaped_name = path.relpath(path.join(outside_dir, 'pwned'), install_dir)
            relative_target = path.relpath(sentinel, install_dir)
            return [
                ('file', 'inside.txt', PAYLOAD),
                ('hardlink', escaped_name, 'inside.txt'),
                ('hardlink', 'linked-sentinel', sentinel),
                ('hardlink', 'linked-sentinel-relative', relative_target),
            ]

        self._assert_confined(self._install(members))


def _is_inside(candidate, root):
    if candidate == root:
        return True
    try:
        return path.commonpath([candidate, root]) == root
    except ValueError:
        return False


def _snapshot(root, install_dir):
    """Map every path outside install_dir to its link target or file bytes."""
    install_real = path.realpath(install_dir)
    recorded = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        if _is_inside(path.realpath(dirpath), install_real):
            dirnames[:] = []
            continue
        for name in list(dirnames):
            entry = path.join(dirpath, name)
            if path.islink(entry):
                recorded[entry] = ('link', os.readlink(entry))
        for name in filenames:
            entry = path.join(dirpath, name)
            if path.islink(entry):
                recorded[entry] = ('link', os.readlink(entry))
            elif path.isfile(entry):
                with open(entry, 'rb') as handle:
                    recorded[entry] = ('file', handle.read())
    return recorded


if __name__ == '__main__':
    unittest.main()
