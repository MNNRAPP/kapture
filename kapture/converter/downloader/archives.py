# Copyright 2020-present NAVER Corp. Under BSD 3-clause license

import os
import os.path as path
import tarfile
import hashlib
import logging
from typing import Dict, List, Optional

logger = logging.getLogger('downloader')

_MAX_LINK_DEPTH = 40


class UnsafeArchiveError(Exception):
    """Raised when an archive member would be extracted outside the install directory."""


def _split_member_path(name: str) -> List[str]:
    return [part for part in name.replace('\\', '/').split('/') if part not in ('', '.')]


def _is_absolute(name: str) -> bool:
    normalized = name.replace('\\', '/')
    return normalized.startswith('/') or path.isabs(name) or bool(path.splitdrive(name)[0])


def _resolve_in_archive(parts: List[str],
                        symlinks: Dict[str, str],
                        depth: int = 0) -> Optional[List[str]]:
    """
    Resolves a path relative to the install root, following the symlinks declared in the archive.

    :return: the resolved path components, or None if the path leaves the install root.
    """
    if depth > _MAX_LINK_DEPTH:
        return None
    resolved = []
    for part in parts:
        if part == '..':
            if not resolved:
                return None
            resolved.pop()
            continue
        resolved.append(part)
        target = symlinks.get('/'.join(resolved))
        if target is not None:
            if _is_absolute(target):
                return None
            resolved = _resolve_in_archive(resolved[:-1] + _split_member_path(target), symlinks, depth + 1)
            if resolved is None:
                return None
    return resolved


def _is_inside(candidate: str, root: str) -> bool:
    try:
        return path.commonpath([candidate, root]) == root
    except ValueError:
        return False


def _check_members(members: List[tarfile.TarInfo]) -> None:
    """
    Rejects any member whose name, or link target, could make extraction write outside the install root.
    Archive symlinks are resolved too, so a chain of links cannot be used to escape.
    """
    symlinks = {}
    for member in members:
        if member.issym():
            symlinks['/'.join(_split_member_path(member.name))] = member.linkname

    regular_files = set()
    for member in members:
        name = member.name
        if not (member.isreg() or member.isdir() or member.issym() or member.islnk()):
            raise UnsafeArchiveError(f'unsupported member type in archive: {name}')
        if _is_absolute(name):
            raise UnsafeArchiveError(f'absolute member name in archive: {name}')
        parts = _split_member_path(name)
        if not parts or '..' in parts:
            raise UnsafeArchiveError(f'member name leaves the install directory: {name}')
        key = '/'.join(parts)
        # members are written to their literal path, never through a link declared in the archive
        for i in range(1, len(parts)):
            if '/'.join(parts[:i]) in symlinks:
                raise UnsafeArchiveError(f'member is located below a symbolic link: {name}')

        if member.issym():
            if _is_absolute(member.linkname):
                raise UnsafeArchiveError(f'absolute symbolic link in archive: {name} -> {member.linkname}')
            if _resolve_in_archive(parts[:-1] + _split_member_path(member.linkname), symlinks) is None:
                raise UnsafeArchiveError(f'symbolic link leaves the install directory: {name} -> {member.linkname}')
        elif member.islnk():
            if _is_absolute(member.linkname):
                raise UnsafeArchiveError(f'absolute hard link in archive: {name} -> {member.linkname}')
            target_parts = _split_member_path(member.linkname)
            if '..' in target_parts or '/'.join(target_parts) not in regular_files:
                raise UnsafeArchiveError(f'hard link target is not a file of the archive: {name} -> {member.linkname}')
            regular_files.add(key)
        elif member.isreg():
            regular_files.add(key)
        if not member.isreg() and not member.islnk():
            regular_files.discard(key)


def untar_file(archive_filepath: str,
               install_dirpath: str):
    """
    Equivalent to tar -xf <archive_filepath> -C <install_dirpath>
    Refuses archives with members that would be written outside <install_dirpath>.

    :param archive_filepath: input full path to the archive file.
    :param install_dirpath: input full path to directory where to extract.
    """
    logger.debug(f'extracting\n\tfrom: {archive_filepath}\n\tto  : {install_dirpath}')
    # make sure directory exists
    os.makedirs(install_dirpath, exist_ok=True)
    install_realpath = path.realpath(install_dirpath)
    extract_kwargs = {'set_attrs': False}
    if hasattr(tarfile, 'data_filter'):
        extract_kwargs['filter'] = 'data'
    with tarfile.open(archive_filepath, 'r:*') as archive:
        members = archive.getmembers()
        _check_members(members)
        # links are created last, so no file or directory of the archive is written through them
        ordered = [m for m in members if not m.issym() and not m.islnk()]
        ordered += [m for m in members if m.islnk()]
        ordered += [m for m in members if m.issym()]
        for tarinfo in ordered:
            parts = _split_member_path(tarinfo.name)
            destination = path.join(install_realpath, *parts)
            if not _is_inside(path.realpath(path.dirname(destination)), install_realpath):
                raise UnsafeArchiveError(f'member would be extracted outside the install directory: {tarinfo.name}')
            if path.islink(destination):
                os.unlink(destination)
            if tarinfo.islnk():
                link_target = path.join(install_realpath, *_split_member_path(tarinfo.linkname))
                if path.islink(link_target) or not path.isfile(link_target) \
                        or not _is_inside(path.realpath(link_target), install_realpath):
                    raise UnsafeArchiveError(f'hard link target is not a file of the archive: {tarinfo.name}')
            archive.extract(tarinfo, path=install_realpath, **extract_kwargs)


def compute_sha256sum(archive_filepath: str):
    """
    Computes the sha256sum on the given file.

    :param archive_filepath: input full path to file.
    :return the sha256sum.
    """
    sha256_hash = hashlib.sha256()
    with open(archive_filepath, 'rb') as f:
        # Read and update hash string value in blocks of 4K
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()
