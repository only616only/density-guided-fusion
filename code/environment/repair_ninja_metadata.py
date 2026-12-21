#!/usr/bin/env python3
"""Repair malformed Ninja 1.11.1.1 wheel headers; preserve the package binary/version."""
import base64
import csv
from email.parser import Parser
import hashlib
import importlib.metadata as metadata
import io
import json
from pathlib import Path
import sys

from pip._vendor.packaging.tags import parse_tag, sys_tags


def repaired_metadata(wheel_bytes, record_bytes, wheel_name, supported_tags):
    text = wheel_bytes.decode('utf-8')
    tags = [line[4:].strip() for line in text.splitlines() if line.startswith('Tag:')]
    if not tags:
        raise RuntimeError('No platform tags present; this is a different defect.')
    declared = {tag for value in tags for tag in parse_tag(value)}
    if declared.isdisjoint(supported_tags):
        raise RuntimeError('Wheel tags do not support this platform; do not repair metadata.')
    if Parser().parsestr(text).get_all('Tag'):
        return wheel_bytes, record_bytes, False

    # WHEEL is a header-only file; the blank separator incorrectly hides Tag headers.
    new_wheel = ('\n'.join(line for line in text.splitlines() if line.strip()) + '\n').encode()
    if Parser().parsestr(new_wheel.decode()).get_all('Tag') != tags:
        raise RuntimeError('Unexpected WHEEL format; no files changed.')
    rows = list(csv.reader(io.StringIO(record_bytes.decode())))
    matching = [row for row in rows if row and row[0] == wheel_name]
    if len(matching) != 1:
        raise RuntimeError('Cannot identify WHEEL in RECORD; no files changed.')
    digest = base64.urlsafe_b64encode(hashlib.sha256(new_wheel).digest()).rstrip(b'=').decode()
    matching[0][:] = [wheel_name, 'sha256=' + digest, str(len(new_wheel))]
    output = io.StringIO(newline='')
    csv.writer(output, lineterminator='\n').writerows(rows)
    return new_wheel, output.getvalue().encode(), True


def main():
    if len(sys.argv) != 2:
        raise SystemExit('Usage: repair_ninja_metadata.py EXISTING_LOG_DIRECTORY')
    logdir = Path(sys.argv[1])
    if not logdir.is_dir():
        raise RuntimeError('Log directory must exist.')
    dist = metadata.distribution('ninja')
    if dist.version != '1.11.1.1':
        raise RuntimeError(f'Unexpected ninja version: {dist.version}')
    files = list(dist.files or [])
    wheel_ref = next(p for p in files if str(p).endswith('.dist-info/WHEEL'))
    record_ref = next(p for p in files if str(p).endswith('.dist-info/RECORD'))
    wheel, record = dist.locate_file(wheel_ref), dist.locate_file(record_ref)
    old_wheel, old_record = wheel.read_bytes(), record.read_bytes()
    new_wheel, new_record, changed = repaired_metadata(
        old_wheel, old_record, str(wheel_ref), set(sys_tags()))
    if changed:
        (logdir / 'ninja.WHEEL.before').write_bytes(old_wheel)
        (logdir / 'ninja.RECORD.before').write_bytes(old_record)
        wheel.write_bytes(new_wheel)
        record.write_bytes(new_record)
    status = {'package': 'ninja', 'version': dist.version, 'metadata_repaired': changed,
              'binary_unchanged': True, 'wheel_path': str(wheel),
              'wheel_sha256_before': hashlib.sha256(old_wheel).hexdigest(),
              'wheel_sha256_after': hashlib.sha256(new_wheel).hexdigest()}
    (logdir / 'ninja_metadata_repair.json').write_text(json.dumps(status, indent=2) + '\n')
    print('NINJA_METADATA_REPAIRED' if changed else 'NINJA_METADATA_ALREADY_VALID')


if __name__ == '__main__':
    main()
