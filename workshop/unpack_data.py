"""Restore the complete dataset using Python's standard library only."""
from pathlib import Path
import hashlib
import json
import shutil
import tempfile
import zipfile


def unpack_data(root=None):
    root = Path(root or Path(__file__).resolve().parents[1]).resolve()
    archive_root = root/'data_archive'
    manifest = json.loads((archive_root/'manifest.json').read_text())
    expected = json.loads((root/'data_checksums.json').read_text())['files']
    if all((root/'data'/item['path']).is_file() for item in expected):
        return root/'data'  # The readiness cell will check every asset hash.
    with tempfile.TemporaryFile() as joined:
        archive_hash = hashlib.sha256()
        for part in manifest['parts']:
            path = archive_root/part['path']
            content = path.read_bytes()
            if len(content) != part['bytes'] or hashlib.sha256(content).hexdigest() != part['sha256']:
                raise ValueError('Missing or changed dataset archive part: '+part['path'])
            archive_hash.update(content)
            joined.write(content)
        if archive_hash.hexdigest() != manifest['archive_sha256']:
            raise ValueError('Combined dataset archive checksum failed.')
        joined.seek(0)
        with zipfile.ZipFile(joined) as archive:
            for member in archive.infolist():
                dest = (root/member.filename).resolve()
                if not dest.is_relative_to(root/'data'):
                    raise ValueError('Unexpected path in dataset archive: '+member.filename)
            archive.extractall(root)
    return root/'data'


if __name__ == '__main__':
    print('Dataset ready:', unpack_data())
