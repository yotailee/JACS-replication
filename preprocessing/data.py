"""Read only the primary multiplex tables and validate them against the study."""
import csv
import hashlib
import io
import re
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / 'datasets'


def records(name):
    with (DATASETS / name).open(encoding='utf-8-sig', newline='') as src:
        return list(csv.DictReader(src))


def id_key(s):
    return (0, int(s), s) if re.fullmatch(r'[+-]?\d+', s) else (1, s)


def rows(content):
    for line in content.decode('utf-8-sig').splitlines():
        fields = line.split()
        if not fields or fields[0].startswith(('#', '%')):
            continue
        if fields[0].lower() not in {'layerid', 'nodeid'}:
            yield fields


def ids(content):
    ordered = [parts[0] for parts in rows(content)]
    if not ordered or len(set(ordered)) != len(ordered):
        raise ValueError('Empty or duplicate ID list')
    return sorted(ordered, key=id_key)


def read_tables(handle, source):
    """Match by base name and SHA-256, independent of archive wrapper and timestamps."""
    expected = {r['member']: r for r in records('members.csv') if r['source_id'] == source}
    tables = {}
    with zipfile.ZipFile(handle) as zip_input:
        for member in zip_input.infolist():
            path = PurePosixPath(member.filename)
            key = path.name
            if '__MACOSX' in path.parts or key not in expected or member.is_dir():
                continue
            if key in tables or member.file_size != int(expected[key]['bytes']):
                raise ValueError(f'{source}: ambiguous or wrong-sized table {key}')
            content = zip_input.read(member)
            if hashlib.sha256(content).hexdigest() != expected[key]['sha256']:
                raise ValueError(f'{source}: checksum mismatch for {key}')
            tables[key] = content
    if not tables or tables.keys() != expected.keys():
        raise ValueError(f'{source}: missing primary table(s) {sorted(set(expected)-set(tables))}')
    return tables


def locate(path, spec):
    candidates = []
    for f in sorted(path.glob('*.zip')):
        if not zipfile.is_zipfile(f):
            continue
        with zipfile.ZipFile(f) as obj:
            if any(PurePosixPath(k).name == spec['file'] and '__MACOSX' not in k
                   for k in obj.namelist()):
                candidates.append(f)
    if len(candidates) > 1:
        raise ValueError(f"Multiple archives for {spec['source_id']} in {path}")
    return candidates[0] if candidates else None


def get_tables(spec, raw, fetch):
    sid = spec['source_id']
    archive = locate(raw, spec)
    if archive is None and spec['bundle']:
        archive = DATASETS / spec['bundle']
    if archive is not None:
        print('Reading', archive.name)
        return read_tables(archive, sid)
    url = spec['archive_url']
    if not fetch:
        raise FileNotFoundError(f'{sid}: put {url} in {raw} or use --fetch after reviewing the provider terms')
    if not re.fullmatch(r'https://github\.com/CoMuNeLab/[A-Za-z0-9_-]+/archive/[a-f0-9]{40}\.zip', url):
        raise ValueError(f'Unrecognized source URL for {sid}')
    print('Fetching', url)
    # Fetch only the specified revision, verify the primary tables and cache locally.
    direct = url.replace('https://github.com/', 'https://codeload.github.com/').replace('/archive/', '/zip/')[:-4]
    with urllib.request.urlopen(direct, timeout=60) as response:
        data = response.read(8_000_001)
    if len(data) > 8_000_000:
        raise ValueError('Unexpected archive size')
    tables = read_tables(io.BytesIO(data), sid)
    raw.mkdir(exist_ok=True, parents=True)
    with (raw / (sid + '.zip')).open('xb') as stream:
        stream.write(data)
    return tables
