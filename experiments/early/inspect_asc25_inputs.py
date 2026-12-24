"""Verify candidate mirror archive, safely extract, and inventory inputs unchanged."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import tarfile

ROOT = Path('/home/researcher/af3-cpu-experiment')
ARCHIVE = ROOT / 'downloads/ASC25_AF3_input.tar.gz'
EXPECTED = 'ce0aaf93e559367e974fd9d1d2ad3f71616e4851065f42696ab81c25bb19c9de'


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    checksum = digest(ARCHIVE)
    assert checksum == EXPECTED, f'Archive digest mismatch: {checksum}'
    destination = ROOT / 'asc25_candidate_inputs'
    assert not destination.exists(), 'Refusing to overwrite existing inputs'
    with tarfile.open(ARCHIVE, 'r:gz') as archive:
        members = archive.getmembers()
        total = sum(m.size for m in members)
        assert total < 2_000_000_000, 'Unexpected expanded archive size'
        names = set()
        for member in members:
            path = PurePosixPath(member.name)
            assert not path.is_absolute() and '..' not in path.parts
            assert member.isdir() or member.isfile(), 'Links/devices not allowed'
            assert member.name not in names, 'Duplicate archive path'
            names.add(member.name)
        destination.mkdir()
        archive.extractall(destination, filter='data')
    rows = []
    for path in sorted(destination.rglob('*.json')):
        data = json.loads(path.read_text())
        assert isinstance(data, dict), f'Unexpected input schema: {path}'
        chains = []
        for entity in data.get('sequences', []):
            for kind, chain in entity.items():
                chains.append(dict(kind=kind, id=chain.get('id'),
                    length=len(chain.get('sequence', '')),
                    unpaired_msa_present='unpairedMsa' in chain,
                    unpaired_msa_chars=len(chain.get('unpairedMsa') or ''),
                    unpaired_msa_records=(chain.get('unpairedMsa') or '').count('>'),
                    paired_msa_present='pairedMsa' in chain,
                    paired_msa_chars=len(chain.get('pairedMsa') or ''),
                    template_count=len(chain.get('templates') or [])))
        rows.append(dict(path=str(path.relative_to(destination)), name=data.get('name'),
                         bytes=path.stat().st_size, sha256=digest(path),
                         dialect=data.get('dialect'), version=data.get('version'),
                         seeds=data.get('modelSeeds'), chains=chains))
    rows.sort(key=lambda r: sum(c['length'] for c in r['chains']))
    report = dict(source='https://github.com/WenhaoHe02/ASC25-Optimization-for-AlphaFold3-Inference',
                  provenance='Candidate mirror; not independently matched to official original.',
                  archive_sha256=checksum, archive_bytes=ARCHIVE.stat().st_size,
                  expanded_bytes=total, json_count=len(rows), samples=rows)
    (ROOT / 'logs/asc25_input_inventory.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
