import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def valid(path, entry):
    return path.is_file() and path.stat().st_size == entry['size'] and digest(path) == entry['sha256']

def install(entry, sources, check=False, force=False):
    target = (ROOT / entry['path']).resolve()
    if not target.is_relative_to(ROOT.resolve()):
        raise ValueError('Unsafe resource path')
    if valid(target, entry):
        return
    if check:
        raise RuntimeError('Missing or different resource: ' + entry['path'])
    if target.exists() and not force:
        raise RuntimeError('Existing file differs; use --force to replace: ' + entry['path'])
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + '.part')
    try:
        local = next((Path(s) / entry['path'] for s in sources if valid(Path(s) / entry['path'], entry)), None)
        if local:
            with local.open('rb') as inp, part.open('wb') as out:
                for block in iter(lambda: inp.read(1048576), b''):
                    out.write(block)
        else:
            if not entry.get('url'):
                raise RuntimeError('Checkpoint upload must be completed before download: ' + entry['path'])
            url = quote(entry['url'], safe=':/%')
            with urlopen(Request(url, headers={'User-Agent': 'SGPO-resource-setup'}), timeout=120) as inp, part.open('wb') as out:
                for block in iter(lambda: inp.read(1048576), b''):
                    out.write(block)
        if not valid(part, entry):
            raise RuntimeError('Resource checksum mismatch: ' + entry['path'])
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment')
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--purpose', choices=['train', 'evaluate'], default='evaluate')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--source-dir', action='append', default=[])
    args = parser.parse_args()
    catalog = json.loads((ROOT / 'tools/assets.json').read_text())
    if args.list:
        print('\n'.join(catalog['experiments']))
        return
    if args.experiment:
        if args.experiment not in catalog['experiments']:
            parser.error('Unknown experiment; run --list')
        groups = catalog['experiments'][args.experiment][args.purpose]
    else:
        groups = list(catalog['groups'])
    entries = {e['path']: e for g in groups for e in catalog['groups'][g]['files']}
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda e: install(e, args.source_dir, args.check, args.force), entries.values()))
    print('Verified ' + str(len(entries)) + ' resource files.')

if __name__ == '__main__':
    main()
