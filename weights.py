#!/usr/bin/env python3
"""Download the pinned release and just the two upstream Engram shards."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(os.environ.get('DS_HOME', Path(__file__).resolve().parent / 'models')).expanduser().resolve()
QUANT = 'raulwesche/DeepSeek-V4.1-Flash-1214-EXL3-1.50bpw'
REV = 'aade6046818b0ea6482bbf5adc79e5bbc755389f'
MANIFEST = 'ee649d6134349cf01dbcdc693899ce68294177b4c145c27b9e8927315417bd6f'
BASE = 'deepseek-ai/DeepSeek-V4.1-Flash-1214'
UPSTREAM = '8108c1f477ea07125394e8be834696f6f9b13cfe'
ENGRAM = {
    'model-00047-of-00048.safetensors': 'd2f2b00b1913d0c508acee1c04051c648ce9dcf4e0328702fc5f0ed4d14dc7bf',
    'model-00048-of-00048.safetensors': '56f2a0e34e77d02ced3a9a25569283b1836dd0480faeb5c26811d9fdb70e9ead',
}
SHARDS = {f'model-{i:05d}-of-00015.safetensors' for i in range(1, 16)}


def verify(path, want):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    if h.hexdigest() != want:
        raise SystemExit(f'SHA-256 mismatch: {path}. Move the bad file aside and rerun download.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['check', 'download', 'verify'])
    mode = parser.parse_args().mode
    marker = ROOT / '.1214-verified'
    q = ROOT / 'quant'
    manifest = q / 'SHA256SUMS.txt'
    if mode != 'check':
        marker.unlink(missing_ok=True)
    if mode != 'verify':
        from huggingface_hub import HfApi, hf_hub_download
        manifest = Path(hf_hub_download(QUANT, 'SHA256SUMS.txt', revision=REV,
                                        local_dir=q if mode == 'download' else None))
    verify(manifest, MANIFEST)
    hashes = {n: digest for digest, n in (line.split() for line in manifest.read_text().splitlines())}
    if {n for n in hashes if n.endswith('.safetensors')} != SHARDS:
        raise SystemExit('Unexpected shard set')
    for repo, revision, folder, expected in [(QUANT, REV, q, hashes), (BASE, UPSTREAM, ROOT / 'engram', ENGRAM)]:
        if mode != 'verify':
            model = HfApi().model_info(repo, revision=revision, files_metadata=True, timeout=30)
            files = {s.rfilename: s for s in (model.siblings or [])}
            if model.sha != revision or not expected.keys() <= files.keys():
                raise SystemExit(f'Incomplete revision: {repo}')
            size = 0
            for name, digest in expected.items():
                if not name.endswith('.safetensors'):
                    continue
                lfs = files[name].lfs
                count = files[name].size
                if not count or not lfs or lfs.sha256 != digest:
                    raise SystemExit(f'Unexpected Hub hash: {name}')
                size += count
            print(f'{repo}: {size:,} tensor bytes, pinned Hub hashes OK')
        if mode == 'check':
            continue
        for name, digest in expected.items():
            if mode == 'download':
                hf_hub_download(repo, name, revision=revision, local_dir=folder)
            verify(folder / name, digest)
            print('Verified', name, flush=True)
    if mode != 'check':
        index = json.loads((q / 'model.safetensors.index.json').read_text())
        if set(index['weight_map'].values()) != SHARDS:
            raise SystemExit('Index does not match the release')
        marker.write_text(REV + '\n' + UPSTREAM + '\n')
        print('Ready:', ROOT)


if __name__ == '__main__':
    main()