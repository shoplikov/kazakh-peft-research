#!/usr/bin/env python3
"""Download every Paper 1 evaluation set and tool file at a pinned revision into data/eval/ (git-ignored).

Writes data/eval/manifest.json (sources, revisions, item counts, SHA-256 per file); its own SHA-256 is
the `eval_manifest_sha256` of every run record. FLORES+ is gated: its text stays in data/eval/ and
results/, never in git. Belebele is read by lm-evaluation-harness from the Hub; its revision is recorded
here for reference and its item counts are checked at evaluation time.
"""
from __future__ import annotations

import csv
import io
import json
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, EVAL, sha256_file, write_json, write_jsonl  # noqa: E402

KAZMMLU = ('MBZUAI/KazMMLU', '567b9e3fea223afc7d7ea98f7255c4c5b140f91a')
KAZMMLU_SUBJECTS = ['Biology', 'Chemistry', 'Geography', 'Informatics', 'Kazakh History',
                    'Kazakh Language', 'Kazakh Literature', 'Law', 'Math', 'Physics',
                    'Reading Literacy', 'World History']
FLORES = ('openlanguagedata/flores_plus', '286d1e920e5ad8cf3a5bbbb5baac111d13d082de')
FLORES_LANGS = ['eng_Latn', 'kaz_Cyrl', 'rus_Cyrl']
BELEBELE = ('facebook/belebele', '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2')
LCB_COMMIT = '0cfdbb4a64502648938c456b2fa9689968f22298'
LCB_ZIP = f'https://github.com/Cohere-Labs-Community/language-confusion/raw/{LCB_COMMIT}/test_sets.zip'
LCB_MONO = {'en': ['aya', 'okapi'], 'ru': ['dolly']}  # every monolingual en/ru set in the release
GLOTLID = ('cis-lmu/glotlid', 'model_v3.bin')
FASTTEXT_LID = 'https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin'  # LCB's LID model
APERTIUM_KAZ_DEB = ('https://apertium.projectjj.com/apt/nightly/pool/main/a/apertium-kaz/'
                    'apertium-kaz_0.1.0+g2602~95c6dd0d-1~sid1_all.deb')
APERTIUM_KAZ_SHA = '9dc2d0e7b315237692a7103f15c731b397717c05032cbe48029c6f97d9f752ae'


def hub_file(repo: str, filename: str, revision: str | None = None, repo_type: str = 'dataset') -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo, filename, repo_type=repo_type, revision=revision))


def hub_sha(repo: str, filename: str, repo_type: str = 'model') -> str:
    from huggingface_hub import HfApi
    info = HfApi().model_info(repo) if repo_type == 'model' else HfApi().dataset_info(repo)
    return info.sha


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + '.part')
        with urllib.request.urlopen(url, timeout=300) as resp, tmp.open('wb') as out:
            shutil.copyfileobj(resp, out)
        tmp.rename(dest)
    return dest


def fetch_kazmmlu() -> dict:
    rows = []
    for subject in KAZMMLU_SUBJECTS:
        path = hub_file(KAZMMLU[0], f'{subject} (High School in kaz)/test.csv', KAZMMLU[1])
        with path.open(encoding='utf-8') as handle:
            for r in csv.DictReader(handle):
                options = [r[f'Option {c}'] for c in 'ABCDE']
                rows.append({'id': f"{subject}|{r['ID']}", 'subject': subject, 'question': r['Question'],
                             'options': options, 'answer': r['Answer Key'].strip()})
    write_jsonl(EVAL / 'kazmmlu_kk.jsonl', rows)
    return {'source': KAZMMLU[0], 'revision': KAZMMLU[1], 'split': 'test', 'items': len(rows),
            'subjects': KAZMMLU_SUBJECTS}


def fetch_flores() -> dict:
    counts = {}
    for lang in FLORES_LANGS:
        src = hub_file(FLORES[0], f'devtest/{lang}.jsonl', FLORES[1])
        dest = EVAL / 'flores' / f'devtest.{lang}.jsonl'
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        counts[lang] = sum(1 for _ in dest.open(encoding='utf-8'))
    return {'source': FLORES[0], 'revision': FLORES[1], 'split': 'devtest', 'items': counts,
            'note': 'gated; never commit or re-host'}


def fetch_lcb() -> dict:
    zpath = download(LCB_ZIP, CACHE / 'lcb' / f'test_sets_{LCB_COMMIT[:8]}.zip')
    rows = []
    with zipfile.ZipFile(zpath) as zf:
        for lang, sources in LCB_MONO.items():
            for source in sources:
                text = zf.read(f'test_sets/monolingual/{source}/{lang}.csv').decode('utf-8')
                for i, r in enumerate(csv.DictReader(io.StringIO(text))):
                    rows.append({'id': f'{source}-{lang}-{i}', 'source': source, 'language': lang,
                                 'prompt': r['prompt']})
    write_jsonl(EVAL / 'lcb_mono.jsonl', rows)
    return {'source': 'github.com/Cohere-Labs-Community/language-confusion', 'commit': LCB_COMMIT,
            'sets': LCB_MONO, 'items': len(rows), 'zip_sha256': sha256_file(zpath)}


def fetch_tools() -> dict:
    tools = {}
    glot = hub_file(GLOTLID[0], GLOTLID[1], repo_type='model')
    dest = CACHE / 'glotlid' / 'model_v3.bin'
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(glot, dest)
    tools['glotlid'] = {'repo': GLOTLID[0], 'file': GLOTLID[1], 'sha256': sha256_file(dest)}
    lid = download(FASTTEXT_LID, CACHE / 'fasttext' / 'lid.176.bin')
    tools['fasttext_lid176'] = {'url': FASTTEXT_LID, 'sha256': sha256_file(lid), 'use': 'LCB line-level LPR'}
    deb = download(APERTIUM_KAZ_DEB, CACHE / 'apertium' / Path(APERTIUM_KAZ_DEB).name)
    got = sha256_file(deb)
    if got != APERTIUM_KAZ_SHA:
        raise RuntimeError(f'apertium-kaz deb checksum mismatch: {got}')
    target = CACHE / 'apertium' / 'kaz.automorf.hfst'
    if not target.exists():
        extract = CACHE / 'apertium' / 'deb'
        extract.mkdir(parents=True, exist_ok=True)
        _extract_deb_member(deb, extract)
        shutil.copyfile(extract / 'usr/share/apertium/apertium-kaz/kaz.automorf.hfst', target)
    tools['apertium_kaz'] = {'url': APERTIUM_KAZ_DEB, 'deb_sha256': got, 'analyzer': 'kaz.automorf.hfst',
                             'analyzer_sha256': sha256_file(target)}
    return tools


def _extract_deb_member(deb: Path, dest: Path) -> None:
    """Unpack data.tar.* from a .deb (an ar archive) without running maintainer scripts."""
    if shutil.which('dpkg-deb'):
        subprocess.run(['dpkg-deb', '-x', str(deb), str(dest)], check=True)
        return
    data = deb.read_bytes()
    pos = 8  # skip '!<arch>\n'
    while pos < len(data):
        name = data[pos:pos + 16].decode().strip().rstrip('/')
        size = int(data[pos + 48:pos + 58].decode().strip())
        body = data[pos + 60:pos + 60 + size]
        if name.startswith('data.tar'):
            with tarfile.open(fileobj=io.BytesIO(body)) as tar:
                tar.extractall(dest, filter='data')
            return
        pos += 60 + size + (size % 2)
    raise RuntimeError('no data.tar in deb')


def main() -> None:
    EVAL.mkdir(parents=True, exist_ok=True)
    manifest = {
        'kazmmlu_kk': fetch_kazmmlu(),
        'flores_plus': fetch_flores(),
        'belebele': {'source': BELEBELE[0], 'revision_at_fetch': BELEBELE[1],
                     'configs': ['kaz_Cyrl', 'rus_Cyrl', 'eng_Latn'], 'loaded_by': 'lm-evaluation-harness'},
        'lcb_monolingual': fetch_lcb(),
        'tools': fetch_tools(),
    }
    manifest['files'] = {str(p.relative_to(EVAL)): sha256_file(p)
                         for p in sorted(EVAL.rglob('*')) if p.is_file() and p.name != 'manifest.json'}
    write_json(EVAL / 'manifest.json', manifest)
    print(json.dumps({k: v for k, v in manifest.items() if k != 'files'}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
