"""Shared ZIP readback for the locally built, browser-based delivery kits."""
from pathlib import Path
from contextlib import contextmanager
import hashlib, json, tempfile, zipfile

ROOT=Path(__file__).resolve().parents[1]

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def write(path,result):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')

@contextmanager
def extract(archive):
    """Only for an archive you built yourself. Check every member before running it."""
    cache=ROOT/'.cache'
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache,prefix='readback-') as name:
        work=Path(name)
        with zipfile.ZipFile(archive) as z:
            names=z.namelist()
            if len(names)!=len(set(names)):raise ValueError('Duplicate archive entry')
            if any(not (work/p).resolve().is_relative_to(work) or '\\' in p for p in names):
                raise ValueError('Unexpected archive path')
            sums={file:digest for digest,file in (row.split('  ',1)
                    for row in z.read('SHA256SUMS').decode().splitlines())}
            if set(names)!=set(sums)|{'SHA256SUMS'}:raise ValueError('Archive manifest differs')
            z.extractall(work)
        for file,digest in sums.items():
            if sha(work/file)!=digest:raise ValueError('Content mismatch for '+file)
        yield work,dict(archive=archive.name,sha256=sha(archive),members=len(sums))

