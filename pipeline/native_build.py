"""Publish complete native helpers to the shared offline cache."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def shared_object(source, output, flags, *, stdlib=False):
    """Parallel builds can start from an empty directory on the same host.

    Link into a private directory on the same filesystem. Publishing with
    replace keeps a reader from seeing a truncated or unsigned shared object.
    If linking fails, the previous usable library stays in place.
    """
    output.parent.mkdir(exist_ok=True, parents=True)
    source_time = source.stat().st_mtime_ns
    if output.is_file() and output.stat().st_mtime_ns >= source_time:
        return output
    if stdlib and sys.platform=='darwin':
        sdk=subprocess.check_output(['xcrun','--show-sdk-path'],text=True).strip()
        flags=['-isysroot',sdk,'-isystem',sdk+'/usr/include/c++/v1',*flags]
    with TemporaryDirectory(prefix=output.stem + '-', dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        subprocess.run(['c++', *flags, str(source), '-o', str(staged)], check=True)
        staged.replace(output)
    return output
