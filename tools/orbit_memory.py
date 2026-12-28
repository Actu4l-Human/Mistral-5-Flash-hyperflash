"""One bounded reclaim on an idle Spark, never a periodic cache flush."""
from pathlib import Path
import re
import socket
import subprocess
import sys


def available():
    return next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
                if line.startswith('MemAvailable:')) / 1024**2


def idle():
    def query(field):
        return subprocess.check_output(['/usr/bin/nvidia-smi', field, '--format=csv,noheader,nounits'],
                                       text=True, timeout=10).strip()
    return not query('--query-compute-apps=pid') and query('--query-gpu=utilization.gpu') == '0'


def drop_caches():
    subprocess.run(['/usr/bin/sudo', '-n', '/usr/bin/tee', '/proc/sys/vm/drop_caches'],
                   input=b'3\n', stdout=subprocess.DEVNULL, check=True, timeout=45)


def ensure(minimum):
    host = socket.gethostname()
    before = available()
    if before >= minimum:
        print(f'{host}: {before:.2f} GiB available, no reclaim needed', flush=True)
        return
    if not idle():
        raise RuntimeError(f'{host}: GPU in use; refusing to drop system caches')
    drop_caches()
    after = available()
    print(f'{host}: available memory {before:.2f} -> {after:.2f} GiB after reclaim', flush=True)
    if after < minimum:
        raise RuntimeError(f'{host}: need {minimum} GiB available; no further reclaim attempted')


def check_pair(peer, expected, minimum):
    if peer != expected or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.-]*', peer):
        raise ValueError('ORBIT_RECLAIM_PEER must match the second paired Orbit hostname')
    subprocess.run(['/usr/bin/ssh', '-oBatchMode=yes', '-oStrictHostKeyChecking=yes', '-oUpdateHostKeys=no',
                    '-oForwardAgent=no', '-oClearAllForwardings=yes', '-oConnectTimeout=8', peer,
                    '/usr/bin/python3', '-IS', '-', peer, str(minimum)],
                   input=Path(__file__).read_bytes(), timeout=90, check=True)
    ensure(minimum)


if __name__ == '__main__':
    if sys.argv[1] != socket.gethostname():
        sys.exit('SSH target is not the requested Spark')
    try:
        ensure(int(sys.argv[2]))
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
