#!/usr/bin/env python
"""Make the self-signed certificate that lets a Quest browser run the hand teleop page.

WebXR, and with it hand tracking, only runs on a secure page. The Quest browser accepts a self-signed
certificate once its warning is accepted, so the Pi can serve HTTPS itself. The files are written
outside the repositories: the private key is not meant to be committed or copied around.

Usage:
    python make_tls_cert.py [--out ~/.config/hand_teleop/tls] [--ip <pi-ip> ...] [--days 825] [--force]

Then, from local_tools/hand_teleop:
    python run_server.py --robot none --control arm_hand --config config/quest.yaml \\
        --tls-cert ~/.config/hand_teleop/tls/cert.pem --tls-key ~/.config/hand_teleop/tls/key.pem
and in the Quest browser: https://<Pi IP>:8790/xr
"""

import argparse
import os
import socket
import subprocess
import sys
from pathlib import Path

DEFAULT_OUT = Path("~/.config/hand_teleop/tls").expanduser()


def local_addresses() -> list[str]:
    """IPv4 addresses of this machine that a browser could use, LAN first (same order as run_server.py)."""
    try:
        infos = socket.getaddrinfo(socket.gethostname(), None, family=socket.AF_INET)
    except OSError:
        return []
    addresses = {info[4][0] for info in infos if not info[4][0].startswith(("127.", "172.17."))}
    return sorted(addresses, key=lambda address: (not address.startswith("192.168."), address))


def make(out: Path, ips: list[str], days: int, force: bool) -> tuple[Path, Path]:
    cert, key = out / "cert.pem", out / "key.pem"
    if not force and (cert.exists() or key.exists()):
        raise SystemExit(f"{cert} または {key} がすでにあります。作り直すときは --force を付けてください。")
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    out.chmod(0o700)  # an existing folder keeps its old mode, so tighten it here too
    names = [f"IP:{ip}" for ip in ips] + [f"DNS:{socket.gethostname()}", "DNS:localhost"]
    result = subprocess.run(
        [
            "openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes",
            "-keyout", str(key), "-out", str(cert), "-days", str(days), "-subj", "/CN=hand-teleop",
            "-addext", "subjectAltName=" + ",".join(names),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise SystemExit(f"openssl に失敗しました:\n{result.stderr}")
    key.chmod(0o600)
    return cert, key


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="where to put cert.pem and key.pem")
    ap.add_argument("--ip", action="append", help="address the Quest will use for the Pi (default: this machine's addresses)")
    ap.add_argument("--days", type=int, default=825, help="validity of the certificate (default 825)")
    ap.add_argument("--force", action="store_true", help="replace existing files")
    args = ap.parse_args()
    ips = list(dict.fromkeys((args.ip or local_addresses() + ["127.0.0.1"])))
    cert, key = make(args.out, ips, args.days, args.force)
    print(f"証明書: {cert}\n秘密鍵: {key}\n宛先: {', '.join(ips)}")
    print(
        "\n起動（local_tools/hand_teleop から）:\n"
        f"  python run_server.py --robot none --control arm_hand --config config/quest.yaml \\\n"
        f"      --tls-cert {cert} --tls-key {key}\n"
        "Quest のブラウザで https://<Pi の IP>:8790/xr を開き、証明書の警告を受理してください。"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
