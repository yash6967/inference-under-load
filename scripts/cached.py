"""Locate the two exact local wheel archives used for the December vLLM runs."""
from hashlib import sha256
from pathlib import Path
import os

pairs = [
    ("28d781d0ceff63dc16ec69ffc38a836068b8081e842774fa994ca237",
     "a29d04e07dabcd9c94362e6339eb243c1181fd73d2d0432e1ff885a520b71664"),
    ("9c0dcfdfc1e5f69919a0525329582aa26df3fa8ca4e622315fcb1262",
     "e418b5482dabd71f64622893bdbb8bf27eb30379c443b92d32af48825d9ad64c"),
]
paths = []
for key, digest in pairs:
    path = Path.home().joinpath(".cache/pip/http-v2", *key[:5], key + ".body")
    if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
        raise SystemExit("Local cache unavailable or changed. Use a compatible vLLM environment.")
    paths.append(str(path))
print(os.pathsep.join(paths))
