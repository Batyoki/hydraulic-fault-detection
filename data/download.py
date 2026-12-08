"""Download the ZeMA hydraulic test-rig data (UCI #447) into data/raw/.

Pulls the original upload from Zenodo (record 1323611); the UCI copy of the
same files often drops large downloads. Resumes if interrupted.
"""
from pathlib import Path
import urllib.request
import zipfile

URL = "https://zenodo.org/api/records/1323611/files/data.zip/content"
RAW = Path(__file__).resolve().parent / "raw"
SIZE = 76_601_704


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    if (RAW / "profile.txt").exists() and (RAW / "PS1.txt").exists():
        print("already present:", RAW)
        return
    zpath = RAW / "data.zip"
    for attempt in range(20):
        have = zpath.stat().st_size if zpath.exists() else 0
        if have >= SIZE:
            break
        req = urllib.request.Request(URL, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(zpath, "ab" if have else "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
        except OSError as e:
            print(f"attempt {attempt + 1}: {e}; resuming")
    zipfile.ZipFile(zpath).extractall(RAW)
    zpath.unlink()
    print("done ->", RAW)


if __name__ == "__main__":
    main()
