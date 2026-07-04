from pathlib import Path
import zipfile
import requests


TOOLS_DIR = Path("tools") / "udpipe"
TOOLS_DIR.mkdir(parents=True, exist_ok=True)

URL = "https://github.com/ufal/udpipe/releases/download/v1.4.0/udpipe-1.4.0-bin.zip"
ZIP_PATH = TOOLS_DIR / "udpipe-1.4.0-bin.zip"


def main() -> None:
    print("[download] UDPipe 1.4.0 binary package")
    response = requests.get(URL, timeout=120)
    response.raise_for_status()
    ZIP_PATH.write_bytes(response.content)

    print("[extract]")
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        z.extractall(TOOLS_DIR)

    print(f"[done] Extracted to {TOOLS_DIR}")

    matches = list(TOOLS_DIR.rglob("udpipe.exe"))
    print("Found udpipe.exe:")
    for m in matches:
        print(" -", m)


if __name__ == "__main__":
    main()