"""Install the original NoteFall Salamander Grand Piano V3 close-mic OGG set on Windows."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
import time


SOURCE = "https://samples.notefall.app/salamander-v3-close/"
OUTPUT = Path(__file__).resolve().parents[1] / "public/samples/salamander-v3-close"
NOTES = ("C", "Cs", "D", "Ds", "E", "F", "Fs", "G", "Gs", "A", "As", "B")


def fetch(name):
    dest = OUTPUT / name
    if dest.is_file():
        with dest.open("rb") as sample:
            if sample.read(4) == b"OggS":
                return
    for attempt in range(3):
        try:
            request = Request(SOURCE + name, headers={"User-Agent": "NoteFall/0.0.1 (local sample installer)"})
            with urlopen(request, timeout=15) as response:
                data = response.read()
            if not data.startswith(b"OggS"):
                raise OSError(f"Invalid piano sample: {name}")
            with NamedTemporaryFile(dir=OUTPUT, delete=False, suffix=".part") as tmp:
                tmp.write(data)
            Path(tmp.name).replace(dest)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(0.5 * (attempt + 1))


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    names = [f"{NOTES[midi % 12]}{midi // 12 - 1}v{layer}.ogg"
             for midi in range(21, 109, 3) for layer in range(1, 17)]
    # Test connectivity before queuing the rest on a first-time offline install.
    fetch(names[0])
    with ThreadPoolExecutor(max_workers=10) as pool:
        for done, _ in enumerate(pool.map(fetch, names[1:]), 2):
            if done % 120 == 0:
                print(f"Piano samples: {done}/{len(names)}", flush=True)


if __name__ == "__main__":
    main()
