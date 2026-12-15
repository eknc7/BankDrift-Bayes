from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import io

ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/"data"/"raw"
URL="https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    try:
        with urlopen(URL,timeout=30) as response:
            payload=response.read()
    except Exception as exc:
        raise SystemExit(f"UCI download failed: {exc}. Existing raw data was left unchanged.") from exc
    with ZipFile(io.BytesIO(payload)) as outer:
        nested=next((n for n in outer.namelist() if n.endswith("bank-additional.zip")),None)
        if nested is None: raise SystemExit("UCI archive did not contain bank-additional.zip")
        with ZipFile(io.BytesIO(outer.read(nested))) as inner:
            csv=next((n for n in inner.namelist() if n.endswith("bank-additional-full.csv")),None)
            names=next((n for n in inner.namelist() if n.endswith("bank-additional-names.txt")),None)
            if not csv or not names: raise SystemExit("Expected full data and data dictionary were not found")
            (DEST/"bank-additional-full.csv").write_bytes(inner.read(csv))
            (DEST/"bank-additional-names.txt").write_bytes(inner.read(names))
        (DEST/"bank-marketing-uci.zip").write_bytes(payload)
    print(f"Saved UCI Bank Marketing data and dictionary under {DEST}")


if __name__=="__main__": main()
