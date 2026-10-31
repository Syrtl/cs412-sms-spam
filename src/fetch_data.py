"""Download the exact UCI SMS Spam Collection archive used for this project."""
import argparse
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://archive.ics.uci.edu/static/public/228/sms%2Bspam%2Bcollection.zip"
EXPECTED_DATA_SHA256 = "7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    target = args.output / "SMSSpamCollection"
    if target.exists():
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        if digest != EXPECTED_DATA_SHA256:
            raise ValueError("Existing raw dataset has a different checksum")
        print(f"Verified existing dataset: {target}")
        return
    with urlopen(URL, timeout=60) as response:
        archive = response.read()
    with ZipFile(io.BytesIO(archive)) as zipped:
        data = zipped.read("SMSSpamCollection")
        readme = zipped.read("readme")
    if hashlib.sha256(data).hexdigest() != EXPECTED_DATA_SHA256:
        raise ValueError("UCI data changed; inspect before running the experiment")
    args.output.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    (args.output / "readme").write_bytes(readme)
    (args.output / "sms_spam_collection.zip").write_bytes(archive)
    print(f"Downloaded and verified: {target}")


if __name__ == "__main__":
    main()
