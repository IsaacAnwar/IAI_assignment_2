"""Download the exact file linked by Moodle without replacing a different local file."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlretrieve

URL = "https://www.data.gouv.fr/api/1/datasets/r/b3a0c6d2-2a5a-45a3-81a8-9e860caf5e14"
SNAPSHOT = "https://static.data.gouv.fr/resources/demandes-de-valeurs-foncieres-geolocalisees/20261020-114721/full-2025.csv.gz"
DIGEST = "85854e21f21151e94748e6bf11657f801951854179f381b7f6abfeb9d80040a9"
target = Path(__file__).with_name("dvf.csv.gz")


def matches(path):
    return sha256(path.read_bytes()).hexdigest() == DIGEST


if __name__ == "__main__":
    if not target.exists():
        temp = target.with_suffix(".part")
        for url in [SNAPSHOT, URL]:
            try:
                urlretrieve(url, temp)
                if matches(temp):
                    temp.rename(target)
                    break
            except OSError as error:
                print(error)
        temp.unlink(missing_ok=True)
    if not target.exists() or not matches(target):
        raise SystemExit("Expected the October 2026 release of full-2025.csv.gz. See README.md.")
    print("Verified", target.name)
