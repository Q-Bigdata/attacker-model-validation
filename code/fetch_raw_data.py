"""Fetch the two OWID Grapher inputs used by the replication."""

from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import Request, urlopen

BASE = 'https://ourworldindata.org/grapher/'
SERIES = {
    'terrorist-attacks-by-target': 'terrorist-attacks-by-target',
    'terrorist-attacks': 'terrorist-incidents',
}
CONTENT_TYPES = {'csv': 'text/csv', 'metadata.json': 'application/json'}


def main():
    raw_dir = Path('data/raw')
    raw_dir.mkdir(parents=True, exist_ok=True)
    sources = [(f'{slug}.{ext}', raw_dir / f'{name}.{ext}', mime)
               for slug, name in SERIES.items() for ext, mime in CONTENT_TYPES.items()]
    if all(dest.is_file() and dest.stat().st_size for _, dest, _ in sources):
        print('Using the existing OWID files in data/raw.')
        return

    # Do not overwrite a local research snapshot or leave partial downloads.
    with TemporaryDirectory(prefix='owid-', dir=raw_dir) as temp:
        downloads = []
        for endpoint, dest, mime in sources:
            url = BASE + endpoint
            request = Request(url, headers={'User-Agent': 'P05-replication/1.0 (OWID Grapher data download)'})
            print(f'Fetching {url}', flush=True)
            try:
                with urlopen(request, timeout=30) as response:
                    if response.headers.get_content_type() != mime:
                        raise SystemExit(f'Unexpected content type for {url}')
                    payload = response.read()
            except URLError as exc:
                raise SystemExit(f'Could not download {url}: {exc}') from exc
            if not payload:
                raise SystemExit(f'Empty response for {url}')
            if dest.exists() and dest.read_bytes() != payload:
                raise SystemExit(f'Existing input differs from the provider copy: {dest}. Use a fresh directory.')
            staged = Path(temp) / dest.name
            staged.write_bytes(payload)
            downloads.append((staged, dest))
        for staged, dest in downloads:
            if not dest.exists():
                staged.replace(dest)


if __name__ == '__main__':
    main()
