"""Download a pinned snapshot of the Varshney 2011 connectome data."""
import hashlib
import json
import urllib.request
from pathlib import Path


def main():
    root = Path('network/celegans_varshney2011')
    raw = root / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    repository = 'lrvarshney/elegans'
    request = urllib.request.Request(
        f'https://api.github.com/repos/{repository}/commits/master',
        headers={'User-Agent': 'connectome-data-download'})
    with urllib.request.urlopen(request, timeout=60) as response:
        revision = json.load(response)['sha']
    files = []
    for name in ['ConnOrdered_040903.mat', 'NeuronTypeOrdered_040903.mat',
                 'A_sendjoint.mat', 'README.md', 'datareader.m']:
        url = f'https://raw.githubusercontent.com/{repository}/{revision}/{name}'
        with urllib.request.urlopen(url, timeout=60) as response:
            content = response.read()
        (raw/name).write_bytes(content)
        files.append({'file':name,'url':url,'bytes':len(content),
                      'sha256':hashlib.sha256(content).hexdigest()})
        print(name, len(content), flush=True)
    (root/'source.json').write_text(json.dumps({
        'repository':repository,'revision':revision,'files':files,
        'citation':'Varshney et al. (2011), Structural properties of the Caenorhabditis elegans neuronal network, doi:10.1371/journal.pcbi.1001066',
        'hub_reference':'Towlson et al. (2013), doi:10.1523/JNEUROSCI.3784-12.2013',
    }, indent=2), encoding='utf-8')
    print('Saved:',root.resolve())


if __name__ == '__main__':
    main()
