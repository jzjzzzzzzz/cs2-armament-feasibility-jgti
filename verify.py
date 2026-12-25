"""Check integrity and selected published results. No installed dependencies."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent
REF = ROOT / 'research/jgti_revision_20261208'


def read(name):
    return json.loads((REF / name).read_text(encoding='utf-8'))


def require(condition, message):
    if not condition:
        raise SystemExit(f'Check failed: {message}')


def main():
    entries = (ROOT / 'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    for entry in entries:
        sha, name = entry.split('  ', 1)
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha, name)
    print(f'Checked {len(entries)} files.')
    e1 = read('e1_v1/summary.json')
    counts = sorted(v['queries'] for v in e1['queries'].values())
    require(counts == [57940] * 6 + [260378] * 2, 'Table III denominators')
    for setting, expected in [('dev/primary/counts', [14.06, 1.05, 0.31]),
                              ('dev/full/counts', [5.29, 0.42, 0.27])]:
        observed = [round(100 * e1['ffp'][setting][k]['estimate'], 2) for k in 'PMT']
        require(observed == expected, f'Table III: {setting}')
        print(setting, 'FFP (%) for P, M, T:', *observed)
    require(read('e1_v1/extras.json')['milp_checks'] ==
            {'residual': 2362, 'accepted_sample': 3000}, 'MILP counts')
    e2 = read('e2e3_v1/summary.json')['e2_original']['F1/feasible']['acc']
    require(round(100 * e2['estimate'], 2) == 95.24, 'B1 payer accuracy')
    e4 = read('e4_v1/winprob.json')
    require((e4['rows'], e4['rounds'], e4['series']) == (1290, 645, 30), 'E4 sample')
    require(e4['contrasts_vs_kpool']['wallet_own_minus_kpool']['ll'][0] == 0.0004,
            'E4 log-loss contrast')
    print(f'PASS: {sum(counts):,} E1 queries; B1 accuracy and E4 contrast verified.')


if __name__ == '__main__':
    main()
