"""Check recovered source bytes, notebook syntax and original run markers."""
from pathlib import Path
import ast
import hashlib
import json

ROOT = Path(__file__).resolve().parent
EXPECTED_SOURCE = {
    'core.py': '39fc1b7e530c551139bce6f8da72d8d04ec9979e33e7abb297010f86bb465ddb',
    'train.py': '685f134841eb483577fc97a3b934cc327d0582035f82fc4a32424bc7034b9368',
}
MARKERS = {
    'r13-04-shallow-pretrain-gpu.ipynb': 'R13 PRETRAIN complete 549990400',
    'r14-01-dense50-matched-gpu.ipynb': 'R14 DENSE50 complete 549990400',
    'r13-05-shallow-sft-gpu.ipynb': 'R13 SFT COMPLETE 3 6032',
    'r14-02-dense50-sft-gpu.ipynb': 'R14 DENSE50 SFT COMPLETE 3 6032',
    'r13-01-data-1b-cpu.ipynb': 'R13 DATA COMPLETE',
    'r13-03-sft-data-cpu.ipynb': 'SFT CORPUS COMPLETE',
}


def main():
    for line in (ROOT / 'SHA256SUMS').read_text().splitlines():
        digest, rel = line.split('  ', 1)
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel
    for name, digest in EXPECTED_SOURCE.items():
        raw = (ROOT / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest, name
        ast.parse(raw)
    cells = 0
    for name, marker in MARKERS.items():
        nb = json.loads((ROOT / 'notebooks' / name).read_bytes())
        outputs = []
        for cell in nb['cells']:
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']))
                cells += 1
            for out in cell.get('outputs', []):
                outputs.append(''.join(out.get('text', [])))
        assert marker in '\n'.join(outputs), name
        if 'pretrain-gpu' in name or 'matched-gpu' in name:
            for digest in EXPECTED_SOURCE.values():
                assert digest in ''.join(nb['cells'][0]['source']), name
    print(f'PASS: 2 exact source hashes, {len(MARKERS)} notebook hashes, {cells} code cells, 6 completion markers')
    print('No training or model runtime test performed.')


if __name__ == '__main__':
    main()
