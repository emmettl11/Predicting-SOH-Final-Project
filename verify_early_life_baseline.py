"""Audit persistence tolerance at W=25, H=10 from the original feature arrays."""
import json
from pathlib import Path
import numpy as np

splits = json.loads(Path('dataset_split.json').read_text())
datasets = {
    'MIT': splits['test'],
    'XJTU': sorted(Path('datasets/XJTU_features').glob('*.npy')),
    'CALCE': ['datasets/CALCE_features/CX2_4_corrected.npy'],
}
passed = total = 0
for name, paths in datasets.items():
    errors = []
    for path in paths:
        d = np.load(path)
        if len(d) >= 35 and np.all(np.diff(d[:35, 4]) == 1):
            errors.append(abs(float(d[34, 0]) - float(d[24, 0])) * 100)
    n = sum(e <= 5 for e in errors)
    passed += n
    total += len(errors)
    print(f'{name}: {n}/{len(errors)} within 5 pp; max error={max(errors):.6f} pp')
print(f'Total: {passed}/{total}')
