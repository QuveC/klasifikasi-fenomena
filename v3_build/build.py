"""Build Colab / Kaggle notebooks and a local test script from nb_src.py."""
import json, re, sys
from pathlib import Path

HERE = Path(__file__).parent
src = (HERE / 'nb_src.py').read_text(encoding='utf-8')
cells = []
for block in re.split(r'^#%% ', src, flags=re.M)[1:]:
    head, _, body = block.partition('\n')
    head = head.strip()
    kind = 'markdown' if head.startswith('md') else 'code'
    m = re.search(r'\[(\w+)\]', head)
    tag = m.group(1) if m else None
    cells.append((kind, tag, body.rstrip('\n')))


def notebook(platform: str) -> dict:
    nb_cells = []
    for kind, tag, body in cells:
        if tag is not None and tag != platform:
            continue
        lines = body.split('\n')
        source = [l + '\n' for l in lines[:-1]] + [lines[-1]]
        c = {'cell_type': kind, 'metadata': {}, 'source': source}
        if kind == 'code':
            c.update({'execution_count': None, 'outputs': []})
        nb_cells.append(c)
    meta = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python'}}
    if platform == 'colab':
        meta['accelerator'] = 'GPU'
        meta['colab'] = {'provenance': [], 'gpuType': 'T4'}
    return {'cells': nb_cells, 'metadata': meta, 'nbformat': 4, 'nbformat_minor': 5}


out = HERE.parent / 'v3_notebooks'
out.mkdir(exist_ok=True)
for plat, name in (('colab', 'Datavidia_Task2_Notebook_v3_Colab.ipynb'), ('kaggle', 'Datavidia_Task2_Notebook_v3_Kaggle.ipynb')):
    (out / name).write_text(json.dumps(notebook(plat), indent=1, ensure_ascii=False), encoding='utf-8')
    print('wrote', out / name)
local = '\n\n'.join(body for kind, tag, body in cells if kind == 'code' and tag in (None, 'local'))
(HERE / 'run_local.py').write_text(local, encoding='utf-8')
print('wrote run_local.py')
