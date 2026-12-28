from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
base = root.parent
grid = {'sgpo': [1, 1.25, 1.5, 1.75, 2],
        'grpo_s': [.05, .1, .25, .5, .75],
        'gtpo': [.05, .1, .25, .5, .75],
        'aepo': [.05, .1, .2, .3, .5],
        'sapo': [1.05, 1.1, 1.25, 1.5, 2.]}
keys = [f'{m}@{k}' for m in ('Recall', 'NDCG', 'MRR') for k in (5,10,20)]
data = base/'inputs/data'
(root/'grid.json').write_text(json.dumps(grid,indent=2))

def run(args, log):
    with log.open('x') as f:
        print('START', log.stem, flush=True)
        subprocess.run([sys.executable, '-u', *map(str,args)], cwd=root, stdout=f, stderr=subprocess.STDOUT, check=True)
        print('DONE', log.stem, flush=True)

def fit(seed, method, c, search):
    name = f'seed{seed}-{method}-{c}'
    out = root/name
    prog = 'train_search' if search else 'train_final'
    args = [f'code/{prog}.py','--method',method,'--coefficient',c,'--seed',seed,
            '--positions',8,'--data',data,'--checkpoint',base/'inputs/base.pt',
            '--interval',64,'--lr','2e-5','--kl','.01','--clip','.05','--output',out]
    if not search:
        args += ['--evaluate-test']
    run(args,root/f'{name}.log')
    return out

def read(p):
    return json.loads(p.read_text())

def search_job(method,c):
    out=fit(42,method,c,True)
    row=read(out/'valid-checkpoints.json')[-1]['metrics']['exact']['all']
    return {'coefficient':c,'run':out.name,'valid':row}

if (root/'selection.json').is_file():
    selected=read(root/'selection.json')['selected']
else:
    search={m:{} for m in grid}
    with ThreadPoolExecutor(6) as pool:
        futures={pool.submit(search_job,m,c):(m,c) for m in grid for c in grid[m]}
        for f in as_completed(futures):
            m,c=futures[f]
            search[m][c]=f.result()
            (root/'partial-valid.json').write_text(json.dumps(search,indent=2))
    selected={m:max((search[m][c] for c in cs),key=lambda row:row['valid']['NDCG@10']) for m,cs in grid.items()}
    (root/'selection.json').write_text(json.dumps({'criterion':'seed 42 VALID NDCG@10','grid':search,'selected':selected},indent=2))

def test_job(seed,m):
    row=selected[m]
    if seed==42:
        target=root/f'seed42-{m}-selected-test.json'
        run(['code/eval_test.py',root/row['run']/f'{m}-step600.pt',data,target],root/f'seed42-{m}-selected-test.log')
    else:
        out=fit(seed,m,row['coefficient'],False)
        target=out/'test-final600.json'
    return seed,m,read(target)['exact']['all']

results={}
for seed in (42,43,44):
    results[seed]={'pretrain':read(base/'base-test.json')['exact']['all'],
                   **{m:read(base/'main'/f'seed{seed}-{m}'/'test-final600.json')['exact']['all'] for m in ('grpo','gspo')}}
with ThreadPoolExecutor(6) as pool:
    for seed,m,row in pool.map(lambda job:test_job(*job),[(s,m) for s in results for m in grid]):
        results[seed][m]=row
(root/'test.json').write_text(json.dumps(results,indent=2))
table=['# Industrial parallel 8×64 VALID-selected TEST','',
       'Shared seed-42 validation selection. Exact item matching, beam 20. Values are percentages.']
for seed,rows in results.items():
    table += ['',f'## Seed {seed}','','| Method | '+' | '.join(k.replace('Recall','HR') for k in keys)+' |','|---|'+'---:|'*9]
    for m,r in rows.items():
        vals=[('**{:.4f}**' if r[k]==max(x[k] for x in rows.values()) else '{:.4f}').format(100*r[k]) for k in keys]
        table.append('| '+' | '.join([m,*vals])+' |')
(root/'RESULTS.md').write_text('\n'.join(table)+'\n')
(root/'DONE').touch()
