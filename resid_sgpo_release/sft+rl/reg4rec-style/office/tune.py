import argparse,concurrent.futures,json,subprocess,sys
from pathlib import Path
from runtime import ROOT,CONFIG

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4);args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
 def run(method,value):
  name=method+'-'+str(value).replace('.','p');dest=out/name
  with (out/(name+'.log')).open('w') as f:subprocess.run([sys.executable,str(ROOT/'train.py'),'--method',method,'--seed','42','--coefficient',str(value),'--output',str(dest)],stdout=f,stderr=subprocess.STDOUT,check=True)
  rec=next(x for x in json.loads((dest/'valid-checkpoints.json').read_text()) if x['step']==600)
  return dict(method=method,value=value,validation_score=rec['metrics']['exact']['all']['NDCG@10'],validation_metrics=rec['metrics'])
 rows=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
  fs=[pool.submit(run,m,v) for m,vs in CONFIG['search_grids'].items() for v in vs]
  for f in concurrent.futures.as_completed(fs):rows.append(f.result());(out/'validation_search.json').write_text(json.dumps(rows,indent=2))
 selected={}
 for m in CONFIG['search_grids']:
  rs=[x for x in rows if x['method']==m];best=max(x['validation_score'] for x in rs);tied=[x for x in rs if best-x['validation_score']<=1e-12];x=min(tied,key=lambda x:(x['value']!=CONFIG['search_tie_preferences'][m],x['value']));selected[m]=dict(value=x['value'],validation_score=x['validation_score'])
 (out/'selected_parameters.json').write_text(json.dumps(selected,indent=2))
if __name__=='__main__':main()
