import argparse,json,torch
from pathlib import Path
from runtime import ROOT,METHODS,load_checkpoint
from resid_gr.metrics import report

def main():
 p=argparse.ArgumentParser();p.add_argument('--all',action='store_true');p.add_argument('--method',choices=METHODS);p.add_argument('--split',choices=['valid','test'],default='test');p.add_argument('--output',type=Path,required=True);args=p.parse_args()
 if not args.all and not args.method:p.error('Choose --all or --method')
 torch.set_num_threads(2);out=args.output.resolve();out.mkdir(parents=True,exist_ok=False);expected=json.loads((ROOT/'references/expected_metrics.json').read_text())
 for method in METHODS if args.all else [args.method]:
  model,splits,sids,freq,groups,trie,audit=load_checkpoint(ROOT/f'checkpoints/seed42/{method}.pt');metrics=report(model,splits[args.split],sids,trie,groups);(out/(method+'.json')).write_text(json.dumps(metrics,indent=2))
  if args.split=='test':
   for matching in expected[method]:
    for group in expected[method][matching]:
     for metric,value in expected[method][matching][group].items():assert abs(metrics[matching][group][metric]-value)<1e-12,(method,matching,group,metric)
  print(method,'evaluation completed',flush=True)
if __name__=='__main__':main()
