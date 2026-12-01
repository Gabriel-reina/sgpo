import argparse,concurrent.futures,subprocess,sys
from pathlib import Path
from runtime import ROOT,METHODS

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4);args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
 def run(method):
  with (out/(method+'.log')).open('w') as f:subprocess.run([sys.executable,str(ROOT/'train.py'),'--method',method,'--seed','42','--output',str(out/method),'--evaluate-test'],stdout=f,stderr=subprocess.STDOUT,check=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:list(pool.map(run,METHODS))
if __name__=='__main__':main()
