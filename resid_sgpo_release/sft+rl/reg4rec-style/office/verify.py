import json,torch
from runtime import ROOT,CONFIG,METHODS,load_checkpoint,BASE_CHECKPOINT

def main():
 assert len(list((ROOT/'checkpoints').rglob('*.pt')))==6
 model,splits,sids,*_=load_checkpoint(BASE_CHECKPOINT)
 assert len(splits['test'])==CONFIG['test_requests']
 for method in METHODS:
  state=torch.load(ROOT/f'checkpoints/seed42/{method}.pt',map_location='cpu',weights_only=True);assert state['step']==600
 rows=json.loads((ROOT/'references/validation_search.json').read_text());selected=json.loads((ROOT/'references/selected_parameters.json').read_text())
 for method,grid in CONFIG['search_grids'].items():
  rs=[x for x in rows if x['method']==method];assert sorted(x['value'] for x in rs)==sorted(grid)
  best=max(x['validation_score'] for x in rs);tied=[x for x in rs if best-x['validation_score']<=1e-12];x=min(tied,key=lambda x:(x['value']!=CONFIG['search_tie_preferences'][method],x['value']));assert x['value']==selected[method]['value']==CONFIG['selected_coefficients'][method]
 print('Verified data loading, six checkpoints and the shared base, 24 validation settings and selected coefficients.')
if __name__=='__main__':main()
