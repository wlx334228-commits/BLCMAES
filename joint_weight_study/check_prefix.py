"""Audit paired standard/fixed histories before the original stop, from saved outputs."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np

root=Path(sys.argv[1])
result=[]
for s in range(1,9):
    for r in range(1,21):
        rel=Path('tables',f'SMD{s}_run{r:02d}')
        a=pd.read_csv(root/'early'/rel/'convergence.csv')
        b=pd.read_csv(root/'fixed'/rel/'convergence.csv')
        cols=['UFE','LFE','TFE','upper_error','lower_error']
        for name,x in a.groupby('variant'):
            y=b[b.variant==name].reset_index(drop=True)
            x=x.reset_index(drop=True)
            # Standard stopping may promote the population winner in its last generation.
            # A partial budget tail similarly uses only already evaluated candidates.
            k=min(len(x),len(y))-1
            same=np.array_equal(x[cols].iloc[:k].to_numpy(),y[cols].iloc[:k].to_numpy())
            result.append((s,r,name,k,same))
out=pd.DataFrame(result,columns=['SMD','run_no','variant','compared_generations','identical'])
out.to_csv(root/'prefix_verification.csv',index=False)
expected_variants=int(sys.argv[2]) if len(sys.argv)>2 else 6
assert len(out)==8*20*expected_variants and out.identical.all(),out[~out.identical]
print('Verified',len(out),'paired trajectories and',out.compared_generations.sum(),'generation-end incumbents and counters.')
