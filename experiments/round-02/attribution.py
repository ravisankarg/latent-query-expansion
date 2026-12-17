"""Separate gross gains from harms, using realized final rankings after scoring."""
import csv,collections
T={'nfcorpus':323,'scifact':300,'arguana':1406}
out=collections.defaultdict(lambda: [0.,0.,0,0,0])
for path in ['per_query.csv','extra_per_query.csv']:
    with open(path) as f:
        for r in csv.DictReader(f):
            ds=r['set'];m=r['method']
            if ds not in T or (path.startswith('extra') and m in ['MiniLM','Rocchio','DIFF']):continue
            u=out[m]
            change=100*int(r['delta_DIFF'])/(int(r['positives'])*3*T[ds])
            u[0]+=max(change,0);u[1]+=min(change,0)
            u[2]+=int(change>0);u[3]+=int(change<0);u[4]+=int(int(r['swaps'])>0 and change==0)
with open('attribution.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['method','positive_contribution_pp','negative_contribution_pp','net_gain_pp','improved','degraded','tied_but_changed'])
    for m,(a,b,i,j,k) in out.items():w.writerow([m,a,b,a+b,i,j,k])
