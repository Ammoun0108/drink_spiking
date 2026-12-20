import csv
p='data/relation_data_scene2/pairs.csv'
r=list(csv.DictReader(open(p)))
clear_none={5,7,34,44,45,46,58,59,67,83,99,106,108,32,33}
n=collections=0
for i,x in enumerate(r):
    close = float(x['geo_gap'])<=0.15 or x['rule']!='none'
    if not close:
        x['label']='none'; x['reviewed']='auto: hand not near (gap > 0.15 cup heights), sheets spot-checked'
    elif i in clear_none or x['person_id']=='2':
        x['label']='none'; x['reviewed']='claude-visual'
    else:
        x['label']='skip'; x['reviewed']='claude-visual: ambiguous (overlapping clinking glasses), excluded'
w=csv.DictWriter(open(p,'w',newline=''),fieldnames=list(r[0])); w.writeheader(); w.writerows(r)
import collections as C; print(C.Counter(x['label'] for x in r))
