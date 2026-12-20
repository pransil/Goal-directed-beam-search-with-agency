import os, sys, json
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.path.insert(0,os.path.join(HERE,'..'))
from trace import Traced, lab
from ranked_search import RankedSearch
from world import make_world
def build(cfg):
    t=Traced(**make_world(**cfg),top_k=3,reassess_every=3); res=t.run()
    o=RankedSearch(**make_world(**cfg),top_k=3,reassess_every=3); ro=o.run()
    assert (res is None and ro is None) or (res.steps==ro.steps and t.active_log==o.active_log)
    idx={}; nodes=[]; active_prev=[]
    def node(raw, rnd):
        if raw in idx: return idx[raw]
        steps,state=raw
        par=-1
        if steps:
            cands=[k for k in active_prev if k[0]==steps[:-1]]
            if cands: par=idx[cands[0]]
        idx[raw]=len(nodes)
        b = state[1]
        nodes.append([par, state[0], rnd, (lab(steps[-1:]) or ['start'])[0], " ".join(lab(steps)) or "start", b])
        return idx[raw]
    rounds=[]
    for ev in t.trace:
        R=ev['round']
        rows=[]
        for x in ev['rows']:
            i=node(x['raw'],R)
            rows.append([i, round(x['pos'],5), round(x['value'],4), round(x['weight'],4), round(x['gf'],3), round(x['cf'],3),
                         None if x['prev'] is None else round(x['prev'],5)])
        drops=[[node(x['raw'],R), x['why']] for x in ev['dropped']]
        rounds.append(dict(r=R, re=ev['reassess'], rows=rows, drop=drops, done=bool(ev.get('done')), g=ev['guesses']))
        active_prev=[x['raw'] for x in ev['rows'] if x['active']]
    return dict(nodes=nodes, rounds=rounds, result=None if res is None else dict(path=" ".join(lab(res.steps)), pos=res.pos, guesses=[list(g) for g in res.guesses]))
A=build(dict(inspect_available=True))
C=build(dict(inspect_available=False,bridge_prior_ok=0.9,bridge_truth="out",reveal_at=6))
d=json.load(open(os.path.join(HERE,'data.json')))
out=dict(A=A,C=C,grid=d['grid'],robot=d['robot'])
s=json.dumps(out,separators=(',',':'))
open(os.path.join(HERE,'data2.json'),'w').write(s); print(len(s), len(A['nodes']), sum(1 for n in A['nodes'] if n[0]==-1))
# quick checks
for rd in A['rounds']:
    top=[A['nodes'][r[0]][4] for r in rd['rows'][:3]]
    print(rd['r'], rd['re'], len(rd['rows']), len(rd['drop']), sum(1 for r in rd['rows'] if r[6] is not None and abs(r[6]-r[1])>1e-9))
