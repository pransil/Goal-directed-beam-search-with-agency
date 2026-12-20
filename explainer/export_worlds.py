import os, sys, json
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.path.insert(0,os.path.join(HERE,'..'))
from trace import Traced
from world import make_world
from bench.gridworld import make_grid
from bench.robotworld import make_layout, NODES, EDGES
t=Traced(**make_world(inspect_available=True),top_k=3,reassess_every=3); r=t.run()
c=Traced(**make_world(inspect_available=False,bridge_prior_ok=0.9,bridge_truth="out",reveal_at=6),top_k=3,reassess_every=3); rc=c.run()
g=make_grid(0)
grid=dict(n=g.n,walls=sorted(g.walls),hazard=[[k[0],k[1],v] for k,v in g.hazard.items()],doors=g.doors,prior=g.prior_open,start=g.start,goal=g.goal,
          V=round(g.V(g.start_state),3))
lay=make_layout(0)
robot=dict(nodes=NODES,edges=EDGES,north=lay.north_gap,south=lay.south_gap,pits=lay.pits,p_square=lay.p_square)
json.dump(dict(traceA=t.trace,resultA=dict(steps=[str(s) for s in r.steps],pos=r.pos,guesses=[list(x) for x in r.guesses]),
  traceC=c.trace,grid=grid,robot=robot),open(os.path.join(HERE,'data.json'),'w'))
print(r.guesses, r.pos, len(json.dumps(t.trace)), grid['V'], lay)
