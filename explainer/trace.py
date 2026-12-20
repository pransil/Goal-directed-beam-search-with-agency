"""Trace RankedSearch round by round (same logic as RankedSearch._run, plus logging)."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from ranked_search import RankedSearch, Path

def lab(steps):
    out=[]
    for s in steps:
        if isinstance(s, tuple): out.append(f"assume {s[1]}={s[2]}")
        elif isinstance(s,int): out.append(f"+{s}")
        else: out.append(str(s))
    return out

class Traced(RankedSearch):
    def _run(self):
        self.trace=[]
        store = [Path(self.start, (), 1.0, self.value(self.start))]
        for rnd in range(self.budget):
            self.round = rnd
            if self.on_round: self.on_round(rnd)
            ev={"round":rnd,"reassess":False}
            before={(p.steps,p.state):p.pos for p in store}
            if rnd and rnd % self.reassess_every == 0:
                ev["reassess"]=True
                self.reassessments += 1
                if self.belief is not None: self._reassess_guesses()
                self._recheck_collapses()
                for p in store:
                    p.value = self.value(p.state)
                    p.guess_factor = self._factor(p.guesses)
                    p.collapse_factor = self._collapse_factor(p)
            low=[p for p in store if p.pos < self.min_pos]
            store = [p for p in store if p.pos >= self.min_pos]
            store.sort(key=lambda p: p.pos, reverse=True)
            cut=store[self.store_max:]
            del store[self.store_max:]
            rows=[]
            for i,p in enumerate(store):
                rows.append(dict(raw=(p.steps,p.state),steps=lab(p.steps), state=list(p.state) if isinstance(p.state,tuple) else p.state,
                    pos=p.pos, weight=p.weight, value=p.value, gf=p.guess_factor, cf=p.collapse_factor,
                    prev=before.get((p.steps,p.state)), goal=self.is_goal(p.state), active=i<self.top_k,
                    guesses=[list(g) for g in p.guesses]))
            ev["rows"]=rows
            ev["dropped"]=[dict(raw=(p.steps,p.state),steps=lab(p.steps),pos=p.pos,why="zero") for p in low]+[dict(raw=(p.steps,p.state),steps=lab(p.steps),pos=p.pos,why="cap") for p in cut]
            ev["guesses"]={f"{k[0]}={k[1]}":g.confidence for k,g in self.guesses.items()}
            self.trace.append(ev)
            if not store: return None
            self.best = store[0]
            if self.is_goal(store[0].state):
                ev["done"]=True
                return store[0]
            active, store = store[: self.top_k], store[self.top_k:]
            self.active_log.append([(p.steps, p.state) for p in active])
            self.dormant_log.append([(p.steps, p.state) for p in store])
            for parent in active:
                if self.is_goal(parent.state):
                    store.append(parent); continue
                store.extend(self._children(parent))
        goals = [p for p in store if self.is_goal(p.state)]
        return max(goals, key=lambda p: p.pos) if goals else None
