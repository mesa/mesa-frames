"""Run the same scripts on the draft and on Mesa 4; compare the log."""
import mesa, model_draft, warnings; warnings.simplefilter("ignore")
def make(base):
    class M(base):
        def __init__(s, stop_at=None): super().__init__(rng=1); s.log=[]; s.stop_at=stop_at
        def step(s):
            s.log.append((s.time, round(float(s.rng.random()),6)))
            if s.time==s.stop_at: s.stop()
        def nested(s): pass
    return M
def script(M, calls, **k):
    m=M(**k); out=[]
    for name,*a in calls:
        try: getattr(m,name)(*a); out.append("ok")
        except Exception as e: out.append(type(e).__name__)
    return m.log, m.time, m.stopped, out
S=[([("run_for",3)],{}),([("run_for",2.5),("run_for",2.5)],{}),([("run_until",0.5),("run_until",4)],{}),([("run_for",10),("run_for",1)],{"stop_at":4.0}),
   ([("step",),("run_for",1)],{}),([("run_for",2),("stop",),("run_for",1)],{}),([("run_for",0)],{}),([("run_for",float("inf"))],{}),([("run_until",3),("run_until",1)],{})]
A,B=make(mesa.Model),make(model_draft.Model)
for c,k in S:
    a,b=script(A,c,**k),script(B,c,**k); print("same" if a==b else "DIFF",c,k,"" if a==b else (a[1:],b[1:]))
