"""Single round-trip efficiency; continuous-state look-ahead microgrid dispatch."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

@dataclass(frozen=True)
class Config:
    eta:float=.9
    loss_share:float=.5
    power:float=5000.
    emin:float=1200.
    emax:float=10800.
    tube:float=1200.
    scenarios:int=14
    lookahead:int=2
    terminal_value:float=1.
    fixed_daily:bool=False
    refund:bool=False
    @property
    def gain(self):return self.eta**self.loss_share
    @property
    def release(self):return self.eta**(1-self.loss_share)

def solve_lp(net,price,initial,cfg=Config(),plan=None,fixed=None,current_len=None,q1_load=None):
    """Q1 has exactly 4*T variables, no emergency variable or emergency cost."""
    net=np.atleast_2d(net);K,T=net.shape;price=np.asarray(price)
    q1=q1_load is not None;rev=plan is not None
    if q1:assert K==1 and not rev
    current_len=T if current_len is None else current_len
    nvar=(4+(0 if q1 else K)+(2 if rev and cfg.refund else 0))*T
    obj=np.zeros(nvar);obj[:T]=price
    bounds=[(0,None)]*nvar;g,r=cfg.gain,cfg.release;B=cfg.power/6
    for t in range(T):
        bounds[T+t]=(0,B);bounds[2*T+t]=(0,min(B,q1_load[t]/6) if q1 else B)
        bounds[3*T+t]=(cfg.emin,cfg.emax)
    if not q1:
        obj[4*T:(4+K)*T]=np.tile(5*price/K,K)
        obj[4*T-1]=-cfg.terminal_value*price[-min(T,24):].mean()*r
    if rev:
        if cfg.refund:
            obj[:current_len]=0
            obj[(4+K)*T:(4+K)*T+current_len]=1.5*price[:current_len]
            obj[(5+K)*T:(5+K)*T+current_len]=-.5*price[:current_len]
            for t in range(current_len,T):
                bounds[(4+K)*T+t]=(0,0);bounds[(5+K)*T+t]=(0,0)
        else:
            obj[:current_len]=1.5*price[:current_len]
            for t in range(current_len):bounds[t]=(float(plan[t]),None)
        if fixed is not None:
            for t in range(current_len):bounds[t]=(float(fixed[t]),float(fixed[t]))
    er=[];ec=[];ev=[];be=[]
    def eq(cols,vals,rhs):
        i=len(be);er.extend([i]*len(cols));ec.extend(cols);ev.extend(vals);be.append(rhs)
    for t in range(T):
        cols=[T+t,2*T+t,3*T+t];vals=[-g,1/r,1]
        if t:cols.append(3*T+t-1);vals.append(-1)
        eq(cols,vals,initial if not t else 0)
    if q1:eq([4*T-1],[1],initial)
    elif cfg.fixed_daily:
        eq([3*T+current_len-1],[1],6000.)
        if current_len<T:eq([4*T-1],[1],6000.)
    if rev and cfg.refund:
        for t in range(current_len):eq([t,(4+K)*T+t,(5+K)*T+t],[1,-1,1],plan[t])
    Aeq=coo_matrix((ev,(er,ec)),shape=(len(be),nvar)).tocsr()
    ar=[];ac=[];av=[]
    for s in range(K):
        for t in range(T):
            cols=[t,T+t,2*T+t];vals=[-1,1,-1]
            if not q1:cols.append(4*T+s*T+t);vals.append(-1)
            ar.extend([s*T+t]*len(cols));ac.extend(cols);av.extend(vals)
    Aub=coo_matrix((av,(ar,ac)),shape=(K*T,nvar)).tocsr()
    res=linprog(obj,A_ub=Aub,b_ub=-net.ravel(),A_eq=Aeq,b_eq=be,bounds=bounds,method='highs')
    if not res.success:raise RuntimeError(res.message)
    x=res.x;A=x[:T].copy();c=x[T:2*T].copy();d=x[2*T:3*T].copy()
    before=float(np.minimum(c,d).max());delta=np.minimum(c,d/cfg.eta);c-=delta;d-=cfg.eta*delta
    E=np.r_[initial,initial+np.cumsum(g*c-d/r)]
    assert max(abs(E[1:]-x[3*T:4*T]))<1e-5
    shortage=np.maximum(net-A-d+c,0)
    if q1:assert shortage.max()<1e-5
    contract=float(price@A)
    if rev:
        P=np.asarray(plan);aa=A[:current_len];pp=price[:current_len]
        contract=float(pp@P+pp@(1.5*np.maximum(aa-P,0)+(-.5 if cfg.refund else .5)*np.maximum(P-aa,0))+price[current_len:]@A[current_len:])
    expected=contract+(0 if q1 else float(5*(shortage*price).sum()/K-cfg.terminal_value*price[-min(T,24):].mean()*r*E[-1]))
    station=obj-Aeq.T@res.eqlin.marginals-Aub.T@res.ineqlin.marginals-res.lower.marginals-res.upper.marginals
    return {'A':A,'c':c,'d':d,'E':E,'expected':expected,'primal':float(max(abs(Aeq@x-be).max(),max(0,(Aub@x+net.ravel()).max()))),
            'dual':float(abs(station).max()),'simultaneous_before':before,'variables':nvar,'nit':int(res.nit)}

def control(E,A,net,nominal,cfg,load,remaining,floor=0.):
    g,r=cfg.gain,cfg.release;B=cfg.power/6
    pl=max(cfg.emin,E-min(B,load)/r);pu=min(cfg.emax,E+g*B)
    lo,hi=pl,pu;failed=False
    if cfg.fixed_daily:
        lo=max(lo,6000-remaining*g*B);hi=min(hi,6000+remaining*min(B,floor)/r)
        failed=lo>hi+1e-6
        if failed:lo,hi=pl,pu
    tl=max(lo,nominal-cfg.tube);tu=min(hi,nominal+cfg.tube)
    fallback=tl>tu+1e-8
    if fallback:tl,tu=lo,hi
    free=E+(g*(A-net) if A>=net else (A-net)/r)
    nxt=float(np.clip(free,tl,tu));c=max(nxt-E,0)/g;d=max(E-nxt,0)*r
    e=max(net+c-d-A,0);w=max(A+d-c-net,0)
    return nxt,c,d,e,w,2 if failed else int(fallback)

def simulate_day(data,bank,day,initial=6000.,cfg=Config(),updates=(),use_pv=False,floating=False,known_price=False):
    real_price=data['price'][day] if floating else data['one'][:,0]
    predicted=bank.price[day].copy() if floating else np.tile(real_price,2)
    if floating and known_price:predicted[:144]=real_price
    n=(data['load'][day]-data['pv'][day])/6
    history=data['load'][:day].ravel()[1:];floor=.8*history.min()/6 if len(history) else 0.
    end=144*cfg.lookahead
    def optimize_at(start,kind,plan=None,fixed=None):
        nets=bank.scenarios(day,kind,start,cfg.scenarios,cfg.lookahead)
        p=predicted[start:end].copy()
        if floating:p[0]=real_price[start]  # observed price at the issue time, no future price
        return solve_lp(nets,p,initial if start==0 else E[start],cfg,plan,fixed,144-start)
    sol=optimize_at(0,1 if use_pv else 0)
    P=sol['A'][:144].copy();A=P.copy();nominal=sol['E'][:145].copy()
    E=np.zeros(145);E[0]=initial
    values={key:np.zeros(144) for key in ['c','d','e','w','wg','wv','wb','fallback']}
    logs=[{'hour':0,'expected':sol['expected'],'primal':sol['primal'],'dual':sol['dual'],'accepted':False,'improvement':0}]
    for t in range(144):
        if t in [6*h for h in updates]:
            kind=t//36+1
            keep=optimize_at(t,kind,P[t:],A[t:]);new=optimize_at(t,kind,P[t:])
            accept=new['expected']<keep['expected']-1e-6;chosen=new if accept else keep
            A[t:]=chosen['A'][:144-t];nominal[t:]=chosen['E'][:145-t]
            logs.append({'hour':t/6,'expected':chosen['expected'],'improvement':keep['expected']-new['expected'],'accepted':bool(accept),'primal':chosen['primal'],'dual':chosen['dual']})
        E[t+1],values['c'][t],values['d'][t],values['e'][t],values['w'][t],values['fallback'][t]=control(E[t],A[t],n[t],nominal[t+1],cfg,data['load'][day,t]/6,143-t,floor)
        w=values['w'][t];wg=min(A[t],w);wv=min(data['pv'][day,t]/6,w-wg)
        values['wg'][t]=wg;values['wv'][t]=wv;values['wb'][t]=max(0,w-wg-wv)
    planfee=float(real_price@P)
    adjustfee=float(real_price@(1.5*np.maximum(A-P,0)+(-.5 if cfg.refund else .5)*np.maximum(P-A,0)))
    emergfee=float(5*real_price@values['e']);cost=planfee+adjustfee+emergfee
    bal=A+values['e']+values['d']-values['c']-values['w']-n
    dyn=np.diff(E)-cfg.gain*values['c']+values['d']/cfg.release
    assert abs(bal).max()<1e-5 and abs(dyn).max()<1e-5
    assert E.min()>=cfg.emin-1e-5 and E.max()<=cfg.emax+1e-5
    assert max(values['c'].max(),values['d'].max())<=cfg.power/6+1e-5
    assert np.minimum(values['c'],values['d']).max()<1e-6
    assert values['wb'].max()<1e-5
    if cfg.fixed_daily and not np.any(values['fallback']==2):assert abs(E[-1]-6000)<1e-5
    summary={'plan_fee':planfee,'adjust_fee':adjustfee,'emergency_fee':emergfee,'cost':cost,'plan_kwh':float(P.sum()),'contract_kwh':float(A.sum()),
             'emergency_kwh':float(values['e'].sum()),'curtailed_pv_kwh':float(values['wv'].sum()),'unused_contract_kwh':float(values['wg'].sum()),'battery_discard_kwh':float(values['wb'].sum()),
             'charge_kwh':float(values['c'].sum()),'discharge_kwh':float(values['d'].sum()),'initial_soc':float(E[0]),'final_soc':float(E[-1]),
             'balance_error':float(abs(bal).max()),'dynamic_error':float(abs(dyn).max()),'soc_min':float(E.min()),'soc_max':float(E.max()),
             'fallback':int((values['fallback']==1).sum()),'terminal_failures':int((values['fallback']==2).sum()),'efc':float(values['d'].sum()/cfg.release/12000),
             'lp_primal':max(x['primal'] for x in logs),'lp_dual':max(x['dual'] for x in logs)}
    return dict(P=P,A=A,E=E,price=real_price,nominal=nominal,summary=summary,logs=logs,**values)

def solve_q1(data,cfg=Config()):
    a=data['one'];n=(a[:,1]-a[:,2])/6
    s=solve_lp(n,a[:,0],6000,cfg,q1_load=a[:,1]);w=s['A']+s['d']-s['c']-n
    assert w.min()>-1e-5
    return s,{'cost':float(a[:,0]@s['A']),'purchase_kwh':float(s['A'].sum()),'charge_kwh':float(s['c'].sum()),'discharge_kwh':float(s['d'].sum()),
              'no_storage_cost':float(a[:,0]@np.maximum(n,0)),'initial_soc':float(s['E'][0]),'final_soc':float(s['E'][-1]),'soc_min':float(s['E'].min()),'soc_max':float(s['E'].max()),
              'eta':cfg.eta,'loss_share':cfg.loss_share,'primal':s['primal'],'dual':s['dual'],'variables':s['variables'],'unused_kwh':float(np.maximum(w,0).sum())}
