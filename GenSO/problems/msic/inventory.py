"""Fit an upper bound on clipped orders with fixed opening-stock feedback."""
import gurobipy as gp
import numpy as np
from .training_case import LIMIT, ORDER_COST, HOLDING


def feedback_fit(case,z,F):
    D=case.demands(z)
    n,T,h=F.shape
    mean=F.mean(0)
    sd=F.std(0)
    B=np.zeros((T,h+1))
    with gp.Model() as m:
        m.Params.OutputFlag=0
        m.Params.Threads=1
        lo=m.addMVar((n,T),lb=-gp.GRB.INFINITY)
        hi=m.addMVar((n,T),lb=-gp.GRB.INFINITY)
        pos=m.addMVar((n,T))
        neg=m.addMVar((n,T))
        U=m.addMVar((n,T))
        a=m.addMVar(T,lb=-gp.GRB.INFINITY)
        weights=[]
        for t in range(T):
            active=sd[t]>1e-10
            S=a[t]*np.ones(n)
            if active.any():
                X=(F[:,t,active]-mean[t,active])/sd[t,active]
                left,s,v=np.linalg.svd(X,full_matrices=False)
                keep=s>1e-9*s[0]
                w=m.addMVar(int(keep.sum()),lb=-gp.GRB.INFINITY)
                S=S+(left[:,keep]*np.sqrt(n))@w
                weights.append((t,active,w,v[keep].T*(np.sqrt(n)/s[keep])))
            L=lo[:,t-1] if t else np.zeros(n)
            H=hi[:,t-1] if t else np.zeros(n)
            m.addConstr(U[:,t]>=S-L)
            m.addConstr(lo[:,t]<=S-D[:,t])
            m.addConstr(lo[:,t]<=L+LIMIT-D[:,t])
            m.addConstr(hi[:,t]>=S-D[:,t])
            m.addConstr(hi[:,t]>=H-D[:,t])
            m.addConstr(pos[:,t]>=hi[:,t])
            m.addConstr(neg[:,t]>=-lo[:,t])
        m.setObjective((ORDER_COST*U.sum()+HOLDING*pos.sum()+neg.sum(axis=0)@case.backlog)/n)
        m.optimize()
        if m.Status!=gp.GRB.OPTIMAL:
            m.Params.Method=2
            m.Params.NumericFocus=3
            m.optimize()
        if m.Status != gp.GRB.OPTIMAL:
            raise RuntimeError(f"Inventory LP failed: {m.Status}")
        for t,active,w,M in weights:
            B[t,1:][active]=(M@w.X)/sd[t,active]
        B[:,0]=a.X-(mean*B[:,1:]).sum(1)
    return B


def costs(case, shocks, coefficients, features):
    demand = case.demands(shocks)
    target = coefficients[:, 0] + np.einsum("nth,th->nt", features, coefficients[:, 1:])
    stock = np.zeros(len(shocks))
    orders = np.empty_like(demand)
    for t in range(case.horizon):
        orders[:, t] = np.clip(target[:, t] - stock, 0, LIMIT)
        stock += orders[:, t] - demand[:, t]
    return case.path_costs(orders, demand)
