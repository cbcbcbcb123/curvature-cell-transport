"""Overdamped dual body-nucleus mechanics coupled to a delayed mechanochemical switch and conserved 3-pool actin PDE."""
from dataclasses import dataclass, fields, replace

import numpy as np
import pandas as pd
from numba import njit

from .geometry import (DATA_DIR, circle, cue, load_shell, profile_from_curvature,
                       sine, standard_profiles, chord_step_at)


@dataclass(frozen=True)
class Parameters:
    B: float = 1.
    G: float = 1.
    basal_motor: float = 1.
    tau1_min: float = 60.
    tau2_min: float = 60.
    tau_A_min: float = 13.
    calcium: float = 1.
    L_n_um: float = 25.
    chord_um: float = 30.
    width_um: float = 10.
    push_nN: float = .03948
    adapt_nN: float = .11
    drag_body: float = .05
    drag_nucleus: float = .07
    mu_cap: float = .58
    curvature_ref: float = .02
    fold_drag: float = .20
    wall_contact_turn: float = .24
    tension_critical: float = .2668
    tension_width: float = .0020
    linc_length_um: float = 3.
    linc_transfer: float = 7.3
    spring_base: float = .004
    spring_gain: float = .025
    basal_assembly: float = .10
    coop_assembly: float = 4.2
    coop_half: float = .31
    polarity_gain: float = 1.85
    D_c: float = .14
    D_a: float = .27
    D_g: float = 4.
    hill_order: float = 4.

    def packed(self):
        return np.array([getattr(self, item.name) for item in fields(self)], dtype=float)


(B,G,MOTOR,T1,T2,TA,CALCIUM,LN,CHORD,WIDTH,PUSH,ADAPT,ZB,ZN,MU,KREF,FOLDDRAG,WALL,NC,NW,
 LINC_LENGTH,LINC,KBASE,KGAIN,BASAL,COOP,HALF,POL,DC,DA,DG,HILL) = range(32)


def calibrate_live_lag(lag_min, parameters=None):
    """Set the sum of serial time constants in minutes, preserving their ratio."""
    if isinstance(lag_min, (bool, np.bool_)) or not np.isfinite(lag_min) or lag_min <= 0:
        raise ValueError("lag_min must be finite and positive")
    p = parameters or Parameters()
    ratio = p.tau1_min / (p.tau1_min + p.tau2_min)
    return replace(p, tau1_min=float(lag_min * ratio), tau2_min=float(lag_min * (1-ratio)))


@njit
def force_terms(geo,p,axial,S2):
    local,turn,energy,force_bend,shell_load,signed,preload,curvature_n = geo
    contact = -np.expm1(-turn/p[WALL])
    capstan = np.exp(-p[MU]*turn)
    basal = p[MOTOR]*p[PUSH]*capstan
    # Curvature-adaptive traction compensates where baseline capstan transfer is lost.
    # Quadratic recruitment combines the wall anchoring and loaded segment fractions.
    active = p[ADAPT]*p[G]*axial*S2*(1.-capstan)**2
    coupling = p[KBASE]*capstan + p[KGAIN]*p[G]*S2*axial
    nuclear_drag = p[ZN]*(1+p[B]*p[FOLDDRAG]*(curvature_n/p[KREF])**2)
    return basal, active, coupling, nuclear_drag, contact, capstan, p[B]*force_bend


@njit
def mechanical_state(geometry,p,axial,extension,S2):
    basal, active, coupling, drag_n, contact, capstan, bend = force_terms(geometry,p,axial,S2)
    transfer = coupling*extension
    vb = (basal+active-transfer)/p[ZB]
    vn = (transfer-bend)/drag_n
    preload = geometry[6]
    effective_tension = (preload + np.sqrt(p[B])*(geometry[4]-preload)
                         + p[LINC]*max(transfer,0.)/(2*np.pi*p[LINC_LENGTH]))
    logit = min(max((effective_tension-p[NC])/p[NW], -300.), 300.)
    gate = p[CALCIUM]*contact/(1.+np.exp(-logit))
    return vb,vn,gate,effective_tension,transfer,contact,capstan,basal,active,bend


@njit
def steady_extension(geometry,p,axial,S2):
    basal,active,coupling,drag_n,_,_,bend = force_terms(geometry,p,axial,S2)
    return ((basal+active)*drag_n+bend*p[ZB])/((p[ZB]+drag_n)*coupling)


@njit
def reactions(c,a,g,S2,contact,x,p,side=1.):
    """Every exchange contributes with opposite signs to two pools."""
    gated = p[G]*p[CALCIUM]*S2
    feedback = np.maximum(a,0.)**p[HILL]/(p[HALF]**p[HILL]+np.maximum(a,0.)**p[HILL])
    assembly = p[BASAL]*p[MOTOR] + gated*(.045+p[COOP]*feedback)
    gc = .72*np.exp(p[POL]*gated*contact*side*(.5-x))*g
    cg = .64*c
    ca = .62*assembly*c
    ga = 1.15*assembly*g
    ag = 1.05*a
    dc = (gc-cg-ca)/p[TA]
    da = (ca+ga-ag)/p[TA]
    return dc, da, -dc-da


@njit
def rhs(y,period,table,p,n):
    geo = cue(y[1],period,table)
    axial = np.mean(y[4+n:4+2*n])
    S1,S2 = y[2],y[3]
    ms = mechanical_state(geo,p,axial,y[0]-y[1],S2)
    out = np.empty_like(y)
    out[0],out[1] = ms[0],ms[1]
    out[2],out[3] = (ms[2]-S1)/p[T1],(S1-S2)/p[T2]
    dx2 = (p[WIDTH]/n)**2
    side = np.tanh(geo[5]/.001)
    for i in range(n):
        rc = reactions(y[4+i], y[4+n+i], y[4+2*n+i], S2,ms[5],(i+.5)/n,p,side)
        for pool in range(3):
            start = 4+n*pool
            left = start+max(0,i-1)
            right = start+min(n-1,i+1)
            out[start+i] = rc[pool]+p[DC+pool]*(y[left]-2*y[start+i]+y[right])/dx2
    return out


@njit
def time_integrate(y,period,geometry,p,n,dt,stride,nrecords,travel_limit):
    states = np.empty((nrecords,len(y)))
    t = np.empty(nrecords)
    for i in range(nrecords):
        states[i] = y
        t[i] = i*dt*stride
        if y[1] >= travel_limit or i+1 == nrecords:
            return t[:i+1],states[:i+1]
        for _ in range(stride):
            a = rhs(y,period,geometry,p,n)
            b = rhs(y+.5*dt*a,period,geometry,p,n)
            c = rhs(y+.5*dt*b,period,geometry,p,n)
            d = rhs(y+dt*c,period,geometry,p,n)
            y = y+dt/6*(a+2*b+2*c+d)
    return t,states


def simulate(profile,parameters,n=8,dt=.125,cycles=3,output_min=1.,initial_signal=0.,
             circle_horizon_min=None):
    p = parameters.packed()
    if n<4 or n%2 or cycles<2 or not 0<=initial_signal<=1:
        raise ValueError("Use an even grid, at least two cycles and a signal in [0,1].")
    stability = min(.6*(p[WIDTH]/n)**2/max(p[DC:DG+1]),p[T1],p[T2])
    if dt<=0 or dt>stability:
        raise ValueError("Time step exceeds the time integration stability bound")
    c,a = (.38,.13) if initial_signal<.5 else (.15,.55)
    y0 = np.r_[steady_extension(profile.data[0],p,a,initial_signal),0.,initial_signal,initial_signal,
               np.repeat(c,n),np.repeat(a,n),np.repeat(1-c-a,n)]
    stride = max(1,round(output_min/dt))
    if profile.shape=="circle":
        maxt = (max(950.,12*(parameters.tau1_min+parameters.tau2_min))
                if circle_horizon_min is None else float(circle_horizon_min))
        if not np.isfinite(maxt) or maxt < 20:
            raise ValueError("Provide a finite circle horizon of at least 20 min.")
        finish = np.inf
    else:
        maxt = max(24000.,(cycles+1)*7000.)
        finish = profile.period_um*(1 if profile.shape=="open" else cycles)
    t,y = time_integrate(y0,profile.lookup_period,profile.data,p,n,dt,stride,int(maxt/(stride*dt))+1,finish)
    if profile.shape=="circle":
        use = t>=.9*t[-1]
        v = np.ptp(y[use,1])/np.ptp(t[use])
    else:
        if y[-1,1]<finish or np.any(np.diff(y[:,1])<=0):
            raise RuntimeError(f"{profile.name}: requires finite and monotone forward passage")
        s0 = 0. if profile.shape=="open" else finish-profile.period_um
        a0,b0 = np.interp([s0,finish],y[:,1],t)
        use = (t>=a0)&(t<b0)
        v = (finish-s0)/(b0-a0)
    return t,y,v,use


@njit
def metrics_sample(s,extension,a,S2,period,table,p):
    geom=np.empty((len(s),table.shape[1]))
    ms=np.empty((len(s),10))
    for i in range(len(s)):
        geom[i]=cue(s[i],period,table)
        ms[i]=np.array(mechanical_state(geom[i],p,a[i],extension[i],S2[i]))
    return geom,ms


def observables(profile,parameters,result):
    t,y,v,use=result
    ss=y[use,1]
    n=(y.shape[1]-4)//3
    pools=y[use,4:].reshape(-1,3,n)
    means=pools.mean(axis=2)
    geo,forces=metrics_sample(ss,y[use,0]-ss,means[:,1],y[use,3],profile.lookup_period,
                              profile.data,parameters.packed())
    pol=np.sign(geo[:,5])*(pools[:,0,:n//2].mean(axis=1)-pools[:,0,n//2:].mean(axis=1))/means[:,0]
    step = (chord_step_at(profile,t,y[:,1],ss,t[use],30.) if profile.shape=="sine" else
            np.where(t[use]+30<=t[-1],np.interp(t[use]+30,t,y[:,1])-ss,np.nan))
    data=pd.DataFrame(dict(time_min=t[use],s_n_um=ss,folded_phase=np.mod(2*ss/profile.period_um,1.),
                           curvature=geo[:,0],curvature_n=geo[:,7],signed_curvature=geo[:,5],theta=geo[:,1],
                           energy_nN_um=geo[:,2]*parameters.B,speed_um_min=forces[:,1],signal1=y[use,2],
                           signal2=y[use,3],gate=forces[:,2],tension_nN_um=forces[:,3],transfer_nN=forces[:,4],
                           contact=forces[:,5],transmission=forces[:,6],pushing_nN=forces[:,7],
                           traction_nN=forces[:,8],bend_force_nN=forces[:,9],cortex=means[:,0],axial=means[:,1],
                           monomer=means[:,2],polarity=pol,step30_um=step))
    error=float(np.max(np.abs(y[:,4:].sum(axis=1)/n-1)))
    return v,error,data
