"""Standalone synthetic BPSK/QPSK MARL experiment. Run with --help for options."""
import argparse
import copy
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Beta, Categorical, LowRankMultivariateNormal, kl_divergence
from scipy.optimize import linprog

T, K, D, RANK = 8, 4, 64, 4
AOBS, ROBS, ZDIM = 5, 25, 6
ENERGY_CONCENTRATION, ENERGY_SLACK = 40.0, 0.1


def seed_all(s):
    np.random.seed(s % (2**32))
    torch.manual_seed(s)


def frozen(m):
    return copy.deepcopy(m).eval().requires_grad_(False)


def cat_batches(batches):
    return {k: torch.cat([b[k] for b in batches], 0) for k in batches[0]}


class Attacker(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.h = h
        self.gru = nn.GRUCell(AOBS, h)
        self.head = nn.Linear(h, 2*D + D*RANK + 2)
        nn.init.normal_(self.head.weight, std=0.025)
        nn.init.zeros_(self.head.bias)

    def step(self, o, h):
        return self.gru(o, h)

    def params(self, h, frame):
        p = self.head(h)
        mu = p[..., :D]
        sd = F.softplus(p[..., D:2*D]) + 0.08
        u = 0.15*p[..., 2*D:-2].reshape(*p.shape[:-1], D, RANK)
        frame = torch.as_tensor(frame, dtype=p.dtype, device=p.device)
        alpha = ENERGY_CONCENTRATION * torch.exp(p[..., -2].clamp(-6, 6))
        beta_param = ENERGY_CONCENTRATION * (T - frame - 1 + ENERGY_SLACK) * torch.exp(p[..., -1].clamp(-6, 6))
        ab = torch.stack((alpha, beta_param), dim=-1)
        return mu, sd, u, ab

    def encode(self, obs):
        h = obs.new_zeros(obs.shape[0], self.h)
        hs = []
        for o in obs.unbind(1):
            h = self.step(o, h)
            hs.append(h)
        return torch.stack(hs, 1)


class Receiver(nn.Module):
    def __init__(self, h, flat=False, decision_explore=0.08, class_explore=0.02):
        super().__init__()
        self.h, self.flat = h, flat
        self.decision_explore = decision_explore
        self.class_explore = class_explore
        self.gru = nn.GRUCell(ROBS, h)
        self.head = nn.Linear(h, 3 if flat else 4)
        nn.init.normal_(self.head.weight, std=0.04)
        nn.init.zeros_(self.head.bias)

    def step(self, o, h, active):
        return torch.where(active[:, None], self.gru(o, h), h)

    def encode(self, obs, valid):
        h = obs.new_zeros(obs.shape[0], self.h)
        hs = []
        for i in range(obs.shape[1]):
            h = self.step(obs[:, i], h, valid[:, i])
            hs.append(h)
        return torch.stack(hs, 1)

    def logits(self, h, allowed):
        raw = self.head(h)
        if self.flat:
            mask = torch.stack([~allowed, torch.zeros_like(allowed), torch.zeros_like(allowed)], -1)
            logits = raw.masked_fill(mask, -1e9)
            if self.training and self.decision_explore > 0:
                valid = (~mask).to(raw.dtype)
                probs = (1-self.decision_explore)*logits.softmax(-1) + self.decision_explore*valid/valid.sum(-1,keepdim=True)
                return probs.clamp_min(1e-30).log()
            return logits
        ld = torch.stack([raw[..., 0].masked_fill(~allowed, -1e9), raw[..., 1]], -1)
        lc = raw[..., 2:]
        if self.training:
            if self.decision_explore > 0:
                probs = (1-self.decision_explore)*ld.softmax(-1) + 0.5*self.decision_explore
                ld = torch.where(allowed[..., None], probs.log(), ld)
            if self.class_explore > 0:
                probs = (1-self.class_explore)*lc.softmax(-1) + 0.5*self.class_explore
                lc = probs.log()
        return ld, lc


def gaussian(p):
    mu, sd, u, _ = p
    return LowRankMultivariateNormal(mu, u, sd.square())


def beta(p):
    ab = p[-1]
    return Beta(ab[..., 0], ab[..., 1])


def detach_params(p):
    return tuple(x.detach() for x in p)


def sample_direction(dist, exploration):
    learned = dist.sample()
    if exploration <= 0:
        return learned
    random_direction = torch.randn_like(learned)
    choose_random = torch.rand(learned.shape[:-1], device=learned.device) < exploration
    return torch.where(choose_random[..., None], random_direction, learned)


def direction_log_prob(dist, g, exploration):
    learned_log = dist.log_prob(g)
    if exploration <= 0:
        return learned_log
    reference_log = -0.5*(g.square().sum(-1) + D*math.log(2*math.pi))
    return torch.logaddexp(learned_log + math.log1p(-exploration),
                           reference_log + math.log(exploration))


def sample_energy(dist, exploration):
    learned = dist.sample()
    if exploration <= 0:
        return learned
    random_fraction = torch.rand_like(learned)
    choose_random = torch.rand_like(learned) < exploration
    return torch.where(choose_random, random_fraction, learned).clamp(1e-6, 1-1e-6)


def energy_log_prob(dist, rho, exploration):
    learned_log = dist.log_prob(rho.clamp(1e-6, 1-1e-6))
    if exploration <= 0:
        return learned_log
    return torch.logaddexp(learned_log + math.log1p(-exploration),
                           torch.full_like(learned_log, math.log(exploration)))


class QAttacker(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(h+D+1+ZDIM, 96), nn.Tanh(), nn.Linear(96, 96), nn.Tanh(), nn.Linear(96, 1))

    def forward(self, h, g, rho, z):
        return self.net(torch.cat([h, F.normalize(g, dim=-1)*8, rho[..., None], z], -1)).squeeze(-1)


class QReceiver(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(h+ZDIM, 96), nn.Tanh(), nn.Linear(96, 3))

    def forward(self, h, z):
        return self.net(torch.cat([h, z], -1))


class Value(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(h+ZDIM, 96), nn.Tanh(), nn.Linear(96, 1))

    def forward(self, h, z):
        return self.net(torch.cat([h, z], -1)).squeeze(-1)


@torch.no_grad()
def rollout(a, r, n, cfg, za=None, zr=None, clean=False):
    dev = next(r.parameters()).device
    def zeros(*shape): return torch.zeros(*shape, device=dev)
    def full(shape, val): return torch.full(shape, float(val), device=dev)
    if len(cfg.snr) == 1:
        snr = torch.full((n,), float(cfg.snr[0]), device=dev)
    else:
        snr = torch.empty(n, device=dev).uniform_(-10.0, 15.0)
    noise_sd = (10**(-snr/10)/2).sqrt()
    energy = full((n,), cfg.energy)
    budget = torch.full((n,), cfg.samples, dtype=torch.long, device=dev)
    ah = zeros(n, a.h) if a is not None else None
    rh = zeros(n, r.h)
    prev_energy, prev_rms = zeros(n), zeros(n)
    data = {key: [] for key in ('ao','g','rho','ro','valid','allowed','action','label','reward','used_energy','used_samples','block_energy','iq_energy','rho_mean','channel')}
    for t in range(T):
        label = torch.randint(2, (n,), device=dev)
        signs = (torch.randint(2, (n, 32, 2), device=dev)*2-1).float()
        signal = signs / torch.where(label[:,None,None]==0, 1., math.sqrt(2.))
        signal[:,:,1] *= label[:,None]
        ao = torch.stack([snr/20, energy/max(cfg.energy, 1e-9), full((n,), t/(T-1)), prev_energy, prev_rms], -1)
        if a is not None and not clean:
            ah = a.step(ao, ah)
            p = a.params(ah, t)
            eg = cfg.attacker_direction_explore if a.training else 0.0
            er = cfg.attacker_energy_explore if a.training else 0.0
            g = p[0] + p[1]*torch.randn_like(p[0]) + (p[2] @ torch.randn(n,RANK,1,device=dev)).squeeze(-1)
            if eg > 0:
                random_mask = torch.rand(n,device=dev) < eg
                g = torch.where(random_mask[:,None],torch.randn_like(g),g)
            rho = sample_energy(beta(p), er)
            rho_mean = (1-er)*(p[-1][...,0]/p[-1].sum(-1)) + 0.5*er
            spent = energy*rho
            perturb = F.normalize(g,dim=-1)*spent.sqrt()[:,None]
        else:
            g, rho, spent, rho_mean = zeros(n,D), zeros(n), zeros(n), zeros(n)
            perturb = zeros(n,D)
        energy = (energy-spent).clamp_min(0)
        assert bool((energy >= -1e-4).all())
        delta = perturb.reshape(n,32,2)
        y = signal + delta + torch.randn_like(signal)*noise_sd[:,None,None]
        prev_energy = spent/max(cfg.energy,1e-9)
        # Only the attacker's own previous perturbation magnitude is observable.
        prev_rms = (spent/32).sqrt()/3
        active = torch.ones(n,dtype=torch.bool,device=dev)
        chosen = torch.full((n,),-1,dtype=torch.long,device=dev)
        used = torch.zeros(n,dtype=torch.long,device=dev)
        for k in range(K):
            budget = budget - 8*active.long()
            used = used + 8*active.long()
            block = y[:,8*k:8*(k+1)]
            prefix = y[:,:8*(k+1)]
            re, im = prefix[:,:,0], prefix[:,:,1]
            stats = torch.stack([re.square().mean(-1), im.square().mean(-1), (re*im).mean(-1), re.abs().mean(-1), im.abs().mean(-1)], -1)
            meta = torch.stack([snr/20, budget.float()/cfg.samples, full((n,),t/(T-1)), full((n,),(k+1)/4)], -1)
            ro = torch.cat([block.reshape(n,16), stats, meta], -1)
            ro = torch.where(active[:,None],ro,torch.zeros_like(ro))
            rh = r.step(ro,rh,active)
            allowed = active & (k<K-1) & (budget>=8+8*(T-t-1))
            logits = r.logits(rh, allowed)
            if r.flat:
                action = Categorical(logits=logits).sample()
            else:
                dec = Categorical(logits=logits[0]).sample()
                cls = Categorical(logits=logits[1]).sample()
                action = torch.where(dec==0,0,cls+1)
            action = torch.where(active, action, 1)
            stop = active & (action!=0)
            chosen = torch.where(stop,action-1,chosen)
            for key,val in [('ro',ro),('valid',active),('allowed',allowed),('action',action)]:
                data[key].append(val)
            active = active & (action==0)
        assert bool((chosen>=0).all()) and bool((budget>=8*(T-t-1)).all())
        data['channel'].append(y)
        rew = torch.where(chosen==label,10.,-10.)
        for key,val in [('ao',ao),('g',g),('rho',rho),('label',label),('reward',rew),('used_energy',spent),('used_samples',used),('block_energy',delta.reshape(n,4,8,2).square().sum((-1,-2))),('iq_energy',delta.square().sum(1)),('rho_mean',rho_mean)]:
            data[key].append(val)
    out = {key:torch.stack(val,1) for key,val in data.items()}
    out['snr'] = snr
    out['za'] = zeros(n,ZDIM) if za is None else torch.as_tensor(za,device=dev,dtype=torch.float32).expand(n,-1).clone()
    out['zr'] = zeros(n,ZDIM) if zr is None else torch.as_tensor(zr,device=dev,dtype=torch.float32).expand(n,-1).clone()
    assert bool((out['used_energy'].sum(1)<=cfg.energy+1e-3).all())
    assert bool((out['used_samples'].sum(1)<=cfg.samples).all())
    assert bool((out['valid'].sum(1)*8==out['used_samples'].sum(1)).all())
    return out


def mix_rollout(aa, rr, x, y, n, cfg, za=None, zr=None, clean=False):
    ai = np.random.choice(len(aa),n,p=x)
    ri = np.random.choice(len(rr),n,p=y)
    batches = []
    for i,j in sorted(set(zip(ai,ri))):
        count = int(np.sum((ai==i)&(ri==j)))
        batches.append(rollout(aa[i],rr[j],count,cfg,None if za is None else za[i],None if zr is None else zr[j],clean))
    return cat_batches(batches)


def returns(b, side):
    v = b['reward'].flip(1).cumsum(1).flip(1)/10
    return -v if side=='A' else v.repeat_interleave(K,dim=1)


def flat_grad(value, params, create_graph=False):
    return torch.cat([g.reshape(-1) for g in torch.autograd.grad(value,params,create_graph=create_graph)])


def get_weights(params):
    return torch.cat([p.detach().reshape(-1) for p in params])


@torch.no_grad()
def set_weights(params, vec):
    offset=0
    for p in params:
        p.copy_(vec[offset:offset+p.numel()].view_as(p))
        offset += p.numel()


def cg(f, b, iters):
    x = torch.zeros_like(b)
    r = b.clone(); p = r.clone(); rr = r.dot(r)
    for _ in range(iters):
        fp = f(p)
        denom = p.dot(fp)
        if not torch.isfinite(denom) or denom <= 1e-12: break
        alpha = rr/denom
        x = x + alpha*p; r = r-alpha*fp
        new = r.dot(r)
        if new < 1e-10: break
        p = r + (new/rr)*p; rr = new
    return x


def trpo(actor, objective, divergence, cfg):
    params = list(actor.parameters())
    old = get_weights(params)
    j0 = objective()
    g = flat_grad(j0, params).detach()
    if not torch.isfinite(g).all() or g.norm()<1e-8: return 0., False
    def fvp(v):
        d = divergence()
        dg = flat_grad(d, params, create_graph=True)
        return flat_grad(dg.dot(v), params).detach()+cfg.damping*v
    direction = cg(fvp,g,cfg.cg)
    curvature = direction.dot(fvp(direction))
    if not torch.isfinite(curvature) or curvature<=0: return 0.,False
    step = direction*torch.sqrt(2*cfg.kl/curvature)
    with torch.no_grad():
        for i in range(12):
            set_weights(params,old+step*(0.5**i))
            j,d = objective().item(),divergence().item()
            if math.isfinite(j) and math.isfinite(d) and j>j0.item() and -1e-4<=d<=cfg.kl:
                return max(0.,d),True
        set_weights(params,old)
    return 0.,False


def fit_critic(critic,opt,loss_fn,steps):
    value=0.
    for _ in range(steps):
        loss=loss_fn(); opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(critic.parameters(),5.)
        opt.step(); value=loss.item()
    return value


def a_update(actor, critic, opt, b, cfg, standard=False, actor_opt=None):
    obs,g,rho=b['ao'],b['g'],b['rho']
    eg = cfg.attacker_direction_explore if actor.training else 0.0
    er = cfg.attacker_energy_explore if actor.training else 0.0
    frames=torch.arange(T,device=obs.device,dtype=obs.dtype)
    target=returns(b,'A')
    z=b['zr'][:,None,:].expand(-1,T,-1)
    with torch.no_grad():
        h=actor.encode(obs); old=detach_params(actor.params(h,frames)); og,ob=gaussian(old),beta(old)
        lg,lb=direction_log_prob(og,g,eg),energy_log_prob(ob,rho,er)
    if standard:
        loss=fit_critic(critic,opt,lambda:F.mse_loss(critic(h,z),target),cfg.critic_steps)
        with torch.no_grad(): adv=target-critic(h,z); adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-6)
        def logs():
            p=actor.params(actor.encode(obs),frames)
            return direction_log_prob(gaussian(p),g,eg)+energy_log_prob(beta(p),rho,er)
        d,ok=ppo(actor,actor_opt,logs,lg+lb,adv,cfg)
        return loss,d,ok
    loss=fit_critic(critic,opt,lambda:F.mse_loss(critic(h,g,rho,z),target),cfg.critic_steps)
    with torch.no_grad():
        q=critic(h,g,rho,z)
        m=cfg.cf
        def expand(v): return v.unsqueeze(0).expand(m,*v.shape)
        g_alt = sample_direction(og.expand((m,)+og.batch_shape),eg)
        rho_alt = sample_energy(ob.expand((m,)+ob.batch_shape),er)
        ag=q-critic(expand(h),g_alt,expand(rho),expand(z)).mean(0)
        ab=q-critic(expand(h),expand(g),rho_alt,expand(z)).mean(0)
    def objective():
        p=actor.params(actor.encode(obs),frames); ng,nb=gaussian(p),beta(p)
        obj = (ag*(direction_log_prob(ng,g,eg)-lg).clamp(-30,30).exp()
               +ab*(energy_log_prob(nb,rho,er)-lb).clamp(-30,30).exp()).sum(1).mean()
        obj = obj + T*cfg.attacker_energy_entropy*nb.entropy().mean()
        obj = obj + T*cfg.attacker_direction_entropy*ng.entropy().mean()/D
        return obj
    def divergence():
        p=actor.params(actor.encode(obs),frames)
        # Common-policy mixtures: KL(mixed old || mixed new) <= (1-eps)*KL(base old || base new).
        return ((1-eg)*kl_divergence(og,gaussian(p))
                +(1-er)*kl_divergence(ob,beta(p))).mean()
    d,ok=trpo(actor,objective,divergence,cfg)
    return loss,d,ok



@torch.no_grad()
def receiver_counterfactuals(actor, b, cfg):
    n = b['ro'].shape[0]
    possible = torch.where(b['allowed'].any(1))[0]
    if len(possible) == 0 or cfg.receiver_cf_episodes == 0:
        return None
    take = min(len(possible), cfg.receiver_cf_episodes)
    rows = possible[torch.randperm(len(possible), device=possible.device)[:take]]
    eligible = b['allowed'][rows].float()
    indexes = torch.multinomial(eligible, 1).squeeze(-1)
    hist = actor.encode(b['ro'][rows], b['valid'][rows])
    state = hist[torch.arange(take, device=rows.device), indexes]
    counts = b['valid'][rows].long().cumsum(1)
    remaining = (cfg.samples - 8 * counts.gather(1, indexes[:, None]).squeeze(1)).long()
    observations = b['channel'][rows]
    labels = b['label'][rows]
    snrs = b['snr'][rows]
    uniforms_dec = torch.rand(take, T*K, device=rows.device)
    uniforms_cls = torch.rand(take, T*K, device=rows.device)

    def branch(force_continue):
        h = state.clone()
        budget = remaining.clone()
        start_frame = torch.div(indexes, K, rounding_mode='floor')
        total = torch.zeros(take, device=rows.device)
        first_cls = torch.full((take,), -1, device=rows.device, dtype=torch.long)
        for t in range(T):
            done = torch.zeros(take, device=rows.device, dtype=torch.bool)
            prediction = torch.full((take,), -1, device=rows.device, dtype=torch.long)
            y = observations[:, t]
            for k in range(K):
                slot = t*K+k
                selected = indexes == slot
                following = (indexes < slot) & ~done
                acting = selected | following
                if not bool(acting.any()):
                    continue
                budget = budget - 8*following.long()
                prefix = y[:, :8*(k+1)]
                re, im = prefix[..., 0], prefix[..., 1]
                stats = torch.stack((re.square().mean(-1), im.square().mean(-1),
                    (re*im).mean(-1), re.abs().mean(-1), im.abs().mean(-1)), -1)
                meta = torch.stack((snrs/20, budget.float()/cfg.samples,
                    torch.full_like(snrs, t/(T-1)), torch.full_like(snrs, (k+1)/4)), -1)
                obs = torch.cat((y[:, 8*k:8*(k+1)].reshape(take,16), stats, meta), -1)
                obs = torch.where(following[:,None], obs, torch.zeros_like(obs))
                h = actor.step(obs, h, following)
                allowed = acting & (k<K-1) & (budget >= 8 + 8*(T-t-1))
                ld, lc = actor.logits(h, allowed)
                p_dec = ld.softmax(-1)
                p_cls = lc.softmax(-1)
                choose_continue = (uniforms_dec[:,slot] < p_dec[:,0]) & allowed
                choose_continue = torch.where(selected,
                    torch.full_like(choose_continue, force_continue), choose_continue)
                cls = (uniforms_cls[:,slot] >= p_cls[:,0]).long()
                stop = acting & ~choose_continue
                prediction = torch.where(stop, cls, prediction)
                done = done | stop
                first_cls = torch.where(selected & ~choose_continue, cls, first_cls)
            covered = start_frame <= t
            assert bool((~covered | done).all()), ('receiver branch did not classify', t)
            total += torch.where(covered, torch.where(prediction==labels[:,t], 1., -1.), 0.)
        assert bool((budget >= 0).all())
        return total, first_cls

    stop_return, stop_class = branch(False)
    continue_return, _ = branch(True)
    assert bool((stop_class >= 0).all())
    label = labels.gather(1, torch.div(indexes, K, rounding_mode='floor')[:,None]).squeeze(1)
    actual_reward = torch.where(stop_class == label, 1., -1.)
    future_reward = stop_return - actual_reward
    qb = future_reward + torch.where(label == 0, 1., -1.)
    qq = future_reward + torch.where(label == 1, 1., -1.)
    targets = torch.stack((continue_return, qb, qq), -1).detach()
    return {'rows': rows, 'indexes': indexes, 'targets': targets}


def r_update(actor,critic,opt,b,cfg,standard=False,actor_opt=None):
    obs,valid,allowed,action=b['ro'],b['valid'],b['allowed'],b['action']
    target=returns(b,'R')[valid]; act=action[valid]
    z=b['za'][:,None,:].expand(-1,T*K,-1)[valid]
    with torch.no_grad(): h=actor.encode(obs,valid)[valid]
    if standard:
        loss=fit_critic(critic,opt,lambda:F.mse_loss(critic(h,z),target),cfg.critic_steps)
        with torch.no_grad():
            adv=target-critic(h,z); adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-6)
            old=Categorical(logits=actor.logits(h,allowed[valid])).log_prob(act)
        def logs(): return Categorical(logits=actor.logits(actor.encode(obs,valid)[valid],allowed[valid])).log_prob(act)
        d,ok=ppo(actor,actor_opt,logs,old,adv,cfg)
        return loss,d,ok
    cf = receiver_counterfactuals(actor, b, cfg)
    if cf is not None:
        cf_rows, cf_indexes = cf['rows'], cf['indexes']
        cf_h = actor.encode(obs,valid)[cf_rows,cf_indexes].detach()
        cf_z = b['za'][cf_rows]
        cf_target = cf['targets']
        def critic_loss():
            chosen_loss = F.mse_loss(critic(h,z).gather(-1,act[:,None]).squeeze(-1),target)
            direct_loss = F.mse_loss(critic(cf_h,cf_z),cf_target)
            return chosen_loss + cfg.receiver_cf_critic_weight * direct_loss
    else:
        def critic_loss():
            return F.mse_loss(critic(h,z).gather(-1,act[:,None]).squeeze(-1),target)
    loss=fit_critic(critic,opt,critic_loss,cfg.critic_steps)
    dec=(act!=0).long(); stop=dec.bool(); cls=(act-1).clamp_min(0)
    with torch.no_grad():
        ld,lc=actor.logits(h,allowed[valid]); od,oc=Categorical(logits=ld),Categorical(logits=lc)
        logd,logc=od.log_prob(dec),oc.log_prob(cls)
        q=critic(h,z); qs=(oc.probs*q[:,1:]).sum(-1)
        qd=torch.stack([q[:,0],qs],-1)
        ad=qd.gather(-1,dec[:,None]).squeeze(-1)-(od.probs*qd).sum(-1)
        ac=q[:,1:].gather(-1,cls[:,None]).squeeze(-1)-qs
    if cf is not None:
        with torch.no_grad():
            allowed_cf = torch.ones(len(cf_rows), device=obs.device, dtype=torch.bool)
            ld_old_cf, lc_old_cf = actor.logits(cf_h,allowed_cf)
            pd_old, pc_old = ld_old_cf.softmax(-1).detach(), lc_old_cf.softmax(-1).detach()
            gain_cf = cf_target[:,0] - (pc_old*cf_target[:,1:]).sum(-1)
    def distributions():
        l=actor.logits(actor.encode(obs,valid)[valid],allowed[valid]); return Categorical(logits=l[0]),Categorical(logits=l[1])
    def objective():
        nd,nc=distributions()
        obj = (ad*(nd.log_prob(dec)-logd).clamp(-30,30).exp()+stop*ac*(nc.log_prob(cls)-logc).clamp(-30,30).exp()).sum()/obs.shape[0]
        if cf is not None:
            hs = actor.encode(obs,valid)[cf_rows, cf_indexes]
            allowed_cf = torch.ones(len(cf_rows), device=obs.device, dtype=torch.bool)
            ld_cf,lc_cf = actor.logits(hs,allowed_cf)
            pd,pc = ld_cf.softmax(-1),lc_cf.softmax(-1)
            decision_obj = ((pd[:,0]-pd_old[:,0])*gain_cf).mean()
            cls_obj = ((pc-pc_old)*cf_target[:,1:]).sum(-1).mean()
            obj = obj + cfg.receiver_cf_actor_weight*decision_obj + cfg.receiver_cf_class_weight*cls_obj
        # Regularize all feasible decision states, not only the counterfactual subset.
        feasible = allowed[valid]
        if bool(feasible.any()):
            obj = obj + cfg.receiver_entropy*nd.entropy()[feasible].mean()
        if bool(stop.any()):
            obj = obj + cfg.receiver_class_entropy*nc.entropy()[stop].mean()
        return obj
    def divergence():
        nd,nc=distributions(); return (kl_divergence(od,nd)+od.probs[:,1]*kl_divergence(oc,nc)).mean()
    d,ok=trpo(actor,objective,divergence,cfg)
    return loss,d,ok


def ppo(actor,opt,logs,old,adv,cfg):
    for _ in range(cfg.ppo_epochs):
        ratio=(logs()-old).clamp(-30,30).exp()
        loss=-torch.minimum(ratio*adv,ratio.clamp(0.8,1.2)*adv).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(actor.parameters(),1.); opt.step()
    with torch.no_grad():
        lr=logs()-old
        return ((lr.exp()-1)-lr).mean().item(),True


def error(b): return float((b['reward']<0).float().mean()*100)


def uniform(n): return np.ones(n)/n


def nash(M):
    m,n=M.shape
    a=linprog(np.r_[np.zeros(m),-1.],A_ub=np.c_[-M.T,np.ones(n)],b_ub=np.zeros(n),A_eq=[np.r_[np.ones(m),0.]],b_eq=[1.],bounds=[(0,None)]*m+[(None,None)],method='highs')
    r=linprog(np.r_[np.zeros(n),1.],A_ub=np.c_[M,-np.ones(m)],b_ub=np.zeros(m),A_eq=[np.r_[np.ones(n),0.]],b_eq=[1.],bounds=[(0,None)]*n+[(None,None)],method='highs')
    if not a.success or not r.success: raise RuntimeError(f'LP failure: {a.message}; {r.message}')
    x=np.maximum(a.x[:-1],0); x/=x.sum(); y=np.maximum(r.x[:-1],0); y/=y.sum()
    v=float(x@M@y)
    assert abs(a.x[-1]-r.x[-1])<1e-5
    return x,y,v


def adaptive_probs(eq, difficulty, features, cfg):
    def norm(z):
        z=np.asarray(z); return (z-z.min())/np.ptp(z) if np.ptp(z)>1e-12 else np.zeros_like(z)
    z=np.asarray(features); dist=np.linalg.norm(z[:,None]-z[None,:],axis=-1)
    np.fill_diagonal(dist,np.inf)
    div=dist.min(1) if len(z)>1 else np.zeros(1)
    score=cfg.eta*norm(difficulty)+(1-cfg.eta)*norm(div)
    p=np.exp((score-score.max())/cfg.temperature); p/=p.sum()
    p=(1-cfg.explore)*p+cfg.explore/len(p)
    return cfg.nash_mix*eq+(1-cfg.nash_mix)*p


def r_features(r, ref_a, cfg):
    clean=rollout(None,r,cfg.probe_episodes,cfg,clean=True)
    noisy=rollout(ref_a,r,cfg.probe_episodes,cfg)
    counts=[float((noisy['used_samples']==k).float().mean()) for k in (8,16,24,32)]
    return np.array(counts+[1-error(clean)/100,1-error(noisy)/100])


def a_features(a, ref_r, cfg):
    b=rollout(a,ref_r,cfg.probe_episodes,cfg)
    block=b['block_energy'].sum((0,1)); shares=block/block.sum().clamp_min(1e-9)
    return np.array([float(b['used_energy'].sum(1).mean()/max(cfg.energy,1e-9)),*shares.cpu().tolist(),error(b)/100])


def train_candidate(side, opponents, probs, features, cfg, steps, standard=False, initial=None, clean=False, tag=''):
    actor=(Attacker(cfg.hidden) if side=='A' else Receiver(cfg.hidden,flat=standard,
        decision_explore=cfg.receiver_decision_explore,class_explore=cfg.receiver_class_explore)).to(cfg.device) if initial is None else copy.deepcopy(initial).requires_grad_(True).train()
    actor.train()
    critic=(Value(cfg.hidden) if standard else (QAttacker(cfg.hidden) if side=='A' else QReceiver(cfg.hidden))).to(cfg.device)
    opt=torch.optim.Adam(critic.parameters(),lr=cfg.critic_lr)
    actor_opt=torch.optim.Adam(actor.parameters(),lr=cfg.ppo_lr) if standard else None
    trace=[]
    # Give every existing opponent nonzero training probability, even if Nash assigns zero weight.
    probs=np.asarray(probs,dtype=float)
    training_probs=(1-cfg.opponent_explore)*probs+cfg.opponent_explore/len(probs)
    for step in range(steps):
        if side=='A':
            b=mix_rollout([actor],opponents,[1.],training_probs,cfg.batch,cfg,zr=features)
            loss,kl,ok=a_update(actor,critic,opt,b,cfg,standard,actor_opt)
        else:
            b=mix_rollout(opponents,[actor],training_probs,[1.],cfg.batch,cfg,za=features,clean=clean)
            loss,kl,ok=r_update(actor,critic,opt,b,cfg,standard,actor_opt)
        row={'phase':tag,'side':side,'update':step+1,'error_pct':error(b),'critic_mse_scaled':loss,'kl':kl,'accepted':int(ok)}
        trace.append(row)
        if cfg.verbose and ((step+1)%max(1,steps//5)==0 or step==0): print(row,flush=True)
    return frozen(actor),trace


def pretrain_receiver(cfg, flat=False):
    r=Receiver(cfg.hidden,flat=flat,decision_explore=cfg.receiver_decision_explore,
               class_explore=cfg.receiver_class_explore).to(cfg.device)
    opt=torch.optim.Adam(r.parameters(),lr=cfg.ppo_lr)
    for _ in range(cfg.pretrain):
        b=rollout(None,r,cfg.batch,cfg,clean=True)
        h=r.encode(b['ro'],b['valid'])[b['valid']]
        raw=r.head(h)
        labels=b['label'].repeat_interleave(K,dim=1)[b['valid']]
        loss=F.cross_entropy(raw[:,1:] if flat else raw[:,2:],labels)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(r.parameters(),1.); opt.step()
    return frozen(r)


def payoff(a,r,cfg): return error(rollout(a,r,cfg.payoff_episodes,cfg))


def search(side, opponents, eq, features, v, cfg, history, round_id, initial=None, warm_probs=None):
    best=-np.inf; best_actor=None; completed=0; traces=[]; scores=[]
    progress=Path(cfg.out)/f'search_{round_id}_{side}.pt'
    if cfg.resume and progress.exists():
        p=torch.load(progress,map_location=cfg.device,weights_only=False)
        completed=p['completed']; best=p['best']; traces=p['traces']; scores=p['scores']
        best_actor=(Attacker(cfg.hidden) if side=='A' else Receiver(cfg.hidden,
            decision_explore=cfg.receiver_decision_explore,class_explore=cfg.receiver_class_explore)).to(cfg.device)
        best_actor.load_state_dict(p['best_actor']); best_actor=frozen(best_actor)
    for k in range(completed+1,cfg.attempts+1):
        seed_all(cfg.seed+1000000+round_id*10000+k)
        start=initial
        if warm_probs is not None:
            start,trace=train_candidate(side,opponents,warm_probs,features,cfg,cfg.rehearsal,initial=initial,tag=f'round{round_id}_{side}{k}_rehearsal')
            traces.extend(trace)
        a,trace=train_candidate(side,opponents,eq,features,cfg,cfg.updates,initial=start,tag=f'round{round_id}_{side}{k}')
        traces.extend(trace)
        if side=='A': b=mix_rollout([a],opponents,[1.],eq,cfg.selection_episodes,cfg,zr=features)
        else: b=mix_rollout(opponents,[a],eq,[1.],cfg.selection_episodes,cfg,za=features)
        score=error(b) if side=='A' else 100-error(b)
        if score>best: best,best_actor=score,a
        scores.append(dict(step=round_id,side=side,candidate=k,score_pct=score,best_pct=best))
        tmp=progress.with_suffix('.tmp')
        torch.save(dict(completed=k,best=best,best_actor=best_actor.state_dict(),traces=traces,scores=scores),tmp); tmp.replace(progress)
        write_csv(Path(cfg.out)/f'candidates_{round_id}_{side}.csv',scores)
        print(f'Step {round_id} {side} candidate {k}/{cfg.attempts}: {score:.2f}% | best {best:.2f}%',flush=True)
    history.extend(traces)
    return best_actor,best,cfg.attempts



@torch.no_grad()
def nashconv_error(attackers, receivers, p, q, cfg, seed):
    """Independent, batched Monte Carlo evaluation in error percentage points."""
    seed_all(seed)
    misses = 0
    total_frames = 0
    for start in range(0, cfg.nashconv_episodes, 512):
        count = min(512, cfg.nashconv_episodes - start)
        b = mix_rollout(attackers, receivers, p, q, count, cfg)
        misses += int((b['reward'] < 0).sum().item())
        total_frames += b['reward'].numel()
    return 100.0 * misses / total_frames


def nashconv_check(aa, rr, x, y, M, v, za, zr, ref_r, cfg, check_id):
    """Outer stopping test; all challengers face the SAME frozen Nash mixtures.

    Searches use the existing fixed-attempt `search` unchanged.  The Hoeffding
    bound certifies the gap for the discovered challengers, not the full policy
    space unless the learned oracles have separate approximation guarantees.
    """
    # Unique IDs avoid conflicting with normal population-expansion searches.
    probe_id = 1000000 + check_id
    challengers = {}
    for side in ('A', 'R'):
        opponents, eq, features = (rr, y, zr) if side == 'A' else (aa, x, za)
        difficulty = -(x @ M) if side == 'A' else M @ y
        warm = adaptive_probs(eq, difficulty, features, cfg) if cfg.rehearsal else None
        candidate, _, _ = search(side, opponents, eq, features, v, cfg, [],
                                 probe_id, initial=ref_r if side == 'R' else None,
                                 warm_probs=warm)
        challengers[side] = candidate

    # Each selected model gets FRESH episodes, separate from search/selection.
    base_seed = cfg.seed + 100000000 + check_id * 100
    incumbent = nashconv_error(aa, rr, x, y, cfg, base_seed)
    attack = nashconv_error([challengers['A']], rr, [1.], y, cfg, base_seed + 1)
    receive = nashconv_error(aa, [challengers['R']], x, [1.], cfg, base_seed + 2)

    # Keep the incumbent as an available strategy: empirical gap >= 0.
    tested_gap = max(incumbent, attack) - min(incumbent, receive)
    # Simultaneous 95%-style control across three evaluated policies AND all
    # adaptively chosen check rounds, via sum_k 6*delta/(pi^2*k^2)=delta.
    delta_k = 6.0 * cfg.nashconv_delta / (math.pi**2 * check_id**2)
    radius = 100.0 * math.sqrt(math.log(6.0 / delta_k) / (2.0 * cfg.nashconv_episodes))
    upper = tested_gap + 2.0 * radius
    # Only the stopping test's scratch checkpoint files are removed.
    for side in ('A', 'R'):
        (Path(cfg.out) / f'search_{probe_id}_{side}.pt').unlink(missing_ok=True)
    return dict(check=check_id, attackers=len(aa), receivers=len(rr),
                incumbent_error_pp=incumbent, new_attacker_error_pp=attack,
                new_receiver_error_pp=receive, tested_gap_pp=tested_gap,
                hoeffding_radius_pp=radius, upper_tested_gap_pp=upper,
                epsilon_pp=cfg.nashconv_epsilon, delta_k=delta_k,
                passes_test=int(upper <= cfg.nashconv_epsilon))


def write_csv(path,rows):
    if not rows: return
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def evaluate(name, aa, rr, x, y, cfg, clean=False):
    b=mix_rollout(aa,rr,x,y,cfg.test_episodes,cfg,clean=clean)
    err=error(b); ep_err=(b['reward']<0).float().mean(1)*100
    se=float(ep_err.std(unbiased=False)/math.sqrt(len(ep_err)))
    result={'matchup':name,'episodes':len(ep_err),'misclassification_pct':err,'accuracy_pct':100-err,'attacker_return':err-50,'error_se_pp':se,'mean_energy':float(b['used_energy'].sum(1).mean()),'mean_samples':float(b['used_samples'].sum(1).float().mean())}
    frame=[]
    for snr in [None,*cfg.snr]:
        mask=torch.ones_like(b['snr'],dtype=torch.bool) if snr is None else b['snr']==snr
        if not bool(mask.any()): continue
        for t in range(T):
            energy=b['used_energy'][mask,t]; blocks=b['block_energy'][mask,t].sum(0); iq=b['iq_energy'][mask,t].sum(0)
            share=blocks/blocks.sum().clamp_min(1e-9); iq=iq/iq.sum().clamp_min(1e-9)
            samples=b['used_samples'][mask,t].float()
            frame.append({'matchup':name,'snr_db':'all' if snr is None else snr,'frame':t+1,'episodes':int(mask.sum()),'energy_mean':float(energy.mean()),'energy_std':float(energy.std(unbiased=False)),'energy_fraction_initial':float(energy.mean()/max(cfg.energy,1e-9)),'beta_mean':float(b['rho_mean'][mask,t].mean()),'samples_mean':float(samples.mean()),'error_pct':float((b['reward'][mask,t]<0).float().mean()*100),**{f'p_samples_{k}':float((samples==k).float().mean()) for k in (8,16,24,32)},**{f'block_{k+1}_energy_share':float(share[k]) for k in range(4)},'real_energy_share':float(iq[0]),'imag_energy_share':float(iq[1])})
    episodes=[]
    for i in range(len(ep_err)):
        episodes.append({'matchup':name,'episode':i,'snr_db':float(b['snr'][i]),**{f'energy_f{t+1}':float(b['used_energy'][i,t]) for t in range(T)},**{f'samples_f{t+1}':int(b['used_samples'][i,t]) for t in range(T)},**{f'wrong_f{t+1}':int(b['reward'][i,t]<0) for t in range(T)}})
    print(f'{name:32s} error={err:6.2f}%  accuracy={100-err:6.2f}%  energy={result["mean_energy"]:6.2f}  samples={result["mean_samples"]:5.1f}',flush=True)
    return result,frame,episodes


def plots(out,results,frames,history,M,x,y,eq_history):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def save(name):
        plt.tight_layout(); plt.savefig(out/name,dpi=160,bbox_inches='tight'); plt.close()
    labels=[r['matchup'] for r in results]
    plt.figure(figsize=(10,5)); plt.barh(labels,[r['misclassification_pct'] for r in results],xerr=[1.96*r['error_se_pp'] for r in results]); plt.xlabel('Misclassification (%) — approximate 95% episode-level intervals'); plt.xlim(0,100); save('comparison.png')
    for field,title,file in [('energy_mean','Mean attacker energy per frame','energy_allocation.png'),('samples_mean','Mean receiver samples per frame','sample_allocation.png'),('error_pct','Frame misclassification (%)','frame_error.png')]:
        plt.figure(figsize=(9,5))
        for name in labels:
            f=[r for r in frames if r['matchup']==name and r['snr_db']=='all']
            if name.startswith('Clean') and field=='energy_mean': continue
            plt.plot([r['frame'] for r in f],[r[field] for r in f],marker='o',label=name)
        plt.xticks(range(1,T+1)); plt.xlabel('Frame'); plt.ylabel(title); plt.legend(fontsize=8); save(file)
    name='Proposed Nash vs PPO receiver' if 'Proposed Nash vs PPO receiver' in labels else labels[0]
    plt.figure(figsize=(9,5))
    for snr in sorted(set(r['snr_db'] for r in frames if r['snr_db']!='all')):
        f=[r for r in frames if r['matchup']==name and r['snr_db']==snr]
        plt.plot([r['frame'] for r in f],[r['energy_mean'] for r in f],marker='o',label=f'{snr} dB')
    plt.xlabel('Frame'); plt.ylabel('Mean energy'); plt.xticks(range(1,T+1)); plt.legend(); save('energy_by_snr.png')
    plt.figure(figsize=(8,5)); plt.imshow(M,vmin=0,vmax=100,aspect='auto'); plt.colorbar(label='Attacker error (%)'); plt.xlabel('Receiver index'); plt.ylabel('Attacker index'); save('payoff_matrix.png')
    plt.figure(figsize=(8,4)); plt.plot([r['step'] for r in eq_history],[r['value'] for r in eq_history],marker='o'); plt.xlabel('Expansion stage'); plt.ylabel('Restricted game value (%)'); save('equilibrium_history.png')
    if history:
        plt.figure(figsize=(10,5))
        for side in ('A','R'):
            for standard in (False,True):
                series=[r['error_pct'] for r in history if r['side']==side and r['phase'].startswith('PPO')==standard]
                if series:
                    w=min(10,len(series)); smooth=np.convolve(series,np.ones(w)/w,mode='valid'); plt.plot(np.arange(w,len(series)+1),smooth,label=('PPO' if standard else 'Proposed')+' '+side)
        plt.xlabel('Cumulative update index per method and side'); plt.ylabel('Training batch error (%)'); plt.legend(); save('training_curves.png')
    plt.figure(figsize=(8,4)); plt.bar(range(len(x)),x); plt.xlabel('Attacker policy index'); plt.ylabel('Nash probability'); save('attacker_mixture.png')
    plt.figure(figsize=(8,4)); plt.bar(range(len(y)),y); plt.xlabel('Receiver policy index'); plt.ylabel('Nash probability'); save('receiver_mixture.png')
    plt.figure(figsize=(9,5)); f=[r for r in frames if r['matchup']==name and r['snr_db']=='all']; bottom=np.zeros(T)
    for k in range(1,5):
        vals=np.array([r[f'block_{k}_energy_share'] for r in f]); plt.bar(range(1,T+1),vals,bottom=bottom,label=f'Samples {8*(k-1)+1}–{8*k}'); bottom+=vals
    plt.xlabel('Frame'); plt.ylabel('Fraction of perturbation energy'); plt.legend(); save('within_frame_energy.png')


def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preset',choices=['smoke','quick','research'],default='research')
    p.add_argument('--out',default='population8f_E350_B128_results'); p.add_argument('--resume',action='store_true')
    p.add_argument('--device',default='auto',choices=['auto','cpu','cuda'])
    p.add_argument('--seed',type=int,default=42); p.add_argument('--threads',type=int,default=2)
    p.add_argument('--energy',type=float,default=200.); p.add_argument('--samples',type=int,default=128)
    p.add_argument('--snr',type=float,nargs='+',default=[-5,0,5,10,15])
    p.add_argument('--hidden',type=int,default=48); p.add_argument('--cf',type=int,default=8)
    p.add_argument('--receiver-cf-episodes',type=int,default=24)
    p.add_argument('--receiver-cf-critic-weight',type=float,default=1.0)
    p.add_argument('--receiver-cf-actor-weight',type=float,default=1.0)
    p.add_argument('--receiver-cf-class-weight',type=float,default=0.25)
    p.add_argument('--receiver-entropy',type=float,default=0.02)
    p.add_argument('--receiver-class-entropy',type=float,default=0.005)
    p.add_argument('--receiver-decision-explore',type=float,default=0.08,
                   help='Training-only probability of uniform STOP/CONTINUE exploration')
    p.add_argument('--receiver-class-explore',type=float,default=0.02,
                   help='Training-only probability of uniform BPSK/QPSK exploration')
    p.add_argument('--attacker-energy-explore',type=float,default=0.10,
                   help='Training-only probability of uniform energy fraction exploration')
    p.add_argument('--attacker-direction-explore',type=float,default=0.05,
                   help='Training-only probability of isotropic Gaussian perturbation exploration')
    p.add_argument('--attacker-energy-entropy',type=float,default=0.04)
    p.add_argument('--attacker-direction-entropy',type=float,default=0.01)
    p.add_argument('--opponent-explore',type=float,default=0.10,
                   help='Uniform fraction of opponent selection during training, not evaluation')
    p.add_argument('--kl',type=float,default=.01); p.add_argument('--damping',type=float,default=.1); p.add_argument('--critic-lr',type=float,default=.002); p.add_argument('--ppo-lr',type=float,default=.001); p.add_argument('--ppo-epochs',type=int,default=4)
    p.add_argument('--delta',type=float,default=.05); p.add_argument('--cost',type=float,default=2.); p.add_argument('--admission',type=float,default=2.)
    # Outer game-level empirical NashConv stopping criterion (independent of candidate-search stopping).
    p.add_argument('--nashconv-epsilon',type=float,default=2.0,help='Whole-game empirical NashConv tolerance, in percentage points')
    p.add_argument('--nashconv-delta',type=float,default=0.05,help='Total confidence failure budget across all whole-game checks')
    p.add_argument('--nashconv-episodes',type=int,default=100000,help='Fresh Monte Carlo episodes per tested policy per check')
    p.add_argument('--nashconv-passes',type=int,default=3,help='Consecutive passing tests required to stop')
    p.add_argument('--eta',type=float,default=.7); p.add_argument('--temperature',type=float,default=.5); p.add_argument('--explore',type=float,default=.1); p.add_argument('--nash-mix',type=float,default=.6); p.add_argument('--rehearsal',type=int,default=0,help='Optional difficulty-diversity warmup updates per candidate before pure-Nash training')
    p.add_argument('--pop-cap',type=int,default=100); p.add_argument('--baseline-cycles',type=int,default=4); p.add_argument('--baseline-updates',type=int,default=None); p.add_argument('--no-baseline',action='store_true'); p.add_argument('--verbose',action='store_true')
    defaults={'smoke':dict(rounds=1,attempts=1,updates=2,warmup=2,pretrain=3,batch=8,critic_steps=2,cg=3,payoff_episodes=24,selection_episodes=24,admit_episodes=32,probe_episodes=24,test_episodes=48),'quick':dict(rounds=3,attempts=40,updates=35,warmup=35,pretrain=100,batch=48,critic_steps=8,cg=6,payoff_episodes=256,selection_episodes=256,admit_episodes=512,probe_episodes=128,test_episodes=1000),'research':dict(rounds=100,attempts=40,updates=300,warmup=300,pretrain=500,batch=128,critic_steps=15,cg=10,payoff_episodes=2000,selection_episodes=2000,admit_episodes=4000,probe_episodes=1000,test_episodes=10000)}
    for key in defaults['quick']: p.add_argument('--'+key.replace('_','-'),type=int,default=None)
    cfg=p.parse_args()
    for key,val in defaults[cfg.preset].items():
        if getattr(cfg,key) is None: setattr(cfg,key,val)
    if not (8*T<=cfg.samples<=32*T and cfg.samples%8==0 and cfg.energy>0 and 1<=cfg.pop_cap<=100 and 0<cfg.delta<1 and 0<cfg.kl and cfg.temperature>0 and 0<=cfg.nash_mix<=1 and 0<=cfg.eta<=1 and 0<=cfg.explore<=1): p.error('Invalid budget, population, confidence, KL or sampling configuration')
    for key in ('attempts','updates','batch','critic_steps','cg','cf','hidden','baseline_cycles','threads','payoff_episodes','selection_episodes','admit_episodes','probe_episodes','test_episodes','ppo_epochs'):
        if getattr(cfg,key)<1: p.error(f'{key} must be positive')
    if not (cfg.nashconv_epsilon>0 and 0<cfg.nashconv_delta<1 and cfg.nashconv_episodes>=1 and cfg.nashconv_passes>=1): p.error('Invalid NashConv stopping parameters')
    for key in ('rounds','warmup','pretrain','rehearsal','cost','admission'):
        if getattr(cfg,key)<0: p.error(f'{key} must be nonnegative')
    if min(cfg.receiver_cf_episodes,cfg.receiver_cf_critic_weight,cfg.receiver_cf_actor_weight,
           cfg.receiver_cf_class_weight,cfg.receiver_entropy,cfg.receiver_class_entropy,
           cfg.attacker_energy_entropy,cfg.attacker_direction_entropy)<0:
        p.error('Counterfactual and entropy parameters must be nonnegative')
    for name in ('receiver_decision_explore','receiver_class_explore','attacker_energy_explore',
                 'attacker_direction_explore','opponent_explore'):
        if not (0 <= getattr(cfg,name) < 1):
            p.error(f'{name} must be in [0,1)')
    if cfg.baseline_updates is not None and cfg.baseline_updates<0: p.error('baseline-updates must be nonnegative')
    return cfg



def population_main(c):
    import os
    torch.set_num_threads(c.threads)
    if c.device=='auto': c.device='cuda' if torch.cuda.is_available() else 'cpu'
    out=Path(c.out); out.mkdir(parents=True,exist_ok=True); path=out/'checkpoint.pt'
    history=[]; admissions=[]; eq_history=[]
    nashconv_checks=[]; nashconv_passes=0
    def restore(cls,sd):
        a=(cls(c.hidden, decision_explore=c.receiver_decision_explore,
               class_explore=c.receiver_class_explore) if cls is Receiver else cls(c.hidden)).to(c.device)
        a.load_state_dict(sd)
        return frozen(a)
    if c.resume:
        p=torch.load(path,map_location=c.device,weights_only=False)
        for k,val in p['config'].items():
            if k not in ('out','resume','rounds','device','threads','test_episodes','verbose'): setattr(c,k,val)
        aa=[restore(Attacker,s) for s in p['attackers']]; rr=[restore(Receiver,s) for s in p['receivers']]; ref_a=restore(Attacker,p['ref_a']); ref_r=restore(Receiver,p['ref_r']); za=p['za']; zr=p['zr']; M=np.array(p['M']); history=p['history']; admissions=p['admissions']; eq_history=p['eq_history']
        nashconv_checks=p.get('nashconv_checks', []); nashconv_passes=p.get('nashconv_passes', 0)
    else:
        seed_all(c.seed); ref_r=pretrain_receiver(c); ref_a=frozen(Attacker(c.hidden).to(c.device))
        print('Clean pretraining complete',flush=True)
        a,tr=train_candidate('A',[ref_r],[1.],[r_features(ref_r,ref_a,c)],c,c.warmup,initial=ref_a,tag='initial_A'); history+=tr
        print('Initial attacker trained',flush=True)
        r,tr=train_candidate('R',[a],[1.],[a_features(a,ref_r,c)],c,c.warmup,initial=ref_r,tag='initial_R'); history+=tr
        aa,rr=[a],[r]; za=[a_features(a,ref_r,c)]; zr=[r_features(r,ref_a,c)]; M=np.array([[payoff(a,r,c)]])
    x,y,v=nash(M)
    def save():
        eq_history.append(dict(step=len(aa)+len(rr)-2,attackers=len(aa),receivers=len(rr),value=v,support_a=int((x>1e-8).sum()),support_r=int((y>1e-8).sum()),restricted_gap=float(max(M@y)-min(x@M)))) if not eq_history or eq_history[-1]['step']!=len(aa)+len(rr)-2 else None
        tmp=path.with_suffix('.tmp'); torch.save(dict(config=vars(c),ref_a=ref_a.state_dict(),ref_r=ref_r.state_dict(),attackers=[a.state_dict() for a in aa],receivers=[r.state_dict() for r in rr],za=za,zr=zr,M=M.tolist(),x=x.tolist(),y=y.tolist(),history=history,admissions=admissions,eq_history=eq_history,nashconv_checks=nashconv_checks,nashconv_passes=nashconv_passes),tmp); tmp.replace(path)
        write_csv(out/'training.csv',history); write_csv(out/'admissions.csv',admissions); write_csv(out/'equilibrium.csv',eq_history); np.savetxt(out/'payoff.csv',M,delimiter=','); np.savetxt(out/'attacker_mixture.csv',x,delimiter=','); np.savetxt(out/'receiver_mixture.csv',y,delimiter=',')
        write_csv(out/'nashconv_checks.csv',nashconv_checks)
    save(); print(f'Population {len(aa)}x{len(rr)} value={v:.2f}%',flush=True)
    for rd in range(c.rounds):
        if nashconv_passes >= c.nashconv_passes:
            print('EMPIRICAL NASHCONV STOP: already satisfied in saved checkpoint',flush=True)
            break
        # Whole-game stopping probe; leave the ordinary expansion code below unchanged.
        check=nashconv_check(aa,rr,x,y,M,v,za,zr,ref_r,c,len(nashconv_checks)+1)
        nashconv_passes = nashconv_passes+1 if check['passes_test'] else 0
        check['consecutive_passes'] = nashconv_passes
        nashconv_checks.append(check)
        save()  # Persist both confidence accounting and consecutive-pass state for --resume.
        print(f"NashConv check {check['check']}: observed={check['tested_gap_pp']:.3f} pp "
              f"upper={check['upper_tested_gap_pp']:.3f} pp / epsilon={c.nashconv_epsilon:.3f} pp; "
              f"consecutive passes={nashconv_passes}/{c.nashconv_passes}",flush=True)
        if check['passes_test']:
            if nashconv_passes >= c.nashconv_passes:
                print('EMPIRICAL NASHCONV STOP: no population expansion this round',flush=True)
                break
            continue  # Re-test independently at the SAME frozen equilibrium.
        order=('R','A') if len(aa)>len(rr) else ('A','R')
        for side in order:
            if (side=='A' and len(aa)>=c.pop_cap) or (side=='R' and len(rr)>=c.pop_cap): continue
            step=len(aa)+len(rr)-1
            seed_all(c.seed+10000+step*1000)
            opp,eq,feat=(rr,y,zr) if side=='A' else (aa,x,za)
            warm=adaptive_probs(eq,-(x@M) if side=='A' else M@y,feat,c) if c.rehearsal else None
            candidate,score,k=search(side,opp,eq,feat,v,c,history,step,initial=ref_r if side=='R' else None,warm_probs=warm)
            seed_all(c.seed+8000000+step)
            incumbent=mix_rollout(aa,rr,x,y,c.admit_episodes,c)
            cb=mix_rollout([candidate],rr,[1.],y,c.admit_episodes,c) if side=='A' else mix_rollout(aa,[candidate],x,[1.],c.admit_episodes,c)
            gain=(error(cb)-error(incumbent))*(1 if side=='A' else -1)
            admissions.append(dict(step=step,side=side,candidates=k,selection_score=score,fresh_gain_pp=gain,admitted=1))
            if side=='A':
                M=np.vstack([M,[payoff(candidate,r,c) for r in rr]]); aa.append(candidate); za.append(a_features(candidate,ref_r,c))
            else:
                M=np.column_stack([M,[payoff(a,candidate,c) for a in aa]]); rr.append(candidate); zr.append(r_features(candidate,ref_a,c))
            x,y,v=nash(M); save(); (out/f'search_{step}_{side}.pt').unlink(missing_ok=True); print(f'Population {len(aa)}x{len(rr)} value={v:.2f}% gain={gain:+.2f} pp',flush=True)
        if len(aa)==len(rr)==c.pop_cap: break
    print(f'CHECKPOINT {len(aa)}x{len(rr)}; {len(history)} updates',flush=True)
    population_diagnostics(aa,rr,ref_a,ref_r,x,y,M,c,out)


def population_diagnostics(aa,rr,ref_a,ref_r,x,y,M,c,out):
    rows=[]; frames=[]; conditional=[]; policies=[]
    def summarize(b,s,case,detail=True):
        E=b['used_energy'].cpu().numpy(); N=b['used_samples'].cpu().numpy(); W=(b['reward']<0).cpu().numpy(); L=b['label'].cpu().numpy(); B=b['block_energy'].cpu().numpy(); I=b['iq_energy'].cpu().numpy(); G=F.normalize(b['g'],dim=-1).cpu().numpy(); ep=100*W.mean(1)
        row=dict(snr_db=s,case=case,episodes=len(E),error_pct=float(ep.mean()),se_pp=float(ep.std(ddof=1)/np.sqrt(len(ep))),energy=float(E.sum(1).mean()),samples=float(N.sum(1).mean()),max_energy=float(E.sum(1).max()),max_samples=int(N.sum(1).max()),bpsk_error_pct=float(100*W[L==0].mean()),qpsk_error_pct=float(100*W[L==1].mean()),iq_q_pct=float(100*I[...,1].sum()/max(I.sum(),1e-9)),direction_mean_norm=float(np.linalg.norm(G.mean((0,1)))))
        if detail:
            for t in range(T):
                frames.append(dict(snr_db=s,case=case,frame=t+1,energy=float(E[:,t].mean()),samples=float(N[:,t].mean()),error_pct=float(100*W[:,t].mean()),rho_mean=float(b['rho_mean'][:,t].mean()),**{f'p{n}_pct':float(100*(N[:,t]==n).mean()) for n in (8,16,24,32)},**{f'block{k+1}_pct':float(100*B[:,t,k].sum()/max(B[:,t].sum(),1e-9)) for k in range(K)}))
                if case=='Nash':
                    q=np.quantile(E[:,t],[.25,.75]); lo=E[:,t]<=q[0]; hi=E[:,t]>=q[1]
                    conditional.append(dict(snr_db=s,frame=t+1,low_energy=float(E[lo,t].mean()),high_energy=float(E[hi,t].mean()),low_samples=float(N[lo,t].mean()),high_samples=float(N[hi,t].mean()),low_error_pct=float(100*W[lo,t].mean()),high_error_pct=float(100*W[hi,t].mean())))
        return row
    def batches(ats,rs,ap,rp,n,ec,clean=False):
        return cat_batches([mix_rollout(ats,rs,ap,rp,min(512,n-j),ec,clean=clean) for j in range(0,n,512)])
    for i,s in enumerate(c.snr):
        ec=copy.copy(c); ec.snr=[s]
        for j,(name,ats,rs,ap,rp,clean) in enumerate([('Nash',aa,rr,x,y,False),('Clean',[None],rr,[1.],y,True),('Initial attacker',[ref_a],rr,[1.],y,False),('Initial receiver',aa,[ref_r],x,[1.],False)]):
            seed_all(c.seed+900000+i*100+j); rows.append(summarize(batches(ats,rs,ap,rp,c.test_episodes,ec,clean),s,name))
        for side,agents,probs in [('A',aa,x),('R',rr,y)]:
            for k,agent in enumerate(agents):
                seed_all(c.seed+1000000+i*10000+(0 if side=='A' else 5000)+k)
                b=batches([agent],rr,[1.],y,c.probe_episodes,ec) if side=='A' else batches(aa,[agent],x,[1.],c.probe_episodes,ec)
                row=summarize(b,s,side,False); row.update(policy=k,weight=float(probs[k]),**{f'energy_f{t+1}':float(b['used_energy'][:,t].mean()) for t in range(T)},**{f'samples_f{t+1}':float(b['used_samples'][:,t].float().mean()) for t in range(T)}); policies.append(row)
        print('Evaluation',s,'dB',[(r['case'],round(r['error_pct'],2)) for r in rows if r['snr_db']==s],flush=True)
    write_csv(out/'snr.csv',rows); write_csv(out/'frames.csv',frames); write_csv(out/'conditional.csv',conditional); write_csv(out/'policy_strategies.csv',policies)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4))
    for name in ['Nash','Clean','Initial attacker','Initial receiver']:
        z=[r for r in rows if r['case']==name]; ax.plot([r['snr_db'] for r in z],[r['error_pct'] for r in z],marker='o',label=name)
    ax.set(xlabel='SNR (dB)',ylabel='Misclassification (%)',title=f'{len(aa)} × {len(rr)} population'); ax.legend(); fig.tight_layout(); fig.savefig(out/'snr.png',dpi=160); plt.close(fig)
    for key,label in [('energy','Energy allocated'),('samples','Samples observed')]:
        fig,ax=plt.subplots(figsize=(7,4))
        for s in c.snr:
            z=[r for r in frames if r['case']=='Nash' and r['snr_db']==s]; ax.plot(range(1,T+1),[r[key] for r in z],marker='o',label=f'{s} dB')
        ax.set(xlabel='Frame',ylabel=label,xticks=range(1,T+1)); ax.legend(); fig.tight_layout(); fig.savefig(out/f'{key}.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(M,aspect='auto'); fig.colorbar(im,ax=ax,label='Attacker success (%)'); ax.set(xlabel='Receiver index',ylabel='Attacker index'); fig.tight_layout(); fig.savefig(out/'payoff.png',dpi=160); plt.close(fig)
    print('DONE',flush=True)

if __name__=='__main__':
    population_main(args())
