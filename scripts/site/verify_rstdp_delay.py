"""Design the delayed-reward RSTDP protocol and measure it with real CoNeX.

Protocol: one causal pairing every `period` ms (pre at k*period, post at
k*period + offset). The reward (payoff) arrives `rewardDelay` ms AFTER the post
spike. Eligibility c is kicked at the post spike, decays with tau_c, and the
(delayed) dopamine converts the remaining c into a weight change.

Measures: (1) weight change vs rewardDelay (should shrink with delay),
(2) whether the weight stays bounded over a long run, (3) punishment sign,
(4) dopamine returns to ~0 between rewards.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from pymonntorch import NeuronGroup, SynapseGroup, Network

from conex.behaviors.neurons import NeuronAxon
from conex.behaviors.synapses import (
    SynapseInit, WeightInitializer, PreSpikeCatcher, PostSpikeCatcher,
    PreTrace, PostTrace, SimpleRSTDP, SimpleDendriticInput,
)
from conex.behaviors.network import Dopamine, Payoff, TimeResolution


def build(reward, period=400, offset=2, rewardDelay=100, tau_c=50.0,
          tau_dopamine=20.0, a_plus=0.01, a_minus=0.002, w0=0.5,
          bound="hard_bound", steps=4000):
    net = Network(synapse_mode="SxD")
    net.add_behavior(0, TimeResolution(dt=1.0))
    net.add_behavior(1, Payoff(initial_payoff=0.0))
    net.add_behavior(2, Dopamine(tau_dopamine=tau_dopamine))
    pre = NeuronGroup(size=1, net=net, tag="pre", behavior=[NeuronAxon()])
    post = NeuronGroup(size=1, net=net, tag="post", behavior=[NeuronAxon()])
    SynapseGroup(net=net, src=pre, dst=post, tag="Proximal", behavior=[
        SynapseInit(), WeightInitializer(mode=w0),
        SimpleDendriticInput(current_coef=1),
        PreSpikeCatcher(), PostSpikeCatcher(),
        PreTrace(tau_s=10.0), PostTrace(tau_s=10.0),
        SimpleRSTDP(a_plus=a_plus, a_minus=a_minus, tau_c=tau_c,
                    w_min=0.0, w_max=1.0,
                    positive_bound=bound, negative_bound=bound),
    ])
    net.initialize(info=False)
    syn = net.SynapseGroups[0]
    w0v = float(syn.weights.item())
    w = [w0v]
    dop = []
    for t in range(steps):
        pre_s = 1 if t % period == 0 else 0
        post_s = 1 if (t - offset) % period == 0 and t >= offset else 0
        rt = offset + rewardDelay
        payoff = reward if (t - rt) % period == 0 and t >= rt else 0.0
        net.payoff = payoff
        pre.spikes = torch.tensor([pre_s], dtype=torch.bool)
        post.spikes = torch.tensor([post_s], dtype=torch.bool)
        net.simulate_iteration()
        w.append(float(syn.weights.item()))
        dop.append(float(net.dopamine_concentration))
    return w0v, w, dop


if __name__ == "__main__":
    print("=== weight change vs rewardDelay (reward=+1, hard_bound, 4000 ms = 10 pairings) ===")
    for d in (0, 25, 50, 100, 150, 200, 300):
        w0, w, _ = build(1.0, rewardDelay=d)
        print(f"delay={d:4d} ms  w0={w0:.4f}  w_end={w[-1]:.4f}  dw={w[-1]-w0:+.4f}  wmax={max(w):.4f}  wmin={min(w):.4f}")

    print("\n=== punishment (reward=-1, delay=100, hard_bound) ===")
    w0, w, _ = build(-1.0, rewardDelay=100)
    print(f"w0={w0:.4f}  w_end={w[-1]:.4f}  dw={w[-1]-w0:+.4f}  wmax={max(w):.4f}  wmin={min(w):.4f}")

    print("\n=== no reward (reward=0) -> weight should stay at w0 ===")
    w0, w, _ = build(0.0, rewardDelay=100)
    print(f"w0={w0:.4f}  w_end={w[-1]:.4f}  dw={w[-1]-w0:+.6f}")

    print("\n=== dopamine just before each reward (delay=100, period=400, tau_dopamine=20) ===")
    w0, w, dop = build(1.0, rewardDelay=100, steps=1200)
    rt = 2 + 100
    for k in range(1, 4):
        t = k * 400 + rt - 1  # one step before the k-th reward
        print(f"reward #{k} at t={k*400+rt}: dopamine just before = {dop[t]:+.5f}")
