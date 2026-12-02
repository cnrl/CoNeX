"""Measure the golden scenarios (3 periods = 1200 steps) at candidate gains,
to pick a default where the per-pairing change is visible but the weight stays
in [0, 1] for every golden case (d0, d100, d300, punishment).

Protocol: period=400, offset=2, tau_c=50, tau_dopamine=20, hard_bound, w0=0.5.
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


def run(a_plus, reward, reward_delay, steps=1200, period=400, offset=2,
        tau_c=50.0, tau_dopamine=20.0):
    net = Network(synapse_mode="SxD")
    net.add_behavior(0, TimeResolution(dt=1.0))
    net.add_behavior(1, Payoff(initial_payoff=0.0))
    net.add_behavior(2, Dopamine(tau_dopamine=tau_dopamine))
    pre = NeuronGroup(size=1, net=net, tag="pre", behavior=[NeuronAxon()])
    post = NeuronGroup(size=1, net=net, tag="post", behavior=[NeuronAxon()])
    SynapseGroup(net=net, src=pre, dst=post, tag="Proximal", behavior=[
        SynapseInit(), WeightInitializer(mode=0.5),
        SimpleDendriticInput(current_coef=1),
        PreSpikeCatcher(), PostSpikeCatcher(),
        PreTrace(tau_s=10.0), PostTrace(tau_s=10.0),
        SimpleRSTDP(a_plus=a_plus, a_minus=0.002, tau_c=tau_c,
                    w_min=0.0, w_max=1.0,
                    positive_bound="hard_bound", negative_bound="hard_bound"),
    ])
    net.initialize(info=False)
    syn = net.SynapseGroups[0]
    rt = offset + reward_delay
    w0 = float(syn.weights.item())
    w = w0
    c_at_reward, dop_at_reward = None, None
    for t in range(steps):
        pre_s = 1 if t % period == 0 else 0
        post_s = 1 if (t - offset) % period == 0 and t >= offset else 0
        payoff = reward if (t - rt) % period == 0 and t >= rt else 0.0
        net.payoff = payoff
        pre.spikes = torch.tensor([pre_s], dtype=torch.bool)
        post.spikes = torch.tensor([post_s], dtype=torch.bool)
        net.simulate_iteration()
        w = float(syn.weights.item())
        if payoff != 0.0:
            c_at_reward = float(syn.c.item())
            dop_at_reward = float(net.dopamine_concentration)
    return {
        "w_end": w, "dw": w - w0,
        "c_left": c_at_reward, "dop": dop_at_reward,
        "saturated": (w >= 1.0 - 1e-9) or (w <= 0.0 + 1e-9),
    }


if __name__ == "__main__":
    cases = [("d0", 1.0, 0), ("d100", 1.0, 100), ("d300", 1.0, 300),
             ("punish_d100", -1.0, 100)]
    for ap in (0.01, 0.03, 0.05):
        print(f"\na_plus = {ap}")
        for name, reward, delay in cases:
            r = run(ap, reward, delay)
            sat = "  <-- SATURATES" if r["saturated"] else ""
            print(f"  {name:14s} w_end={r['w_end']:.4f}  dw={r['dw']:+.4f}  "
                  f"c_left={r['c_left']:.5f}  dop={r['dop']:.3f}{sat}")
