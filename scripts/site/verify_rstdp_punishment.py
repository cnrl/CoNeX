"""Verify CoNeX supports negative payoff (punishment) in RSTDP.

Runs the real Payoff / Dopamine / SimpleRSTDP classes with a negative
payoff and prints dopamine and weight trajectories.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from pymonntorch import NeuronGroup, SynapseGroup, Network

from conex.behaviors.neurons import NeuronAxon
from conex.behaviors.synapses import (
    SynapseInit,
    WeightInitializer,
    PreSpikeCatcher,
    PostSpikeCatcher,
    PreTrace,
    PostTrace,
    SimpleRSTDP,
    SimpleDendriticInput,
)
from conex.behaviors.network import Dopamine, Payoff, TimeResolution


def run(payoff_value):
    net = Network(synapse_mode="SxD")
    net.add_behavior(0, TimeResolution(dt=1.0))
    net.add_behavior(1, Payoff(initial_payoff=0.0))
    net.add_behavior(2, Dopamine(tau_dopamine=10.0))
    pre = NeuronGroup(size=1, net=net, tag="pre", behavior=[NeuronAxon()])
    post = NeuronGroup(size=1, net=net, tag="post", behavior=[NeuronAxon()])
    SynapseGroup(
        net=net, src=pre, dst=post, tag="Proximal",
        behavior=[
            SynapseInit(),
            WeightInitializer(mode=0.5),
            SimpleDendriticInput(current_coef=1),
            PreSpikeCatcher(),
            PostSpikeCatcher(),
            PreTrace(tau_s=10.0),
            PostTrace(tau_s=10.0),
            SimpleRSTDP(a_plus=0.01, a_minus=0.002, tau_c=10.0),
        ],
    )
    net.initialize(info=False)
    syn = net.SynapseGroups[0]
    w0 = float(syn.weights.item())
    # causal pairing every 10 ms: pre at t, post at t+2 (within the 5 ms window)
    steps = 100
    for t in range(steps):
        pre_s = 1 if t % 10 == 0 else 0
        post_s = 1 if (t - 2) % 10 == 0 and t >= 2 else 0
        net.payoff = payoff_value if post_s else 0.0
        pre.spikes = torch.tensor([pre_s], dtype=torch.bool)
        post.spikes = torch.tensor([post_s], dtype=torch.bool)
        net.simulate_iteration()
    return w0, float(syn.weights.item()), float(net.dopamine_concentration)


if __name__ == "__main__":
    for p in (1.0, -1.0):
        w0, w1, dop = run(p)
        print(f"payoff={p:+.1f}  w0={w0:.6f}  w1={w1:.6f}  dw={w1 - w0:+.6f}  dop_final={dop:+.6f}")
    # dopamine sign check mid-run
    net = Network(synapse_mode="SxD")
    net.add_behavior(0, TimeResolution(dt=1.0))
    net.add_behavior(1, Payoff(initial_payoff=0.0))
    net.add_behavior(2, Dopamine(tau_dopamine=10.0))
    net.initialize(info=False)
    net.payoff = -1.0
    net.simulate_iteration()
    print(f"dopamine after one step with payoff=-1: {float(net.dopamine_concentration):+.6f}")
