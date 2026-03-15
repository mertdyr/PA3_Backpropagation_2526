#!/usr/bin/env python3

from BackProp import XORNet

net = XORNet()
net.show()

net.init_random()
net.show()

losses = net.backprop(0.5, 5000)
net.graph_loss(losses)

x = XORNet.data[0][0]
y = net.forward(x)
print(f"Output XORNet({x}: {y})")
net.show()
