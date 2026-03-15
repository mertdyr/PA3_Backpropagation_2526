#!/usr/bin/env python3

from BackProp import XORNet
from is_nn_backprop import tests, run_tests

net = XORNet()

run_tests(net, tests)
