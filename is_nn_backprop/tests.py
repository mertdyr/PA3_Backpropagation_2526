import math

import numpy as np
from .XorNet import XORNetBase
import traceback

class Test_Backprop:
    def __init__(self, weight, test_name):
        self.weight = weight
        self.test_name = test_name

    def run(self, sol):
        try:
            method = getattr(self, self.test_name)
            try:
                net = sol.XORNet()
            except:
                net = sol
            
            passed = method(net)
            return self.weight if passed else 0
            
        except Exception:
            traceback.print_exc()
            return 0

    @staticmethod
    def test_loss(net):
        net.init_random()
        losses = net.backprop(0.5, 5000)
        last_loss = losses[-1]
        threshold = 0.05
        if last_loss < threshold:
            print(f"Loss Test erfolgreich! Loss beträgt:({last_loss})")
            return True
        else:
            print(f"Loss Test fehlgeschlagen! Loss beträgt:({last_loss} und ist höher als der Schwellenwert {threshold}.")
            return False
    
    @staticmethod
    def test_weight_dimensions(net):
        if net.weights[0].shape == (2, 3):
            print(f"Test erfolgreich! Gewichtsmatrix für die erste Schicht hat die richtige Dimension: {net.weights[0].shape}")
        else:
            print(f"Test fehlgeschlagen! Gewichtsmatrix für die erste Schicht hat die falsche Dimension: {net.weights[0].shape}")
            return False

        if net.weights[1].shape == (1, 3):
            print(f"Test erfolgreich! Gewichtsmatrix für die zweite Schicht hat die richtige Dimension: {net.weights[1].shape}")
            return True
        else:
            print(f"Test fehlgeschlagen! Gewichtsmatrix für die zweite Schicht hat die falsche Dimension: {net.weights[1].shape}")
            return False
    
    @staticmethod
    def test_forward(net):
        net.init_random()
        net.backprop(0.5, 5000)
        x = tuple((data[0] for data in XORNetBase.data))
        o = tuple((data[1] for data in XORNetBase.data))
        y = len(o)*[None]
        for i, xi in enumerate(x):
            y[i] = net.forward(xi)
        mse = np.average((np.array(y) - o)**2)
        if mse != 0:
            print(f"Forward test fehlgeschlagen: \n\tErwarteter Output {tuple(zip(x, o))}\n\tErhaltener Output:"
                f"{tuple(zip(x, tuple(y)))}")
            return False
        else:
            print(f"Forward test erfolgreich: MSE ist {mse}")
            return True
    
    @staticmethod
    def test_fix_init(net):
        w_hidden = np.array([[0.5, -0.3, 0.1],
                            [-0.2, 0.4, -0.7]])
        w_out = np.array([[0.3, -0.5, 0.2]])
        net.init_weights([w_hidden, w_out])
        goal = [0.25932006617555936, 0.2559059518587023, 0.2536941479297961, 0.2522905175267631]  # Die ersten 4 Losses für eine feste Initialisierung
        losses = net.backprop(0.5, 4)
        for i in range(len(goal)):
            if not math.isclose(losses[i], goal[i], rel_tol=1e-4):
                print(f"Test Fix_init fehlgeschlagen! Loss: {round(losses[i], 4)}, erwartet: {round(goal[i], 4)}")
                return False
        print(f"Test Fix_init erfolgreich! Werte für gegebene Initialisierung entsprechen den Erwartungen.")
        return True

tests = [
        Test_Backprop(weight=1, test_name="test_loss"),
        Test_Backprop(weight=1, test_name="test_forward"),
        Test_Backprop(weight=1, test_name="test_fix_init")
    ]

def run_tests(net, tests):
    result = np.empty(len(tests), dtype=bool)
    for i, test in enumerate(tests):
        result[i] = test.run(net)
    return bool(sum(result)==len(tests))
