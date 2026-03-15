
#####################
# Bitte schauen Sie sich 
# erst die Erklärungen zu 
# diesem Code im File 
# "BackProp.ipynb" an.
#####################

import numpy as np

from is_nn_backprop import XORNetBase

def sigmoid(x):
    return 1/(1+np.exp(-x))

def sigmoid_derivative(fx):
    return fx * (1 - fx)

class XORNet(XORNetBase):
    def __init__(self):
        super().__init__()
        
    def forward(self, x):
        _, fx_hidden, y = self.forward_implementation(x)
        self.x = x
        self.fx_hidden = fx_hidden
        self.y = float(y[0])
        return 1 if self.y>0.5 else 0

    def backprop(self, eta, epochs):
        '''This is the implementation for the Backpropagation Algorithm where the
        two functions forward_implementation and backprop_implementation are called.
        Input: Lernrate, Anzahl an Lernepochen
        Output: Average Losses pro Epoche
        '''
        losses = np.empty(epochs)
        for epoch in range(epochs):
            loss = 0
            delta_w_out_sum = np.zeros_like(self.weights[1])
            delta_w_hidden_sum = np.zeros_like(self.weights[0])

            for i, sample in enumerate(self.data):
                x, o = sample
                x, fx_hidden, y = self.forward_implementation(x)

                error, delta_w_hidden, delta_w_out = self.backprop_implementation(eta, x, o, y, fx_hidden)

                delta_w_out_sum += delta_w_out
                delta_w_hidden_sum += delta_w_hidden

                loss += np.mean(error ** 2)

            #update
            self.weights[0] += delta_w_hidden_sum
            self.weights[1] += delta_w_out_sum

            # Durchschnittlichen Fehler
            average_loss = loss / len(self.data)
            losses[epoch] = average_loss

        return losses
        
    def forward_implementation(self, x):
        x_ext = np.append(x, -1)  # Eingabe um Bias erweitern

        """
        Execute forward step

        position arguments:
            x -- Netz Input
        
        return 
            x_ext -- input extended by bias
            fx_hidden -- output of hidden layer
            y -- output of output layer
        
        TODO @students: implementation for fx_hidden and y
        """

        s_hidden = self.weights[0] @ x_ext  #Matrix multiplication: (2Rows,3Columns) @ (3Rows,1Column) = (2Rows,1Column)
        fx_hidden = sigmoid(s_hidden)  # Sigmoid activation
        fx_hidden = np.append(fx_hidden, -1)  # um Bias erweitert

        s_out = self.weights[1] @ fx_hidden  # (1,3) @ (3,1) = (1,1)
        y = sigmoid(s_out)  # Sigmoid activation
        return x_ext, fx_hidden, y
    
    def backprop_implementation(self, eta, x, o, y, fx_hidden):  
        # Fehlerberechnung
        
        """
        Execute backpropagation step

        position arguments:
            eta -- Lernrate
            x -- Netzinput
            o -- expected output
            y -- actual output
            fx_hidden -- output of hidden layer

        return
            error -- error
            delta_w_hidden -- weight change of hidden layer
            delta_w_out -- weight change of output layer 
        
        TODO @students: implementation for error, delta_w_out and delta_w_hidden
        """

        error = o - y

        delta_out = error * sigmoid_derivative(y)
        delta_w_out = eta * delta_out * fx_hidden.reshape(1, -1) # delta_w = lernrate* delta * inputs hidden layer

        fx_hidden_no_bias = fx_hidden[:2]
        w_out_no_bias = self.weights[1][:, :2] #All rows first 2 cols(no bias)
        delta_hidden = (sigmoid_derivative(fx_hidden_no_bias) *
                        (delta_out * w_out_no_bias).flatten()) # always should 1d array for multiplying(because of delta out) so I used flatten method


        delta_w_hidden = eta * np.outer(delta_hidden, x) 
                
        return error, delta_w_hidden, delta_w_out
