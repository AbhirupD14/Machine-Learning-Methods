import numpy as np
import random

class NeuralNet:
    def __init__(self, dims, finalTransform = "sign", random_init = False):
        self.dims = dims
        self.w = []
        self.layer_segments = []
        self.bias_segments = []
        self.finalTransform = finalTransform
        current_w_size = 0
        
        for layer in range( 1, len(self.dims ) ):
            prev_dim = self.dims[layer - 1] + 1   # +1 for bias node
            cur_dim = self.dims[layer]
            
            # weights
            layer_w_size = cur_dim * prev_dim
            self.layer_segments.append( current_w_size )
            current_w_size += layer_w_size
            
            if random_init:
                # initialize to very small random values
                self.w.extend([random.uniform(-1e-3, 1e-3) for _ in range(layer_w_size)])
            else:
                # default constant initialization
                self.w.extend([0.15] * layer_w_size)
            
        
        print( f"Final Transform has been set to {self.finalTransform}" )

    # Helper functions to get internal variables for architecture
    def getDims(self):
        return self.dims
    
    def getWeights(self):
        w = self.w
        return w
    
    def getLayerSegments(self):
        return self.layer_segments
    
    # Get specific weight
    def getWeight( self, layer, i, j ):
        layer_dim = self.dims[layer-1] + 1   # +1 for bias
        layer_start = self.layer_segments[layer-1]
        idx = layer_start + i * layer_dim + j
        return self.w[idx]
    
    # Set specific weight, return the new value at that index
    def setWeight( self, value, layer, i, j ):
        layer_dim = self.dims[layer-1] + 1   # +1 for bias
        layer_start = self.layer_segments[layer-1]
        idx = layer_start + i * layer_dim + j
        self.w[idx] = value
        return self.w[idx]

    def setWeightByIdx( self, value, idx ):
        self.w[idx] = value
        return self.w[idx]
    
    def setAllWeights( self, newWeights ):
        self.w = newWeights
    # Different activation functions
    def identity(self, signal):
        return signal

    def tanh(self, signal):
        return np.tanh(signal)

    def sign(self, signal):
        return np.sign(signal)
    
    # Choose the transform for the final output node
    def setFinalTransform( self, type ):
        if type not in ["identity", "sign", "tanh"]:
            print( "Invalid transform" )
            return
        
        self.finalTransform = type
        
        print( f"Final Transform has been set to {self.finalTransform}" )
        
        return
    
    def forwardPass(self, X):
        # helps with dimension errors because the batched version expects 2D matrices
        # resize incase we pass in 1D arrays
        if X.ndim == 1:
            X = X.reshape(1,-1) 
        batch_size = X.shape[0]
        activations = [np.hstack([X, np.ones((batch_size, 1))])]  # add bias
        signals = []

        for layer in range(1, len(self.dims)):
            prev_dim = self.dims[layer-1] + 1
            cur_dim = self.dims[layer]
            w_start = self.layer_segments[layer-1]

            W = np.array(self.w[w_start : w_start + cur_dim * prev_dim]).reshape(cur_dim, prev_dim)

            prev_output = activations[-1]
            s = W @ prev_output.T
            signals.append(s.T)

            # activation functions
            if layer == len(self.dims)-1:
                if self.finalTransform == "identity":
                    a = s.T
                elif self.finalTransform == "tanh":
                    a = np.tanh(s.T)
                else:
                    a = np.sign(s.T)
            else:
                a = np.tanh(s.T)
                a = np.hstack([a, np.ones((batch_size,1))])  # add bias
            activations.append(a)

        return activations, signals

    def backProp(self, activations, signals, eta, Y, lmbda = 0.0):

        if not isinstance(Y, np.ndarray):
            Y = np.array([Y])

        if Y.ndim == 0:
            Y = Y.reshape(1, 1)   # convert scalar or 1D vector to matrix
        elif Y.ndim == 1:
            Y = Y.reshape(-1, 1)
        batch_size = Y.shape[0]
        gradient_w = np.zeros_like(self.w)
        L = len(self.dims) - 1
        deltas = [None] * (L + 1)

        for l in range(L, 0, -1):
            if l == L:
                # Output layer delta
                a = activations[l]
                if self.finalTransform == "tanh":
                    delta = 0.5 * (a - Y) * (1 - a**2)
                elif self.finalTransform == "identity":
                    delta = 0.5 * (a - Y)
                else:
                    delta = 0.5 * (a - Y)
            else:
                # Hidden layer delta
                W_next = np.array(
                    self.w[self.layer_segments[l]: self.layer_segments[l] + (self.dims[l+1] * (self.dims[l] + 1))]
                ).reshape(self.dims[l+1], self.dims[l] + 1)

                s = signals[l-1]
                deriv = 1 - np.tanh(s)**2
                delta = deriv * (deltas[l+1] @ W_next[:, :-1])  # don't backprop through bias

            deltas[l] = delta

            # in the batched version the gradient becomes the sum 
            grad_W = delta.T @ activations[l-1] 

            # Store gradient in flattened vector
            w_start = self.layer_segments[l-1]
            w_end = w_start + grad_W.size

            if lmbda: # if weight decay is wanted update the gradient
                W_current = np.array(self.w[w_start:w_end]).reshape(grad_W.shape)
                w = W_current.copy()
                w[:, -1] = 0  # parse out the bias term
                grad_W += 2 * lmbda * w

            gradient_w[w_start:w_end] = grad_W.flatten()
            self.w[w_start:w_end] -= eta * grad_W.flatten() / batch_size

        return gradient_w