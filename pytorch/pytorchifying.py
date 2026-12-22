import torch

class Linear:
    def __init__(self, fan_in, fan_out, bias = True):
          self.weights = torch.randn((fan_in, fan_out)) / fan_in ** 0.5 #kaiming
          self.bias = torch.zeros(fan_out) if bias else None
    def __call__(self, x):
        self.out = x @ self.weights
        if self.bias:
             self.out += self.bias
        return self.out
    def parameters(self):
        params = [self.weights] + ([self.bias] if self.bias else [])
        return params

class Batchnorm1d:
    def __init__(self, dim, eps, momentum, training = True):
         self.eps = eps
         self.momentum = momentum
         self.training = training
         self.gamma = torch.ones(dim)
         self.beta = torch.zeros(dim)
         self.running_mean = torch.zeros(dim)
         self.running_std = torch.ones(dim)

    def __call__(self, x):
        if self.training:
            xmean = x.mean(0, keepdim = True) #batch mean
            xstd = x.std(0, keepdim = True) #batch std
            with torch.no_grad():
                self.running_mean = self.running_mean * (1 - self.momentum) + xmean * self.momentum
                self.running_std = self.running_std * (1 - self.momentum) + xstd * self.momentum  
        else:
            xmean = self.running_mean
            xstd = self.running_std

        xhat = (x - xmean)/(xstd + self.eps)
        self.out = self.gamma * xhat + self.beta
        return self.out
    
    def parameters(self):
        params = [self.gamma, self.beta]
        return params


class Tanh:
    def __call__(self, x):
        self.out = torch.tanh(x)
        return self.out
    
    def parameters(self):
        return []


        
         
         
         

             