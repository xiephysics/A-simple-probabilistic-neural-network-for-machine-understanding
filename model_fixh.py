import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import pickle
#import random


class model():

    def __init__(self, num_visible, num_hidden, learning_rate=0.01, momentum_coefficient=0.5, use_cuda=True, seed=0):
        self.num_visible = num_visible
        self.num_hidden = num_hidden
        self.learning_rate = learning_rate
        self.momentum_coefficient = momentum_coefficient
        self.use_cuda = use_cuda
    
        np.random.seed(seed)
        self.weights = torch.zeros(num_visible, num_hidden)
        self.visible_bias = torch.zeros(num_visible)
        

        self.weights_momentum = torch.zeros(num_visible, num_hidden)
        self.visible_bias_momentum = torch.zeros(num_visible)
        

        if self.use_cuda:
            self.weights = self.weights.cuda()
            self.visible_bias = self.visible_bias.cuda()
            

            self.weights_momentum = self.weights_momentum.cuda()
            self.visible_bias_momentum = self.visible_bias_momentum.cuda()
            

    
    def sample_visible(self, hidden_probabilities):
        visible_activations = torch.matmul(hidden_probabilities, self.weights.t()) + self.visible_bias
        visible_probabilities = self._sigmoid(visible_activations)
        return visible_probabilities


    def sample_visible_binary(self, hidden_probabilities):
        visible_activations = torch.matmul(hidden_probabilities, self.weights.t()) + self.visible_bias
        visible_probabilities = self._sigmoid(visible_activations)
        visible_activations = (visible_probabilities >= self._random_probabilities(self.num_visible)).float()
        return visible_activations


    def update_parameters_ini(self, input_data, hidden_data):

        batch_size = input_data.size(0)

        negative_visible_probabilities = self.sample_visible(hidden_data)

        positive_associations = torch.matmul(input_data.t(), hidden_data)
        negative_associations = torch.matmul(negative_visible_probabilities.t(), hidden_data)
        
        # Update parameters
        self.weights_momentum *= self.momentum_coefficient 
        dw =  (positive_associations - negative_associations)
        
        self.weights_momentum += dw * self.learning_rate / batch_size
        self.weights += self.weights_momentum 
        


    def update_parameters(self, input_data, hidden_data):

        batch_size = input_data.size(0)

        negative_visible_probabilities = self.sample_visible(hidden_data)

        positive_associations = torch.matmul(input_data.t(), hidden_data)
        negative_associations = torch.matmul(negative_visible_probabilities.t(), hidden_data)
        
        # Update parameters
        self.weights_momentum *= self.momentum_coefficient 
        dw =  (positive_associations - negative_associations)
        
        self.visible_bias_momentum *= self.momentum_coefficient
        dvb =  torch.sum(input_data - negative_visible_probabilities, dim=0)
        
        
        
        self.weights_momentum += dw * self.learning_rate / batch_size
        self.visible_bias_momentum += dvb * self.learning_rate / batch_size
        


        self.weights += self.weights_momentum 
        self.visible_bias += self.visible_bias_momentum

        
        # Compute reconstruction error
        #error = torch.mean(torch.sum((input_data - negative_visible_probabilities)**2, dim=1))

        #return error





    def cost(self, input_data, hidden_data):

        # Calculate samples' activations
        activations = F.linear(hidden_data, self.weights, self.visible_bias)


        # Calculate the hidden term
        thr = torch.sum(self._log(activations), dim=1)

        two = torch.diagonal(torch.mm(input_data, torch.mm(self.weights, hidden_data.t())))

        # Calculate the visible term
        one = torch.mv(input_data, self.visible_bias)

        cost_value = -one - two + thr

        return cost_value


    def cost_loglike(self, input_data, hidden_data):

        # Calculate samples' activations
        activations = F.linear(hidden_data, self.weights, self.visible_bias)


        # Calculate the hidden term
        thr = torch.sum(self._log(activations), dim=1)

        two = torch.diagonal(torch.mm(input_data, torch.mm(self.weights, hidden_data.t())))

        # Calculate the visible term
        one = torch.mv(input_data, self.visible_bias)

        cost_value = one + two - thr


        return cost_value




    def saveParams(self, filename, best_assi):
        f = open(filename, 'wb')
        pickle.dump(best_assi, f)
        f.close()




    
    def _sigmoid(self, x):
        return 1 / (1 + torch.exp(-x))


    def _log(self, x):
        return torch.log(1 + torch.exp(x))



    def _random_probabilities(self, num):
        random_probabilities = torch.rand(num)

        if self.use_cuda:
            random_probabilities = random_probabilities.cuda()

        return random_probabilities

    
