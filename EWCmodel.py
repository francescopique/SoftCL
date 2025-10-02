from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from torch.autograd import Variable
import torch.utils.data


def variable(t: torch.Tensor, use_cuda=True, **kwargs):
    if torch.cuda.is_available() and use_cuda:
        t = t.cuda()
    return Variable(t, **kwargs)

class EWCmodel(object):
    def __init__(self, model: nn.Module, dataset: torch.empty(0), targets: torch.empty(0)):
        self.model = model          # model you want to retrain
        self.dataset = dataset      # previous input training dataset
        self.targets = targets      # previous output training dataset
        
        self.params = {n: p for n, p in self.model.named_parameters() if p.requires_grad}
        self._means = {}
        self.precision_matrices = self._diag_fisher()
        
        for n, p in deepcopy(self.params).items():
            self._means[n] = variable(p.data)
            
    def _diag_fisher(self):
        precision_matrices = {}
        for n, p in deepcopy(self.params).items():
            p.data.zero_()
            precision_matrices[n] = variable(p.data)
            
        self.model.eval()
        self.model.zero_grad()
        model_total = variable(torch.empty(0))
        loss_function = nn.MSELoss()
        for t in range(self.dataset.shape[0]):
            model_out = self.model.forward(self.dataset[t, :].unsqueeze(0).unsqueeze(0))
            model_total = torch.cat((model_total, model_out), 0)
        # print(model_total.shape)
        # print(self.targets.shape)
        # print(model_total[50:, 0, :].view(-1).shape)
        # print(self.targets[50:,  :].view(-1).shape)
        loss = loss_function(model_total[:, 0, :].view(-1), self.targets[:,  :].reshape(-1))
        loss.backward(retain_graph=True)     
        for n, p in self.model.named_parameters():
            #print(p.shape)
            #print(precision_matrices[n])
            precision_matrices[n].data += p.grad.data ** 2
            
        precision_matrices = {n: p for n, p in precision_matrices.items()}
        return precision_matrices
    
    def penalty(self):
        fisher_loss = 0
        for n, p in self.model.named_parameters():
            _loss = self.precision_matrices[n] * (p - self._means[n]) ** 2
            fisher_loss += _loss.sum()
        return fisher_loss