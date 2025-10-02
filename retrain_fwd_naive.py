# -*- coding: utf-8 -*-
"""
Created on Thu Nov 14 10:20:55 2019

@author: Hari
convert matlab to numpy
"""

#import matlab.engine
import os
import time

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import scipy.io
from datetime import date
use_cuda = torch.cuda.is_available()
#device = torch.device('cuda:0' if use_cuda else 'cpu')
device = torch.device('cpu')

class LSTM(nn.Module):
    def __init__(self, input_size=1, hidden_layer_size=100, output_size=1):
        super(LSTM,self).__init__()
        self.hidden_layer_size = hidden_layer_size

        self.lstm = nn.RNN(input_size, hidden_layer_size)

        self.linear = nn.Linear(hidden_layer_size, output_size)
        self.out_act = nn.Tanh()

        self.hidden_cell = torch.zeros(1,1,self.hidden_layer_size).to(device)


    def forward(self, input_seq):
        lstm_out, self.hidden_cell = self.lstm(input_seq, self.hidden_cell)
        predictions = self.linear(lstm_out)
        predictions = self.out_act(predictions)
        return predictions

    def reset(self):
        self.hidden_cell = torch.zeros(1,1,self.hidden_layer_size).to(device)






mat_contents = scipy.io.loadmat('retraining_data_naive.mat')
inp = np.array(mat_contents["inp"])
endpos = np.array(mat_contents["out"])

mat_contents = scipy.io.loadmat('data.mat')
endpos_scaling = np.array(mat_contents["out"])


# normalize the datasets
scaler_out = MinMaxScaler(feature_range=(-1, 1))
scaler_out.fit(endpos_scaling)

# Divide data into train and test components
total_seq = endpos.shape[0]
#train_seq = 6999
ratio = 0.7
train_seq = round(total_seq*ratio)
test_seq = total_seq - train_seq

# assign train test data
train_data = endpos[4:train_seq, :]
test_data = endpos[train_seq:, :]
#inp_train_data = np.concatenate((ini[:,1:train_seq], endpos[:,:train_seq-1], endori[:,:train_seq-1],endpos[:,-1:train_seq-2], endori[:,-1:train_seq-2],endpos[:,-2:train_seq-3], endori[:,-2:train_seq-3]), axis=0)
inp_train_data = np.concatenate((inp[3:train_seq-1, :],
 inp[2:train_seq-2, :],
 inp[1:train_seq-3, :],
 inp[:train_seq-4, :],
 endpos[3:train_seq-1, :],
 endpos[2:train_seq-2, :],
 endpos[1:train_seq-3, :],
 endpos[:train_seq-4, :],), axis=1 )



inp_test_data = np.concatenate((inp[train_seq-1:-1,:],
 inp[train_seq-2:-2,:],
 inp[train_seq-3:-3,:],
 inp[train_seq-4:-4,:], 
 endpos[train_seq-1:-1,:],
 endpos[train_seq-2:-2,:],
 endpos[train_seq-3:-3,:],
 endpos[train_seq-4:-4,:],), axis=1)



inp_data_normalized = inp_train_data
inp_data_normalized = torch.FloatTensor(inp_data_normalized).to(device) # To make the tensor a 3D for use with lstm cell
inp_test_normalized = inp_test_data
inp_test_normalized = torch.FloatTensor(inp_test_normalized).to(device) # To make the tensor a 3D for use with lstm cell
#train_data = scaler.fit_transform(train_data)
train_data = torch.FloatTensor(train_data).to(device)
test_data = torch.FloatTensor(test_data).to(device)


# Decide network layer structure
saved_params = scipy.io.loadmat('fwdmodel_properties.mat')
input_size=saved_params['input_size']
hidden_size=saved_params['hidden_size']
output_size=saved_params['output_size']
ftrain_data = saved_params['train_data']
ftest_data = saved_params['test_data']
ftrain_data = torch.from_numpy(ftrain_data).unsqueeze(1).float().to(device)
ftest_data = torch.from_numpy(ftest_data).unsqueeze(1).float().to(device)
model = LSTM(input_size.item(), hidden_size.item(), output_size.item())
model.load_state_dict(torch.load('fwdmodel.pth',map_location=torch.device('cpu')))
model.float().to(device)



loss_function = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0005,weight_decay=1e-5) # how did you choose the learning rate?
#optimizer.load_state_dict(torch.load('optimizer_fwd.pth')) # load the optimizer state


# begin training
EPOCHS = 100
total_loss = np.zeros(EPOCHS)
total_loss_sc = np.zeros(EPOCHS)
model.train()
tempo = time.time()
# EWC initialize
for epoch in range(EPOCHS):
    fmodel_total = torch.empty(0).to(device)
    test_total = torch.empty(0) .to(device)

    optimizer.zero_grad() # clear the accumulated gradients
    model.reset()
    # get inputs ready for the network
    targets = train_data
    for t in range(inp_data_normalized.shape[0]):
        fmodel_out = model.forward(inp_data_normalized[t, :].unsqueeze(0).unsqueeze(0))
        fmodel_total = torch.cat((fmodel_total, fmodel_out), 0)

    loss = loss_function(fmodel_total[:,0, :], train_data[:, :])
    loss.backward(retain_graph=True)
    optimizer.step()
    print('epoch:', epoch,'train loss:', loss.item()*1000)
    total_loss[epoch] = loss.item()

    fmodel_total_sc = torch.from_numpy(scaler_out.inverse_transform(fmodel_total[:,0,:].detach().numpy()))
    train_data_sc = torch.from_numpy(scaler_out.inverse_transform(train_data[:,:].detach().numpy()))
    
    loss_sc = loss_function(fmodel_total_sc[:, :], train_data_sc[:, :])
    total_loss_sc[epoch] = loss_sc.item()


elapsed = time.time() - tempo
print('elapsed time:', elapsed)

#plot learning curve
plt.figure()
plt.plot(total_loss, label = "training loss")  # traning loss
plt.xlabel("Epochs")
plt.legend()
plt.show()
#plt.figure()
#plt.plot(test_total[:,:,0].data.numpy())
#plt.plot(test_data[:,0].data.numpy())
#plt.show()


plt.figure()
plt.plot(np.sqrt(total_loss_sc), label = "retraining loss")  # traning loss
plt.xlabel("Epochs")
plt.ylabel("RMSE [mm]")
plt.legend()
plt.savefig("retraining_fwd/loss_18_naive.png", bbox_inches = 'tight')
plt.show()




torch.save(model.state_dict(),  'fwdmodel_retrained_naive.pth')

scipy.io.savemat('retraining_fwd/loss_retrain_fwd_naive_18.mat',{'loss_MSE': total_loss_sc} )

#scipy.io.savemat('loss_retrain_fwd.mat',{'training_loss': total_loss} )
#torch.save(optimizer.state_dict(), 'optimizer_fwd_naive.pth')