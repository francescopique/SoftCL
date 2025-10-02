# -*- coding: utf-8 -*-
"""
Created on Fri Nov 15 16:35:01 2019

@author: root
"""
#import matlab.engine


import torch
import torch.nn as nn
import time
#from pykeops.torch import LazyTensor
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from EWCmodel import EWCmodel
#from model_utils import LSTM
import scipy.io
from torch.distributions import normal
device = torch.device('cpu')

class MLP(nn.Module):
    def __init__(self, input_size=1, hidden_layer_size=150, output_size=1, batch_size=50):
        super(MLP, self).__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_layer_size = hidden_layer_size
        self.batch_size = batch_size
        self.lay1 = nn.Linear(input_size,hidden_layer_size)
        self.lay2 = nn.Linear(hidden_layer_size, output_size)
        self.act = nn.Tanh()
        self.act_hidden = nn.Tanh()
        
    def forward(self, input_seq):
        predictions = self.lay1(input_seq)
        predictions = self.act(predictions)
        predictions = self.lay2(predictions)
        predictions = self.act(predictions)
        return predictions
        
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


saved_params = scipy.io.loadmat('fwdmodel_properties.mat')
input_size=saved_params['input_size']
hidden_size=saved_params['hidden_size']
output_size=saved_params['output_size']
ftrain_data = saved_params['train_data']
ftest_data = saved_params['test_data']
ftrain_data = torch.from_numpy(ftrain_data).unsqueeze(1).float().to(device)
ftest_data = torch.from_numpy(ftest_data).unsqueeze(1).float().to(device)
fmodel = LSTM(input_size.item(), hidden_size.item(), output_size.item())
fmodel.load_state_dict(torch.load('fwdmodel_retrained_ewc.pth',map_location=torch.device('cpu')))
fmodel.float().to(device)




# load fwd model training data for scaling
# againj, task must be the same, always use the same data
mat_contents = scipy.io.loadmat('data.mat')
inp_data = np.array(mat_contents["inp"])
endpos_data = np.array(mat_contents["out"])

#task 1


# task cirlce



#define first task circle (with initial transient)
freq = 5
R = 60
tot_time= 4
time_seq = np.linspace(0,tot_time,freq*tot_time)
# give a circular trajectory to follow in XY-space

xtarg = np.array([endpos_data[0,0]  + 0.5*R*np.cos((1.5*np.pi + 2*np.pi*freq*time_seq[0:10]))]).T 
ytarg = np.array([endpos_data[0,1] + 0.5*R + 0.5*R*np.sin((1.5*np.pi + 2*np.pi*freq*time_seq[0:10]))]).T 
ztarg = np.array([-endpos_data[0,2] + 0.0*np.sin((2*np.pi*freq*time_seq[0:10]))]).T 

freq = 10
R = 60
tot_time= 4
time_seq = np.linspace(0,tot_time,freq*tot_time)

xtarg2  = np.array([endpos_data[0,0] + R*np.cos((0.5*np.pi + 2*np.pi*freq*time_seq))]).T 
ytarg2 = np.array([endpos_data[0,1] + R*np.sin((0.5*np.pi + 2*np.pi*freq*time_seq))]).T 
ztarg2 = np.array([-endpos_data[0,2] + 0.0*np.sin((2*np.pi*freq*time_seq))]).T 



xtarg = np.concatenate((xtarg,xtarg2))
ytarg = np.concatenate((ytarg,ytarg2))
ztarg = - np.concatenate((ztarg,ztarg2))




plt.plot(endpos_data[:,0],endpos_data[:,1], 'bo',alpha = 0.1,label  = 'workspace')
plt.plot(xtarg,ytarg ,'ro',label = 'target' )
plt.xlabel('[mm]')
plt.ylabel('[mm]')
plt.legend()
#plt.plot(input_seq[-1,:,0].data.numpy(), input_seq[-1,:,1].data.numpy(), 'o')
plt.axis('equal')
plt.show()

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(endpos_data[:,0],endpos_data[:,1],-endpos_data[:,2],'bo',alpha=0.1)
ax.scatter(xtarg,ytarg,ztarg,'ro')
plt.show()



#initialize scalers
scaler_out = MinMaxScaler(feature_range=(-1, 1))
endpos_data = scaler_out.fit_transform(endpos_data)
# max newtons to octopus simulator = 5
#scaler_in = MinMaxScaler(feature_range=(0, 5)) # change values according to desidered max bits of pressure
scaler_in = MinMaxScaler(feature_range=(-1, 1))
inp_data = scaler_in.fit_transform(inp_data)

task = np.concatenate((xtarg.reshape(-1,1),ytarg.reshape(-1,1),ztarg.reshape(-1,1)),axis=1)
task = scaler_out.transform(task)


# check scaled task
# plt.plot(endpos_data[:,0],endpos_data[:,1], 'bo',alpha = 0.1)
# plt.plot(task[:,0],task[:,1] ,'ro' )
# #plt.plot(input_seq[-1,:,0].data.numpy(), input_seq[-1,:,1].data.numpy(), 'o')
# plt.axis('equal')
# plt.show()

# convert target path to torch tensor
train_data=torch.from_numpy(task).unsqueeze(1).float().to(device)
# print(train_data.shape)
# train_data = train_data.repeat(2,1,1)
# print(train_data.shape)

# inverse network properties
i_input_size = 12
i_hidden_size = 256
i_output_size = train_data.shape[2]
batch_size = train_data.shape[1]

imodel = MLP(i_input_size, i_hidden_size, i_output_size, batch_size)

#imodel.load_state_dict(torch.load('imodel_ewc.pth',map_location=torch.device('cpu')))
imodel.load_state_dict(torch.load('imodel_ewc.pth',map_location=torch.device('cpu')))

imodel.train()
imodel.float().to(device)


mat_contents = scipy.io.loadmat('datasets.mat')
input_training_dataset = np.array(mat_contents['input_dataset'])
output_training_dataset = np.array(mat_contents['output_dataset'])
input_training_dataset = torch.from_numpy(input_training_dataset).float().to(device)
output_training_dataset = torch.from_numpy(output_training_dataset).float().to(device)
# initilize ewc instance for i model
ewc_instance = EWCmodel(imodel, input_training_dataset,output_training_dataset )    
 # model you want to retrain,  previous input training dataset, previous output training dataset
importance = 1.0e5# higher importance retains previously learnt tasks


# initialize data holders for recording the control trials
imodel_totaldata = torch.empty(0).to(device)
fmodel_totaldata = torch.empty(0).to(device)

# define optimizer and loss function
ioptimizer = torch.optim.Adam(imodel.parameters(), lr=0.0001, weight_decay=1.0e-4)
#ioptimizer.load_state_dict(torch.load('ioptimizer_ewc.pth')) # load the optimizer state
ioptimizer.load_state_dict(torch.load('ioptimizer_ewc.pth')) # load the optimizer state


def criterion_circle(outp, targ):
    num_batch = outp.size(1)
    num_time = outp.size(0)
    x_fT = outp[:,:,:2]
    xd_fT = targ[:,:,:2]
    #x_fT = outp[:,:,:3]
    #xd_fT = targ[:,:,:3]
    gamma = 1.0e-6 # CHANGE THIS TO 1.0e-6
    gamma_mus = 1.0e-4
    #loss = torch.norm((x_fT - xd_fT))**2
    criterion = nn.MSELoss()
    loss = criterion(x_fT, xd_fT)
    loss = torch.sqrt(loss)
    #loss += gamma_mus*(torch.norm(imodel_total[:,:,:])**2)
    thresh = 5/20
    strength = 10.0
    #reg_output = strength * torch.sum(torch.max(0.0, imodel_total - thresh), axis=-1)
    #print(reg_output)
    #loss += reg_output
    return loss
   
def criterion_endpos(outp, targ, horizon_times):
    num_batch = outp.size(1)
    num_time = outp.size(0)
    # pick end intervals after every time-horizon
    x_fT = outp[horizon_times,:,:]
    xd_fT = targ[horizon_times,:,:]
    gamma = 1.0e-6 # CHANGE THIS TO 1.0e-6
    gamma_mus = 1.0e-4
    loss = torch.norm((x_fT - xd_fT))**2
    #loss += 0*gamma_mus*(torch.norm(imodel_total[:,:,:])**2)
    thresh = 5/20
    strength = 10.0
    #reg_output = strength * torch.sum(torch.max(0.0, imodel_total - thresh), axis=-1)
    #print(reg_output)
    #loss += reg_output
    return loss

#EPOCHS =2000
EPOCHS = 1200
total_loss = np.zeros(EPOCHS)
total_loss_sc = np.zeros(EPOCHS)
tempo = time.time()

for epoch in range(EPOCHS):
    imodel_totalinput = torch.empty(0).to(device) 
    imodel_totaldata = torch.empty(0).to(device)
    fmodel_totaldata = torch.empty(0).to(device)
    ioptimizer.zero_grad()
    imodel.zero_grad()
    fmodel.zero_grad()
    fmodel.reset()
    # Run an inital time-step control without any feedback inputs to the controller
    endpos_fb1 = torch.from_numpy(endpos_data[0,:]).unsqueeze(0).unsqueeze(0).float().to(device)
    endpos_fb2 =endpos_fb1
    endpos_fb3 = endpos_fb1
    endpos_fb4 = endpos_fb1

    inp_fb1 = torch.from_numpy(inp_data[0,:]).unsqueeze(0).unsqueeze(0).float().to(device)
    inp_fb2 = inp_fb1
    inp_fb3 = inp_fb1



    for t in range(train_data.shape[0]):
        # append the target information and state-feedback from the fmodel network
        #cur_target = train_data[t, :, :].unsqueeze(1)
        #imodel_input = torch.cat((cur_target, endpos_fb1, endpos_fb2), 2)


        # append the target information and state-feedback from the real robot
        #imodel_input_robot = torch.cat((cur_target, endpos_fb1_robot, endpos_fb2_robot), 2)
        cur_target = train_data[t,:,:].unsqueeze(1)
        if(t==0): err = endpos_fb1-endpos_fb1
        else: err = train_data[t-1, :, :].unsqueeze(1) - endpos_fb1
        imodel_input = torch.cat((cur_target,err,endpos_fb1,endpos_fb2), 2)
       
        # present the inputs to the imodel network
        imodel_output = imodel.forward(imodel_input)
        # present the imodel output to the fmdoel network
        fmodel_input = torch.cat((imodel_output, inp_fb1, inp_fb2, inp_fb3, endpos_fb1, endpos_fb2,endpos_fb3,endpos_fb4), 2)
        fmodel_output = fmodel.forward(fmodel_input)
        # get the state feedback
        # hold the imodel and fmodel activity in the containers
        imodel_output_rob = imodel_output.detach().numpy()
        imodel_output_rob = imodel_output_rob.squeeze(0)
        imodel_output_rob = scaler_in.inverse_transform(imodel_output_rob)

        imodel_output_rob=torch.from_numpy(imodel_output_rob).unsqueeze(1).float().to(device)
        imodel_totalinput = torch.cat((imodel_totalinput, imodel_input))

        imodel_totaldata = torch.cat((imodel_totaldata, imodel_output_rob), 0)
        fmodel_totaldata = torch.cat((fmodel_totaldata, fmodel_output), 0)
        endpos_fb4 = endpos_fb3
        endpos_fb3 = endpos_fb2
        endpos_fb2 = endpos_fb1
        endpos_fb1 = fmodel_output

        inp_fb3 = inp_fb2
        inp_fb2 = inp_fb1
        inp_fb1 = imodel_output
    
    #loss = criterion_circle(fmodel_totaldata[10:,:,:], train_data[10:-1, :, :]) # for circle task
    loss = criterion_circle(fmodel_totaldata[:,:,:], train_data[:, :, :]) # for circle task
    fisher_loss = importance * ewc_instance.penalty()
    loss =loss + fisher_loss
    #loss = criterion_endpos(fmodel_totaldata[10:,:,:], train_data[10:-1, :, :], horizon_times)
    loss.backward(retain_graph=True)
    ioptimizer.step()
    print('train loss:', loss.item(), 'epoch number:', epoch)
    #print('fisher loss:', fisher_loss.item(), 'epoch number:',epoch)
    total_loss[epoch] = loss.item()

    fmodel_total_sc = torch.from_numpy(scaler_out.inverse_transform(fmodel_totaldata[:,0,:].detach().numpy()))
    train_data_sc = torch.from_numpy(scaler_out.inverse_transform(train_data[:,0,:].detach().numpy()))
    fmodel_total_sc = fmodel_total_sc.unsqueeze(1)
    train_data_sc = train_data_sc.unsqueeze(1)

    loss_sc = criterion_circle(fmodel_total_sc[:, :,:], train_data_sc[:,:, :])
    total_loss_sc[epoch] = loss_sc.item()


elapsed = time.time() - tempo
print('elapsed time:', elapsed)

fmodel_totaldata = fmodel_totaldata.squeeze(1)
robot_path = scaler_out.inverse_transform(fmodel_totaldata.data.cpu().numpy())
endpos_data = scaler_out.inverse_transform(endpos_data)


input_training_dataset = torch.cat((input_training_dataset, imodel_totalinput), 0)
output_training_dataset = torch.cat((output_training_dataset,train_data),0)

input_training_dataset = input_training_dataset.detach().numpy()
output_training_dataset = output_training_dataset.detach().numpy()


t_ind = 2000
plt.figure()
plt.plot(xtarg,ytarg, 'ro', label ='target' )
plt.plot(robot_path[:,0],robot_path[:,1], 'bo', label = 'robot path')
plt.scatter(endpos_data[:,0],endpos_data[:,1] ,alpha=0.1, label = 'total space')
plt.legend()
plt.axis('equal')
plt.xlabel('[mm]')
plt.ylabel('[mm]')
plt.savefig('training/sim_scatter_18_ewc.png', bbox_inches='tight')

plt.show()

plt.figure()
plt.plot(xtarg,ytarg, 'ro', label ='target' )
plt.plot(robot_path[:,0],robot_path[:,1], 'b-', label = 'robot path')
plt.scatter(endpos_data[:,0],endpos_data[:,1] ,alpha=0.1, label = 'total space')
plt.legend()
plt.axis('equal')
plt.xlabel('[mm]')
plt.ylabel('[mm]')
plt.savefig('training/sim_line_18_ewc.png', bbox_inches='tight')

plt.show()

plt.figure()
plt.plot(total_loss, label = "training loss (circle task)")  # traning loss
plt.xlabel("Epochs")
plt.legend()
plt.show()

plt.figure()
plt.plot(total_loss_sc, label = "training loss")  # traning loss
plt.xlabel("Epochs")
#plt.ylabel("RMSE [mm]")
plt.legend()
plt.savefig("training/loss_18_ewc.png", bbox_inches='tight')
plt.show()

scipy.io.savemat('training/loss_18_ewc.mat',{'training_loss_MSE': total_loss_sc} )


fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(endpos_data[:,0],endpos_data[:,1],-endpos_data[:,2],'bo',alpha=0.1)
ax.scatter(robot_path[:,0],robot_path[:,1],robot_path[:,2],'ro')
plt.show()

torch.save(imodel.state_dict(), 'imodel_ewc.pth')
scipy.io.savemat("datasets.mat", {'input_dataset' : input_training_dataset, 'output_dataset': output_training_dataset})
torch.save(ioptimizer.state_dict(), 'ioptimizer_ewc.pth')