# -*- coding: utf-8 -*-
import matlab.engine
import time
import sys
import torch
import torch.nn as nn
#from pykeops.torch import LazyTensor
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
#from model_utils import LSTM
import scipy.io
from mpl_toolkits.mplot3d import Axes3D

use_cuda = torch.cuda.is_available()
device = torch.device('cuda:0' if use_cuda else 'cpu')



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

# initialize matlab workspace
names = matlab.engine.find_matlab()
eng = matlab.engine.connect_matlab(names[0])

#eng.init_main(nargout=0)

saved_params = scipy.io.loadmat('fwdmodel_properties.mat')
input_size=saved_params['input_size']
hidden_size=saved_params['hidden_size']
output_size=saved_params['output_size']
ftrain_data = saved_params['train_data']
ftest_data = saved_params['test_data']
ftrain_data = torch.from_numpy(ftrain_data).unsqueeze(1).float().to(device)
ftest_data = torch.from_numpy(ftest_data).unsqueeze(1).float().to(device)
fmodel = LSTM(input_size.item(), hidden_size.item(), output_size.item())
fmodel.load_state_dict(torch.load('fwdmodel.pth', map_location=torch.device('cpu')))
#fmodel.load_state_dict(torch.load('../fwdmodel_retrain.pth', map_location=torch.device('cpu')))

fmodel.float().to(device)




# load fwd model training data for scaling
mat_contents = scipy.io.loadmat('data.mat')
inp_data = np.array(mat_contents["inp"])
endpos_data = np.array(mat_contents["out"])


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







plt.plot(endpos_data[:,0],endpos_data[:,1], 'bo',alpha = 0.1)
plt.plot(xtarg,ytarg ,'ro' )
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
# The other task - multi-point reaching



plt.plot(endpos_data[:,0],endpos_data[:,1], 'bo',alpha = 0.1)
plt.plot(task[:,0],task[:,1] ,'ro' )
#plt.plot(input_seq[-1,:,0].data.numpy(), input_seq[-1,:,1].data.numpy(), 'o')
plt.axis('equal')
plt.show()

# convert target path to torch tensor
train_data=torch.from_numpy(task).unsqueeze(1).float().to(device)
print(train_data.shape)

#The other task bi-manual



# inverse network properties
i_input_size = 12
i_hidden_size = 256
i_output_size = train_data.shape[2]
batch_size = train_data.shape[1]

imodel = MLP(i_input_size, i_hidden_size, i_output_size, batch_size)
imodel.train()
imodel.load_state_dict(torch.load('imodel.pth',map_location=torch.device('cpu')))
imodel.float().to(device)

# initialize data holders for recording the control trials
imodel_totaldata = torch.empty(0).to(device)
fmodel_totaldata = torch.empty(0).to(device)

# define optimizer and loss function
ioptimizer = torch.optim.Adam(imodel.parameters(), lr=0.0001)

def criterion_circle(outp, targ):
    num_batch = outp.size(1)
    num_time = outp.size(0)
    x_fT = outp[:,:,:2]
    xd_fT = targ[:,:,:2]
    gamma = 1.0e-6 # CHANGE THIS TO 1.0e-6
    gamma_mus = 1.0e-4
    criterion = nn.MSELoss()
    loss = sqrt(criterion(x_fT, xd_fT))
    #loss += 0*gamma_mus*(torch.norm(imodel_total[:,:,:])**2)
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

EPOCHS = 1


total_loss = np.zeros(EPOCHS)
controls = np.zeros(EPOCHS)
#time.sleep(10)
for epoch in range(EPOCHS):
    imodel_totaldata = torch.empty(0).to(device)
    fmodel_totaldata = torch.empty(0).to(device)
    robot_totaldata = torch.empty(0).to(device)
    ioptimizer.zero_grad()
    imodel.zero_grad()
    fmodel.zero_grad()
    fmodel.reset()

    # Run an inital time-step control without any feedback inputs to the controller

    # get data with aurora
    endpos_fb1 = eng.aurora_get_pos()
    endpos_fb2 = eng.aurora_get_pos()

    # normalize
    endpos_fb1 = scaler_out.transform(endpos_fb1)
    endpos_fb2 = scaler_out.transform(endpos_fb2)

    endpos_fb1 = torch.Tensor([endpos_fb1]).float().to(device)
    endpos_fb2 = torch.Tensor([endpos_fb2]).float().to(device)

    #controls = np.zeros(3)

    error = 0
    #  use the real robot: this loop must run at the same frequency at which we sampled for data acq
    for t in range(train_data.shape[0]):
        now = time.time()   

        cur_target = train_data[t,:,:].unsqueeze(1)
        if(t==0): err = endpos_fb1-endpos_fb1
        else: err = train_data[t-1, :, :].unsqueeze(1) - endpos_fb1
        imodel_input = torch.cat((cur_target,err,endpos_fb1,endpos_fb2), 2)
       
        # present the inputs to the imodel network
        imodel_output = imodel.forward(imodel_input)
        imodel_totaldata = torch.cat((imodel_totaldata, imodel_output), 0)

        # denormalize imodel output for robot
        imodel_output = imodel_output.detach().numpy()
        imodel_output = imodel_output.squeeze(0)
        imodel_output = scaler_in.inverse_transform(imodel_output)

        p1 =  imodel_output[0,0]
        p2 = imodel_output[0,1]
        p3 = imodel_output[0,2]

        p1 = p1.item()
        p2 = p2.item()
        p3 = p3.item()

        #if(p1 > 120 or p2 > 120 or p3 > 130 ):
        #    eng.emergency()
        #    print('EMERGENCY STOP')
        #    sys.exit()
        
        # # taglio pressioni altep
        # if(p1>100): p1=100
        # if(p2>100): p2=100
        # if(p3>100): p3=100

        # if(p1<0): p1=0
        # if(p2<0): p2=0
        # if(p3<0): p3=0

        # present the imodel output to the real robot
        eng.I_supportSW_setSup(0,0,0,p1,p2,p3,0,0,450,450,450,450,450,450, nargout = 0) 

        # get the robot feedback with aurora
        robot_output = eng.aurora_get_pos()

        #normalize robot output
        #robot_output = robot_output.reshape(1, -1)
        robot_output = scaler_out.transform(robot_output)

        # covert to tensor
        robot_output = torch.Tensor([robot_output]).float().to(device)


        # hold the imodel, robot and fmodel activity in the containers
        
        robot_totaldata = torch.cat((robot_totaldata, robot_output), 0)

        #update

        endpos_fb2 = endpos_fb1
        endpos_fb1 = robot_output
        #time.sleep(0.2)
        elapsed = time.time() - now  # how long was it running?
        if(elapsed < 0.1): 
            time.sleep(0.1-elapsed) # 100 ms -> 10 Hz
        elapsed = time.time() - now 
        print(elapsed)
        #error = error + (cur_target - robot_output.detach().numpy().item())




eng.I_supportSW_setSup(0,0,0,0,0,0,0,0,450,450,450,450,450,450, nargout = 0) 
robot_totaldata = robot_totaldata.squeeze(1)
robot_path = scaler_out.inverse_transform(robot_totaldata.data.cpu().numpy())
endpos_data = scaler_out.inverse_transform(endpos_data)

robot_totaldata = robot_totaldata.data.cpu().numpy()

t_ind = 2000
plt.figure()
plt.plot(xtarg,ytarg, 'ro', label ='target' )
plt.plot(robot_path[:,0],robot_path[:,1], 'bo', label = 'robot path')
plt.scatter(endpos_data[:,0],endpos_data[:,1] ,alpha=0.1, label = 'total space')
plt.legend()
plt.axis('equal')
#plt.savefig("results/trial_scatter_01.png",bbox_inches='tight')
plt.savefig("null/trial_09.png",bbox_inches='tight')

plt.show()

# t_ind = train_data.shape[0]-1
# plt.figure()
# plt.plot(train_data[:t_ind,0,0].data.cpu().numpy(), train_data[:t_ind,0,1].data.cpu().numpy(), 'ro')
# plt.plot(robot_totaldata[:t_ind,0,0].data.cpu().numpy(), robot_totaldata[:t_ind,0,1].data.cpu().numpy(), 'bo')


# # plt.plot(fmodel_totaldata[:t_ind,0,0].data.cpu().numpy(), fmodel_totaldata[:t_ind,0,1].data.cpu().numpy(), 'bo')
# # plt.scatter(ftrain_data[:t_ind,:,0].data.cpu().numpy(), ftrain_data[:t_ind,:,1].data.cpu().numpy(), 10, ftrain_data[:t_ind,:,2].data.cpu(), alpha=0.4)
# plt.legend(('target', 'robot path'))
# plt.show()


# fig = plt.figure()
# ax = fig.add_subplot(111, projection='3d')
# ax.scatter(train_data[:t_ind,0,0].data.cpu().numpy(), train_data[:t_ind,0,1].data.cpu().numpy(), train_data[:t_ind,0,2].data.cpu().numpy() ,'ro',label ='target')
# #ax.scatter(fmodel_totaldata[:t_ind,0,0].data.cpu().numpy(), fmodel_totaldata[:t_ind,0,1].data.cpu().numpy(), fmodel_totaldata[:t_ind,0,2].data.cpu().numpy(), 'bo', label = 'real robot path')
# ax.scatter(robot_totaldata[:t_ind,0,0].data.cpu().numpy(), robot_totaldata[:t_ind,0,1].data.cpu().numpy(), robot_totaldata[:t_ind,0,2].data.cpu().numpy(), 'bo', label = 'real robot path')
# ax.scatter(ftrain_data[:1000,:,0].data.cpu().numpy(), ftrain_data[:1000,:,1].data.cpu().numpy(), ftrain_data[:1000,:,2].data.cpu(), alpha=0.1, label = 'total space')
# plt.legend()
# plt.show()




plt.figure()
plt.plot(xtarg,ytarg, 'ro', label ='target' )
plt.plot(robot_path[:,0],robot_path[:,1], 'b-', label = 'robot path')
plt.scatter(endpos_data[:,0],endpos_data[:,1] ,alpha=0.1, label = 'total space')
plt.legend()
plt.axis('equal')
#plt.savefig("results/trial_line_01.png",bbox_inches='tight')

plt.show()
plt.show()

xerr = xtarg.T - robot_path[:,0]
yerr = ytarg.T - robot_path[:,1]
final_error = np.array([xerr.T,yerr.T])
final_error = np.sqrt(np.mean(final_error**2))
print('final error : ', final_error , ' mm' )





imodel_totaldata = imodel_totaldata.detach().numpy()
imodel_totaldata = imodel_totaldata.squeeze(1)

scipy.io.savemat('null/w9.mat', {'controls' : imodel_totaldata, 'robot' : robot_path} )


#scipy.io.savemat('results/trial_01.mat', {'controls' : imodel_totaldata, 'robot' : robot_path} )
#scipy.io.savemat('retraining_data_ewc.mat',{'inp' : imodel_totaldata ,'out': robot_totaldata})
#scipy.io.savemat('retraining_data_naive.mat',{'inp' : imodel_totaldata ,'out': robot_totaldata})
scipy.io.savemat('null/trial_09.mat', {'controls' : imodel_totaldata, 'robot' : robot_path} )


