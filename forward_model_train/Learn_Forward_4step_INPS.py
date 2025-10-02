
#import matlab.engine
import os
import time
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import scipy.io
import datetime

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


class DataModel:
    def __init__(self,data_folder,data_name):
        
        # load data
        data_path = os.path.join(data_folder, data_name)
        mat_contents = scipy.io.loadmat(data_path)
        input_pressures = np.array(mat_contents["inp"])
        EE_pos = np.array(mat_contents["out"])

        # normalize the datasets
        self.scaler_out = MinMaxScaler(feature_range=(-1, 1))
        EE_pos = self.scaler_out.fit_transform(EE_pos)
        self.scaler_in = MinMaxScaler(feature_range=(-1, 1))
        input_pressures = self.scaler_in.fit_transform(input_pressures)

        # Divide data into train and test components
        total_seq = EE_pos.shape[0]
        ratio = 0.7
        train_seq = round(total_seq*ratio)

        # To do: add a parameter to decide the number of steps to 
        # assign train test data
        train_output_data = EE_pos[4:train_seq, :]
        test_output_data = EE_pos[train_seq:, :]

        #inp_train_data = np.concatenate((ini[:,1:train_seq], endpos[:,:train_seq-1], endori[:,:train_seq-1],endpos[:,-1:train_seq-2], endori[:,-1:train_seq-2],endpos[:,-2:train_seq-3], endori[:,-2:train_seq-3]), axis=0)
        inp_train_data = np.concatenate((input_pressures[3:train_seq-1, :],
        input_pressures[2:train_seq-2, :],
        input_pressures[1:train_seq-3, :],
        input_pressures[:train_seq-4, :],
        EE_pos[3:train_seq-1, :],
        EE_pos[2:train_seq-2, :],
        EE_pos[1:train_seq-3, :],
        EE_pos[:train_seq-4, :],), axis=1 )

        inp_test_data = np.concatenate((input_pressures[train_seq-1:-1,:],
        input_pressures[train_seq-2:-2,:],
        input_pressures[train_seq-3:-3,:],
        input_pressures[train_seq-4:-4,:], 
        EE_pos[train_seq-1:-1,:],
        EE_pos[train_seq-2:-2,:],
        EE_pos[train_seq-3:-3,:],
        EE_pos[train_seq-4:-4,:],), axis=1)

        self.train_input_data = torch.FloatTensor(inp_train_data).to(device) # To make the tensor a 3D for use with lstm cell
        self.test_input_data = torch.FloatTensor(inp_test_data).to(device)
        
        self.train_output_data = torch.FloatTensor(train_output_data).to(device)
        self.test_output_data = torch.FloatTensor(test_output_data).to(device)


data_folder = "../data"
data_name = "data.mat"

dataset = DataModel(data_folder,data_name)


# Decide network layer structure
input_size = dataset.train_input_data.shape[1]
hidden_size = 100 # arbitrarily assigned
output_size = dataset.train_output_data.shape[1]
model = LSTM(input_size, hidden_size, output_size)
model.to(device)
loss_function = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0005,weight_decay=1e-4)


# begin training
EPOCHS = 1200
total_loss = np.zeros(EPOCHS)
total_loss_test = np.zeros(EPOCHS)

total_loss_sc = np.zeros(EPOCHS)
total_loss_test_sc = np.zeros(EPOCHS)

tempo = time.time()

for epoch in range(EPOCHS):
    fmodel_total = torch.empty(0).to(device)
    test_total = torch.empty(0) .to(device)

    optimizer.zero_grad() # clear the accumulated gradients
    model.reset()
    # get inputs ready for the network
    targets = dataset.train_output_data
    for t in range(dataset.train_input_data.shape[0]):
        fmodel_out = model.forward(dataset.train_input_data[t, :].unsqueeze(0).unsqueeze(0))
        fmodel_total = torch.cat((fmodel_total, fmodel_out), 0)
    


    loss = loss_function(fmodel_total[50:, :].view(-1), targets[50:, :].reshape(-1))
    loss.backward(retain_graph=True)
    optimizer.step()
    with torch.no_grad():
        model.reset()
        for t in range(dataset.test_input_data.shape[0]):
            test_out = model.forward(dataset.test_input_data[t, :].unsqueeze(0).unsqueeze(0))
            test_total = torch.cat((test_total, test_out), 0)
    test_loss = loss_function(test_total[4:, :].view(-1), dataset.test_output_data[4:, :].reshape(-1))
    print('epoch:', epoch,'train loss:', loss.item()*1000, 'test loss:', test_loss.item()*1000)
    total_loss[epoch] = loss.item()
    total_loss_test[epoch] = test_loss.item()
    
    fmodel_total_sc = torch.from_numpy(dataset.scaler_out.inverse_transform(fmodel_total[:,0,:].detach().numpy()))
    train_data_sc = torch.from_numpy(dataset.scaler_out.inverse_transform(dataset.train_output_data[:,:].detach().numpy()))
    test_total_sc = torch.from_numpy(dataset.scaler_out.inverse_transform(test_total[:,0,:].detach().numpy()))
    test_data_sc= torch.from_numpy(dataset.scaler_out.inverse_transform(dataset.test_output_data[:,:].detach().numpy()))
    loss_sc = loss_function(fmodel_total_sc[50:, :].view(-1), train_data_sc[50:, :].reshape(-1))
    test_loss_sc = loss_function(test_total_sc[4:, :].view(-1), test_data_sc[4:, :].reshape(-1))
    total_loss_sc[epoch] = loss_sc.item()
    total_loss_test_sc[epoch] = test_loss_sc.item()
    

elapsed = time.time() - tempo
print(elapsed)

path = ' trained_models/'
timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

#plot learning curve
plt.figure()
plt.plot(total_loss, label = "training loss")  # traning loss
plt.plot(total_loss_test, label = "test loss")
plt.xlabel("Epochs")
plt.legend()
#save and close figure
plt.savefig(path + 'loss_' + timestamp + '.png')
plt.close()



#plot learning curve scaled
plt.figure()
plt.plot(total_loss_sc, label = "training loss")  # traning loss
plt.plot(total_loss_test_sc, label = "test loss")
plt.xlabel("Epochs")
plt.title("Forward model learning curve")
plt.ylabel("MSE loss [mm^2]")
plt.legend()
plt.savefig(path + 'loss_sc_' + timestamp + '.png')
plt.close()




torch.save(model.state_dict(),  path + 'fwdmodel_' + timestamp + '.pth')

scipy.io.savemat(path + 'fwdmodel_properties' + timestamp + '.mat', {'input_size':input_size, 'hidden_size':hidden_size, 'output_size':output_size, 'train_data':dataset.train_output_data.data.cpu().numpy(), 'test_data':dataset.test_output_data.data.cpu().numpy()})
scipy.io.savemat(path + 'loss_sc' + timestamp + '.mat',{'training_loss': total_loss_sc, 'testing_loss': total_loss_test_sc} )
torch.save(optimizer.state_dict(), path + 'optimizer_' + timestamp +'.pth')
