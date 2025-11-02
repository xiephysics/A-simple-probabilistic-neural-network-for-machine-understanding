import numpy as np
#from mnist import MNIST
import torch
import torchvision.datasets
import torchvision.models
import torchvision.transforms
import torch.utils.data as data_utils


from matplotlib import pyplot as plt
import math
import pickle #write and read the file
import argparse
import time
import itertools
#from scipy.optimize import linear_sum_assignment

from model_fixh import model
#import lap
#from PIL import Image

import os

#from scipy import signal
#import cv2
#from sklearn.datasets import fetch_openml
import torch.utils.data as data_utils

import gzip

#from scipy import signal
#import cv2
#from sklearn.datasets import fetch_openml

########## CONFIGURATION ##########
parser = argparse.ArgumentParser(description='PyTorch MNIST Example')
parser.add_argument('--batch_size', type=int, default=20, metavar='N',
                    help='input batch size for training (default: 20)')
parser.add_argument('--batch_size_gen', type=int, default=150, metavar='N',
                    help='input batch size for generate (default: 20)')
parser.add_argument('--batch_size_m', type=int, default=1000, metavar='N',
                    help='input batch size for generate (default: 20)')
parser.add_argument('--batch_size_cl', type=int, default=5000, metavar='N',
                    help='input batch size for generate (default: 20)')
parser.add_argument('--visible_units', type=int, default=144, metavar='N',
                    help='visible units (default: 784)')
parser.add_argument('--hidden_units', type=int, default=5, metavar='N',
                    help='hidden units (default: 128)')
parser.add_argument('--epochs', type=int, default=50, metavar='N',
                    help='number of epochs to train (default: 10)')
parser.add_argument('--seed', type=int, default=0, metavar='S',
                    help='seed (default: 0)')
parser.add_argument('--g', type=float, default=0.75, 
                    help='g (default: 0.88)')



args = parser.parse_args()


seed = args.seed
torch.manual_seed(seed)


CUDA = torch.cuda.is_available()
CUDA_DEVICE = 0

if CUDA:
    torch.cuda.manual_seed_all(seed)
    torch.cuda.set_device(CUDA_DEVICE)



def CalHSHK(data):
    data = (data>.5).astype(float)
    M = float(data.shape[0])
    _, ks = np.unique(data, return_counts=True, axis=0)
    mk, _ = np.histogram(ks, bins = np.arange(max(ks)+1)+1)
    k = np.arange(max(ks))+1
    kmk = k[mk!=0] * mk[mk!=0]
    Hs = - np.dot(ks/M, np.log(ks/M))
    Hk = - np.dot(kmk/M, np.log(kmk/M))
    return Hs/np.log(M), Hk/np.log(M)


def th_delete(tensor, indices):
    mask = torch.ones(tensor.numel(), dtype=torch.bool)
    mask[indices] = False
    return tensor[mask]


# p: theoritical distribution, q: empirical distribution
def kl_divergence(q, p):
    return sum(np.where(q[i] != 0, q[i] * np.log(q[i]/p[i]), 0) for i in range(len(q)))


def p_eps(xi):
  parti_e = np.sum([2**(emil)*np.exp(-args.g*(emil+1)) for emil in range(args.hidden_units)]) + np.exp(-args.g)
  return 2**(xi-1)*np.exp(-args.g*xi)/parti_e



def CalHSHK(data):
    data = (data>.5).astype(float)
    M = float(data.shape[0])
    _, ks = np.unique(data, return_counts=True, axis=0)
    mk, _ = np.histogram(ks, bins = np.arange(max(ks)+1)+1)
    k = np.arange(max(ks))+1
    kmk = k[mk!=0] * mk[mk!=0]
    Hs = - np.dot(ks/M, np.log(ks/M))
    Hk = - np.dot(kmk/M, np.log(kmk/M))
    return Hs/np.log(M), Hk/np.log(M)

def _sigmoid(x):
  return 1 / (1 + torch.exp(-x))


parti_s = np.sum([np.exp(-args.g*max(1,emily)) for emily in range(args.hidden_units+1)])
def p_s(zhi):
  return np.exp(-args.g*max(1,zhi))/parti_s

need_plot_fre_initial = [p_s(ij) for ij in range(args.hidden_units+1)]

#input data

mnist_data=[]
with open('reds_mnist.d') as f:
    for line in f:
        lstr = list(str(line))
        lstr.remove('\n')
        mnist_data.append(lstr)

t_train=[]
for i in range(len(mnist_data)):
  t_train.append(mnist_data[i][-1])

t_train = np.array(t_train)
t_train = np.asarray(t_train, dtype = 'float32')

x_train=[]
for i in range(len(mnist_data)):
  mnist_data[i].pop()
  x_train.append(mnist_data[i])

x_train = np.array(x_train)
x_train = np.asarray(x_train, dtype = 'float32')



# hidden data

dataset = []
set_size = len(x_train)
n = args.hidden_units

for i in range(set_size):
    init = np.zeros(n)
            
    dataset.append(init)


  ############
featuresx = torch.from_numpy(x_train).float()
labelx = torch.from_numpy(t_train).float()

s_train = np.array(dataset, 'float32')
featuress = torch.from_numpy(s_train)


########## training ##########
modelr = model(args.visible_units, args.hidden_units, use_cuda=CUDA) 
t0 = time.time()

bias_ini = []
for xierr in range(args.visible_units):
  xi_mean = torch.mean(featuresx[:,xierr])
  if xi_mean > 0:
    bias_ini.append(torch.log(xi_mean/(1-xi_mean)))
  else:
    bias_ini.append(torch.tensor(-10))

bias_ini = torch.stack(bias_ini)
modelr.visible_bias = bias_ini
if CUDA:
    modelr.visible_bias = modelr.visible_bias.cuda()



whole_train_error_o = []
whole_train_loglike_o = []
whole_hs = []
whole_hk = []

row = [i for i in range(len(featuress))]
for epoch_ini in range(args.hidden_units):

    need_freq_ini = []
    for xie in range(len(featuress)):
      judge_k = (featuress[xie] == 1).nonzero().flatten()
      if judge_k.nelement() == 0:
        need_freq_ini.append(torch.tensor(1))
      else:
        need_freq_ini.append(torch.max(judge_k) + 1)


    need_freq_ini = torch.stack(need_freq_ini)
    need_freq_ini = need_freq_ini * (-args.g) - np.log(parti_s)

    train_comdata_ini = data_utils.TensorDataset(featuresx, featuress, need_freq_ini)

    collect_loglike_o_ini = []
    train_comloader_o_ini = data_utils.DataLoader(train_comdata_ini, batch_size=args.batch_size_cl, shuffle=False)

    for batch_o_ini, batchs_o_ini, batch_f_ini in train_comloader_o_ini:
        #batch_f = batch_f.view(len(batch_f), visible_units)  # flatten input data

        if CUDA:
            batch_o_ini = batch_o_ini.cuda()
            batchs_o_ini = batchs_o_ini.cuda()
            batch_f_ini = batch_f_ini.cuda()


        collect_batch_loglike_o_ini = modelr.cost_loglike(batch_o_ini, batchs_o_ini) + batch_f_ini
        collect_loglike_o_ini.append(collect_batch_loglike_o_ini)

    collect_loglike_o_ini = torch.cat(collect_loglike_o_ini)
    v_ini,collect_index_ini = torch.sort(collect_loglike_o_ini)

    need_index_all = collect_index_ini[:round(len(x_train) * p_eps(epoch_ini+1))]
    featuress[need_index_all,epoch_ini] = torch.abs(featuress[need_index_all,epoch_ini]-1)

    modelr.weights[:,epoch_ini] = torch.tensor([0.5 for ma in range(args.visible_units)])
    dw_ori = torch.tensor([0.02 for ma in range(args.visible_units)])

    if CUDA:
        featuresx_use = featuresx[need_index_all].cuda()
        featuress_use = featuress[need_index_all].cuda()
        dw_ori = dw_ori.cuda()

    featuresx_use_av = torch.sum(featuresx_use, dim=0)/len(featuresx_use)

    for it in range(100):
      visible_activations_r = torch.matmul(featuress_use, modelr.weights.t()) + modelr.visible_bias
      visible_probabilities_r = _sigmoid(visible_activations_r)
      f = featuresx_use_av - torch.sum(visible_probabilities_r, dim=0)/len(featuress_use)
      if abs(torch.mean(f)) < 1.e-10:
        break

      if it > 0:
        dw_ori = -dw_ori*f/(f-f1)
        dw_ori = dw_ori/torch.sqrt(4+10000*dw_ori*dw_ori)

      if dw_ori.isnan().any():
        break

      f1=f
      modelr.weights[:,epoch_ini] = modelr.weights[:,epoch_ini] + dw_ori

        
    for epoch in range(args.epochs):    
        train_comdata_up = data_utils.TensorDataset(featuresx, featuress)
        train_comloader = data_utils.DataLoader(train_comdata_up, batch_size=args.batch_size, shuffle=False)

        for batch, batchs in train_comloader:
            #batch = batch.view(len(batch), args.visible_units)  # flatten input data

            if CUDA:
                batch = batch.cuda()
                batchs = batchs.cuda()

            modelr.update_parameters(batch, batchs)        

        if epoch_ini == 0:

            need_freq = []
            for ro in range(len(featuress)):
              judge_k_ro = (featuress[ro] == 1).nonzero().flatten()
              if judge_k_ro.nelement() == 0:
                need_freq.append(torch.tensor(1))
              else:
                need_freq.append(torch.max(judge_k_ro) + 1)


            need_freq = torch.stack(need_freq)
            need_freq = need_freq * (-args.g) - np.log(parti_s)
        
            collect_loglike_o = []
            train_comdata = data_utils.TensorDataset(featuresx, featuress, need_freq)
            train_comloader_o = data_utils.DataLoader(train_comdata, batch_size=args.batch_size_cl, shuffle=False)

            for batch_o, batchs_o, batch_fre in train_comloader_o:
                #batch_f = batch_f.view(len(batch_f), args.visible_units)  # flatten input data

                if CUDA:
                    batch_o = batch_o.cuda()
                    batchs_o = batchs_o.cuda()
                    batch_fre = batch_fre.cuda()

        
                collect_batch_loglike_o = modelr.cost_loglike(batch_o, batchs_o) + batch_fre
                collect_loglike_o.append(collect_batch_loglike_o)
            

            collect_loglike_o = torch.cat(collect_loglike_o)

            featuress_f = torch.clone(featuress)
            featuress_f[row,epoch_ini] = torch.abs(featuress_f[row,epoch_ini]-1)

            need_freq_find = []
            for ron in range(len(featuress_f)):
              judge_k_ron = (featuress_f[ron] == 1).nonzero().flatten()
              if judge_k_ron.nelement() == 0:
                need_freq_find.append(torch.tensor(1))
              else:
                need_freq_find.append(torch.max(judge_k_ron) + 1)

            need_freq_find = torch.stack(need_freq_find)
            need_freq_find = need_freq_find * (-args.g)  - np.log(parti_s)  

            train_find_comdata = data_utils.TensorDataset(featuresx, featuress_f, need_freq_find)
            train_find_comloader = data_utils.DataLoader(train_find_comdata, batch_size=args.batch_size_cl, shuffle=False)

            collect_loglike_f = []

            for batch_f, batchs_f, batch_fre_f in train_find_comloader:
                #batch_f = batch_f.view(len(batch_f), args.visible_units)  # flatten input data

                if CUDA:
                    batch_f = batch_f.cuda()
                    batchs_f = batchs_f.cuda()
                    batch_fre_f = batch_fre_f.cuda()

                collect_batch_loglike_f = modelr.cost_loglike(batch_f, batchs_f) + batch_fre_f 
                collect_loglike_f.append(collect_batch_loglike_f)


            collect_loglike_f = torch.cat(collect_loglike_f)

            compare_loglike = collect_loglike_o-collect_loglike_f
            idex = [i for i,v in enumerate(compare_loglike.cpu().numpy()) if v < 0]
            featuress[idex] = featuress_f[idex]

            

        else:
            for mei in range(epoch_ini + 1):
                need_freqff = []
                for roff in range(len(featuress)):
                  judge_k_roff = (featuress[roff] == 1).nonzero().flatten()
                  if judge_k_roff.nelement() == 0:
                    need_freqff.append(torch.tensor(1))
                  else:
                    need_freqff.append(torch.max(judge_k_roff) + 1)


                need_freqff = torch.stack(need_freqff)
                need_freqff = need_freqff * (-args.g) - np.log(parti_s)
        
                collect_loglike_off = []
                train_comdataff = data_utils.TensorDataset(featuresx, featuress, need_freqff)
                train_comloader_off = data_utils.DataLoader(train_comdataff, batch_size=args.batch_size_cl, shuffle=False)

                for batch_off, batchs_off, batch_freff in train_comloader_off:
                    #batch_f = batch_f.view(len(batch_f), args.visible_units)  # flatten input data

                    if CUDA:
                        batch_off = batch_off.cuda()
                        batchs_off = batchs_off.cuda()
                        batch_freff = batch_freff.cuda()

        
                    collect_batch_loglike_off = modelr.cost_loglike(batch_off, batchs_off) + batch_freff
                    collect_loglike_off.append(collect_batch_loglike_off)
            

                collect_loglike_off = torch.cat(collect_loglike_off)

                featuress_ff = torch.clone(featuress)
                featuress_ff[row,mei] = torch.abs(featuress_ff[row,mei]-1)

                need_freq_findff = []
                for ronff in range(len(featuress_ff)):
                  judge_k_ronff = (featuress_ff[ronff] == 1).nonzero().flatten()
                  if judge_k_ronff.nelement() == 0:
                    need_freq_findff.append(torch.tensor(1))
                  else:
                    need_freq_findff.append(torch.max(judge_k_ronff) + 1)


                need_freq_findff = torch.stack(need_freq_findff)
                need_freq_findff = need_freq_findff * (-args.g)  - np.log(parti_s)  

                train_find_comdataff = data_utils.TensorDataset(featuresx, featuress_ff, need_freq_findff)
                train_find_comloaderff = data_utils.DataLoader(train_find_comdataff, batch_size=args.batch_size_cl, shuffle=False)

                collect_loglike_ff = []

                for batch_ff, batchs_ff, batch_fre_ff in train_find_comloaderff:
                    #batch_f = batch_f.view(len(batch_f), args.visible_units)  # flatten input data

                    if CUDA:
                        batch_ff = batch_ff.cuda()
                        batchs_ff = batchs_ff.cuda()
                        batch_fre_ff = batch_fre_ff.cuda()

                    collect_batch_loglike_ff = modelr.cost_loglike(batch_ff, batchs_ff) + batch_fre_ff 
                    collect_loglike_ff.append(collect_batch_loglike_ff)


                collect_loglike_ff = torch.cat(collect_loglike_ff)

                compare_loglikeff = collect_loglike_off-collect_loglike_ff
                idexff = [iff for iff,vff in enumerate(compare_loglikeff.cpu().numpy()) if vff < 0]
                featuress[idexff] = featuress_ff[idexff]


    train_count_ou = 0.0
    train_error_ou = 0.0
    train_loglike_ou = 0.0

    need_frequ = []
    for rom in range(len(featuress)):
      judge_k_rou = (featuress[rom] == 1).nonzero().flatten()
      if judge_k_rou.nelement() == 0:
        need_frequ.append(torch.tensor(1))
      else:
        need_frequ.append(torch.max(judge_k_rou) + 1)


    need_frequ = torch.stack(need_frequ)
    need_frequ = need_frequ * (-args.g) - np.log(parti_s)

    train_comdatau = data_utils.TensorDataset(featuresx, featuress, need_frequ)
    train_comloader_ou = data_utils.DataLoader(train_comdatau, batch_size=args.batch_size_cl, shuffle=False)

    for batch_ou, batchs_ou, batch_freu in train_comloader_ou:
        #batch_f = batch_f.view(len(batch_f), args.visible_units)  # flatten input data

        if CUDA:
            batch_ou = batch_ou.cuda()
            batchs_ou = batchs_ou.cuda()
            batch_freu = batch_freu.cuda()


        reconTrainImgu = modelr.sample_visible(batchs_ou)
        train_error_ou += torch.mean((batch_ou - reconTrainImgu)**2)
        
        collect_batch_loglike_ou = modelr.cost_loglike(batch_ou, batchs_ou) + batch_freu
        batch_loglike_ou = torch.mean(collect_batch_loglike_ou) 

        train_count_ou += 1
        train_loglike_ou += batch_loglike_ou
            

    train_loglike_ou = train_loglike_ou/train_count_ou
    whole_train_loglike_o.append(train_loglike_ou.cpu().numpy().tolist())

    train_error_ou = train_error_ou/train_count_ou
    whole_train_error_o.append(train_error_ou.cpu().numpy().tolist())

    hs, hk = CalHSHK(featuress.cpu().numpy())
    whole_hs.append(hs)
    whole_hk.append(hk)  

    print('Epoch Error (epoch=%d)= %.4f, orig logli= %.4f' % (epoch_ini, train_error_ou, train_loglike_ou)) 

        


states_after, states_index_after, freq_after = torch.unique(featuress, return_inverse=True, return_counts=True, dim=0)
freq_after = freq_after.float()
freq_after = freq_after/60000

need_states_k_after=[]
for i in range(len(states_after)):
  judge_k_after = (states_after[i] == 1).nonzero().flatten()
  if judge_k_after.nelement() == 0:
    need_states_k_after.append(torch.tensor(0))
  else:
    need_states_k_after.append(torch.max(judge_k_after) + 1)


need_states_k_after = torch.stack(need_states_k_after)

need_states_k_np_after = need_states_k_after.numpy()
freq_after_np = freq_after.numpy()

need_plot_fre_after = []
for i in range(args.hidden_units+1):
  find_list_after = np.where(need_states_k_np_after==i)[0]
  need_plot_fre_after.append(np.sum([freq_after_np[xi] for xi in find_list_after]))


kl = kl_divergence(need_plot_fre_after, need_plot_fre_initial)


        
t1 = time.time()
runtime = t1 - t0

f = open("time_nh%dg%.2f.txt"%(args.hidden_units,args.g),"w")
f.write(str(runtime))
f.close()

with open("whole_train_error_nh%dg%.2f.pkl"%(args.hidden_units,args.g), "wb") as fp:  #save whole_epoch_error to the file
    pickle.dump(whole_train_error_o, fp) 


with open("whole_train_loglike_nh%dg%.2f.pkl"%(args.hidden_units,args.g), "wb") as fp:  
    pickle.dump(whole_train_loglike_o, fp) 


with open("whole_hs_nh%dg%.2f.pkl"%(args.hidden_units,args.g), "wb") as fp:  
    pickle.dump(whole_hs, fp) 


with open("whole_hk_nh%dg%.2f.pkl"%(args.hidden_units,args.g), "wb") as fp:  
    pickle.dump(whole_hk, fp) 


with open('kl_diver_nh%dg%.2f.txt'%(args.hidden_units,args.g), 'w') as f:
    f.write(str(kl))


with open("s_nh%dg%.2f.pkl"%(args.hidden_units,args.g), "wb") as fp:  
    pickle.dump(featuress.cpu().numpy(), fp) 

# Recall
test_data = data_utils.TensorDataset(featuresx, labelx)
test_loader = data_utils.DataLoader(test_data, batch_size=args.batch_size_gen, shuffle=False)

images_test, labels = next(iter(test_loader))
images_test2 = images_test.view(len(images_test), 1, 12, 12)

figure = plt.figure(figsize=(10,10))
num_of_images = 100
for index in range(1, num_of_images + 1):
    plt.subplot(10, 10, index)
    plt.axis('off')
    plt.imshow(images_test2[index].numpy().squeeze(), cmap='gray')


plt.savefig('original_image_nh%dg%.2f.png'%(args.hidden_units,args.g))


def _random_probabilities(num):
    random_probabilities = torch.rand(num)
    return random_probabilities

#s_train = np.array(dataset, 'float32')
l_train = np.array([1 for i in range(len(s_train))], 'float32')
#featuress = torch.from_numpy(s_train)
labels = torch.from_numpy(l_train)
s_data = data_utils.TensorDataset(featuress, labels)
s_loader = data_utils.DataLoader(s_data, batch_size=args.batch_size_gen, shuffle=False)

images_s, labelss = next(iter(s_loader))   
if CUDA:
    images_s = images_s.cuda()
 
visible_probabilities = modelr.sample_visible(images_s)

visible_probabilities = visible_probabilities.cpu()


testall=[]
for xi in range(101):
    test = visible_probabilities.float()[xi]
    testn = test.view(1, 12, 12)
    #testn = testn.cpu()
    testall.append(testn)
    
    
figure = plt.figure(figsize=(10,10))
num_of_images = 100
for index in range(1, num_of_images + 1):
    plt.subplot(10, 10, index)
    plt.axis('off')
    plt.imshow(testall[index].numpy().squeeze(), cmap='gray')
               
plt.savefig('recall_image_nh%dg%.2f.png'%(args.hidden_units,args.g))

featu_gen=[]
for i in range(args.batch_size_gen):
  featu_gen.append([round(np.random.random()) for i in range(args.hidden_units)])

featu_gen = np.array(featu_gen, 'float32')
featuress_gen = torch.from_numpy(featu_gen)
if CUDA:
    featuress_gen = featuress_gen.cuda()

visible_probabilities_gen = modelr.sample_visible(featuress_gen)

visible_probabilities_gen = visible_probabilities_gen.cpu()


testall_gen=[]
for xi_gen in range(101):
    test_gen = visible_probabilities_gen.float()[xi_gen]
    testn_gen = test_gen.view(1, 12, 12)
    #testn = testn.cpu()
    testall_gen.append(testn_gen)
    
    
figure = plt.figure(figsize=(10,10))
num_of_images_gen = 100
for index_gen in range(1, num_of_images_gen + 1):
    plt.subplot(10, 10, index_gen)
    plt.axis('off')
    plt.imshow(testall_gen[index_gen].numpy().squeeze(), cmap='gray')
               
plt.savefig('generate_image_nh%dg%.2f.png'%(args.hidden_units,args.g))
