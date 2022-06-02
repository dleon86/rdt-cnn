import os
import torch
import numpy as np
from tqdm import tqdm
import torch.nn as nn
import torch.optim as optim
from torch.utils import data
import matplotlib.pyplot as plt
from tensorboardX import SummaryWriter
import torchvision.transforms as transforms
from torch.utils.data.sampler import SubsetRandomSampler
from CNet import CNet
from TestAccuracy import TestAcc
from RDT_trainer import RDT_trainer
from ImagePlot_helper import show_batch
from RDTDataset_helper import RDTDataset
from loadQuideldata import loadQuideldata
from TestPlot_helper import show_testimages
from TestCVloss_plot import TestCVloss_plot
import torchvision.transforms.functional as TF
# from transform_helper import TF, invTF
from torchinfo import summary
from PIL import Image
from torchvision.utils import make_grid, save_image
from torch.utils.data import Dataset
from torchvision.io import read_image
import torchvision.datasets as datasets
import pandas as pd
from csv import reader



title = 'RDTCNN_Quidel_04'



# define pytorch device - useful for device-agnostic execution
torch.cuda.empty_cache()  # clear gpu cache
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# device = torch.device('cpu')


# define model parameters
NUM_EPOCHS   = 2   # 20 #90  # original paper
BATCH_SIZE   = 2**3 #
DROPOUT      = 0.4
LR_INIT      = 0.002
W_DECAY      = 0.00005
MOMENTUM     = 0.95
LR_DECAY     = 0.5
LR_STEP      = 5
NUM_CLASSES  = 1  # 12 Dilutions including null & invalid
VAL_INTERVAL = 1
DEVICE_IDS   = [0]  # GPUs to use
TEST_BATCH_SIZE = BATCH_SIZE #128

# prepare csv files of data
train_loader, val_loader, test_loader = loadQuideldata(BATCH_SIZE, TEST_BATCH_SIZE, subet=True)

IMAGE_DIM = (350, 1500) #(4032, 3024)  #227  # pixels

# modify this to point to your data directory
INPUT_ROOT_DIR = '.\\'
TRAIN_IMG_DIR = 'data\\qwork'
# TRAIN_IMG_DIR = 'data/2022-05-uw-quidel-covid-2021'
OUTPUT_DIR = 'E:\\GradSchool\\AMATH563\\Project\\CNet_data_out'
LOG_DIR = OUTPUT_DIR + '\\tblogs'  # tensorboard logs
CHECKPOINT_DIR = OUTPUT_DIR + '\\models'  # model checkpoints
# IMG_DIR = 'data/'
# TEST_IMG_DIR = TRAIN_IMG_DIR  # 'test'

# make checkpoint path directory
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# #%%
# # print the seed value
# seed = torch.initial_seed()
# print('Used seed : {}'.format(seed))

tbwriter = SummaryWriter(log_dir=LOG_DIR)
print('TensorboardX summary writer created')

# create model
model = CNet(num_classes=NUM_CLASSES, im_dim=IMAGE_DIM).to(device)

# train on multiple GPUs
model = torch.nn.parallel.DataParallel(model)  #, device_ids=DEVICE_IDS)
print(model)
print('CNN created')


# trform = transforms.Compose([
#     transforms.CenterCrop(IMAGE_DIM),
#     transforms.ToTensor(),
#     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
#                             ])
#
# # # other transforms to consider
# # TF.adjust_brightnes()
# # TF.adjust_contrast()
# # TF.autocontrast()
#
#
# invTF = transforms.Compose([transforms.Normalize(mean=[-0.485, -0.456, -0.406], std=[1/0.229, 1/0.224, 1/0.225]),
#                             transforms.ToPILImage()
#                             ])

# #%%

# uncomment when set up helper function
# trform = TF
# invTF  = invTF

# dataset = RDTDataset(annotations_file='dfq_labels.csv', img_dir='dfq_impath.csv', transform=trform)
# dataset = RDTDataset(annotations_file='dfq_samp_labels.csv', img_dir='dfq_samp_impath.csv', transform=trform)

# #%%
# print('Datasets created')
#
# dataloader = data.DataLoader(
#                             dataset,
#                             shuffle=True,
#                             pin_memory=True,
#                             num_workers=3,
#                             drop_last=False,   #True,
#                             batch_size=BATCH_SIZE
#                             )
# print('Dataloader created')
#
# # set up for validation set
# idx = list(range(len(dataset)))
# np.random.shuffle(idx)
# # split 20% of training set for validation and test set
# split      = int(np.floor(0.2*len(dataset)))
# cv_samp    = SubsetRandomSampler(idx[:int(split/2)])
# test_samp  = SubsetRandomSampler(idx[int(split/2):split])
# train_samp = SubsetRandomSampler(idx[split:])
#
#
# # Use Data Loader
# train_loader = torch.utils.data.DataLoader(dataloader.dataset, sampler=train_samp, batch_size=BATCH_SIZE)
# val_loader   = torch.utils.data.DataLoader(dataloader.dataset, sampler=cv_samp, batch_size=BATCH_SIZE)
# test_loader  = torch.utils.data.DataLoader(dataloader.dataset, sampler=test_samp, batch_size=TEST_BATCH_SIZE)
#
# print('Dataloaders created')
# #

# # %% Plot some images
itf  = False
imc  = False
nmax = 10
if BATCH_SIZE<10:
    nmax = BATCH_SIZE

# show_batch(train_loader, title, nmax=nmax)                   # What the model sees
# show_batch(train_loader, title, nmax=nmax, iTF=itf)
# show_batch(train_loader, title, nmax=nmax, imC=imc)
show_batch(train_loader, title, nmax=nmax, iTF=itf, imC=imc)
## %%

# create optimizer
optimizer = optim.SGD(params=model.parameters(), lr=LR_INIT, weight_decay=W_DECAY , momentum=MOMENTUM)
# optimizer = optim.RMSprop(params=model.parameters(), lr=LR_INIT, weight_decay=W_DECAY , momentum=MOMENTUM)
# optimizer = optim.Adam(params=model.parameters(), lr=LR_INIT, weight_decay=W_DECAY)

print('Optimizer created')

# create loss function
# error = nn.CrossEntropyLoss()  # setup for classification
error = nn.MSELoss()             # setup for regression

# multiply LR by 1 / 10 after every 30 epochs
lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=LR_STEP, gamma=LR_DECAY)
print('LR Scheduler created')


train_loss, cv_loss, accuracy_list = [], [], []

# train RDTNet
model, train_loss, cv_loss, accuracy_list = RDT_trainer(model, train_loader, val_loader,
                                                        optimizer, error, lr_scheduler, tbwriter,
                                                        train_loss, cv_loss, accuracy_list,
                                                        NUM_EPOCHS, BATCH_SIZE, VAL_INTERVAL, CHECKPOINT_DIR,
                                                        title, device, cont_train=False)


TestCVloss_plot(accuracy_list, train_loss, cv_loss, title)
test_accuracy = TestAcc(model, test_loader, error)
show_testimages( model, test_loader, error)

# cont = total_steps = count1 = count3 = 0 # counters for averaging batch losses
#
# cv_loss_min = np.Inf  # Makes sure that we save the weights first time

#%%

#
# # Training AlexNet!!
# print('Starting Training...')
# total_steps += 1
# cont += 1
# for epoch in tqdm(range(NUM_EPOCHS), ascii=True):
#     print('space')
#     training_loss = cving_loss = 0
#     count2 = 0
#     model.train()
#     if epoch > 0:
#         lr_scheduler.step()
#     for X, Y in train_loader:
#         X, Y = X.to(device), Y.to(device)
#         # break
#
#         # calculate the loss
#         # model.train()
#         Y_pred = model(X)
#         # loss = F.cross_entropy(output, classes)
#         # loss = error(torch.argmax(Y_pred, dim=1).float(), Y.float())
#         loss = error(Y_pred, Y)
#         training_loss += loss.item()  #*Y.size(0)
#
#         # update the parameters
#         # with torch.autograd.set_detect_anomaly(True):
#         optimizer.zero_grad()
#         loss.backward()#retain_graph=True)
#
#         # update weights
#         optimizer.step()
#
#         count1 += 1
#         count2 += 1
#
#         # log the information and add to tensorboard
#         if total_steps % 10 == 0:
#             with torch.no_grad():
#                 _, preds = torch.max(Y_pred, 1)
#
#                 # print('Ground truth', Y[0:24].cpu().detach(), '\nprediction : ',preds[0:24].cpu().detach())
#                 accuracy = torch.sum(preds == Y)
#
#                 print('Epoch: {} \tStep: {} \tLoss: {:.5f} \tAcc: {}'
#                     .format(epoch+1+(cont-1)*NUM_EPOCHS, total_steps, loss.item(), accuracy.item()/BATCH_SIZE)) # epoch+1
#                 tbwriter.add_scalar('loss', loss.item(), total_steps)
#                 tbwriter.add_scalar('accuracy', accuracy.item(), total_steps)
#
#         # print out gradient values and parameter average values
#         if total_steps % 100 == 0:
#             with torch.no_grad():
#                 # print and save the grad of the parameters
#                 # also print and save parameter values
#                 print('*' * 50)
#                 for name, parameter in model.named_parameters():
#                     if parameter.grad is not None:
#                         avg_grad = torch.mean(parameter.grad)
#                         print('\t{} - grad_avg: {}'.format(name, avg_grad))
#                         tbwriter.add_scalar('grad_avg/{}'.format(name), avg_grad.item(), total_steps)
#                         tbwriter.add_histogram('grad/{}'.format(name),
#                                 parameter.grad.cpu().numpy(), total_steps)
#                     if parameter.data is not None:
#                         avg_weight = torch.mean(parameter.data)
#                         print('\t{} - param_avg: {}'.format(name, avg_weight))
#                         tbwriter.add_histogram('weight/{}'.format(name),
#                                 parameter.data.cpu().numpy(), total_steps)
#                         tbwriter.add_scalar('weight_avg/{}'.format(name), avg_weight.item(), total_steps)
#
#
#         total_steps += 1
#         # lr_scheduler.step()
#
#     training_loss = training_loss / len(train_loader.sampler)
#     train_loss.append(training_loss)
#
#     # start validation!!
#     if (epoch +1) % VAL_INTERVAL == 0:
#         print('Starting Cross Validation...')
#         total_Vsteps = 1
#         CVcorrect = tot = count4 = 0
#         with torch.no_grad():
#             model.eval()
#             for Xv, Yv in val_loader:
#                 count3 += 1
#                 count4 += 1
#                 Xv, Yv = Xv.to(device), Yv.to(device)
#
#                 # calculate the loss
#                 Yv_pred = model(Xv)
#                 CVloss = error(Yv_pred, Yv)
#                 cving_loss += CVloss.item()
#
#                 # Compute accuracy
#                 for j, i in enumerate(Yv_pred):
#                     if torch.argmax(i) == Yv[j]:
#                         CVcorrect += 1
#
#                     tot += 1
#
#                 accuracy_list.append(round(100 * CVcorrect / tot, 1))
#
#                 # log the information and add to tensorboard
#                 if total_Vsteps % 10 == 0:
#                     with torch.no_grad():
#                         _, CVpreds = torch.max(Yv_pred, 1)
#                         CVaccuracy = torch.sum(CVpreds == Yv)
#
#                         print('Epoch: {} \tCVStep: {} \tCVLoss: {:.4f} \tCVAcc: {}'
#                             .format(epoch+1+(cont-1)*NUM_EPOCHS, total_Vsteps, CVloss.item(), CVaccuracy.item()/BATCH_SIZE)) # epoch+1
#                         tbwriter.add_scalar('CVloss', CVloss.item(), total_Vsteps)
#                         tbwriter.add_scalar('CVaccuracy', CVaccuracy.item(), total_Vsteps)
#
#                 total_Vsteps += 1
#
#         ####
#         cving_loss = cving_loss / len(val_loader.sampler)
#         cv_loss.append(cving_loss)
#
#         print(f"Validation Loss: {cving_loss: .5f}")
#         print(f"Validation Accuracy: {CVcorrect/tot*100: .3f} %")  # epoch
#
#     # save checkpoints
#     checkpoint_path  = os.path.join(CHECKPOINT_DIR, f'{title}_states.pkl')
#     checkpoint_path2 = os.path.join(CHECKPOINT_DIR, f'{title}_state.pkl')
#     state = {
#         'epoch': epoch+1+(cont-1)*NUM_EPOCHS,
#         'total_steps': total_steps,
#         'optimizer': optimizer.state_dict(),
#         'model': model.state_dict(),
#         # 'seed': seed,
#     }
#     if cving_loss <= cv_loss_min:
#         print(f"Validation loss decreased({cv_loss_min: .6f} ==>{cving_loss: .6f}). Saving Model ...")
#         torch.save(state, checkpoint_path)
#         torch.save(model.state_dict(), checkpoint_path2)
#         cv_loss_min = cving_loss


#%%


#%%
# plot for viewing results of model
# all categories
# title2 = CHECKPOINT_DIR + '/alexnet_states_e6.pkl'
# model.load_state_dict(torch.load(title2))

#
# nx, ny = 8, 1
# testing_loss = 0
#
# plt.subplots(nx, ny, figsize=(3.25, 8))
#
# with torch.no_grad():
#     model.eval()
#     for Xt, Yt in test_loader:
#         # print(Xt.shape, Yt.shape)
#         Yt_pred = model(Xt.to(device))
#         # X = invTF(X)
#         loss = error(Yt_pred, Yt.to(device))
#         testing_loss += loss.item()  # *Yt.size(0)
#
#         # Compute accuracy
#         for j, i in enumerate(Yt_pred):
#             plt.subplot(nx, ny, j + 1)
#             print(f'before TF: {Xt.shape}')
#             Timg = invTF(TF.autocontrast(Xt[j, :, :, :]).squeeze(0))
#             # print(f'before TF: {Timg.shape}')
#             plt.imshow(Timg)
#             plt.ylabel(f"Actual: {Yt[j].item()}\n Pred: {torch.argmax(i)}", fontsize=8, fontweight='bold')
#             plt.xticks([])
#             plt.yticks([])
#             if j == (nx * ny - 1):
#                 break
#         if j == (nx * ny - 1):
#             break
#
# plt.savefig(title + '.png', facecolor=plt.axes.Axes.get_facecolor(), edgecolor='none')
# plt.tight_layout()
# plt.show()


# # %% compute test accuracy
# test_correct = testing_loss = 0
#
# n_test = len(test_loader.sampler.indices)
#
# with torch.no_grad():
#     model.eval()
#     for Xt, Yt in test_loader:
#         Yt_pred = model(Xt.to(device))
#         loss =  error(Yt_pred, Yt.to(device))
#         testing_loss += loss.item()
#         test_correct += (torch.argmax(Yt_pred.cpu(), dim=1) == Yt).sum()
#
# test_accuracy = test_correct/n_test*100
# print(f'Test set accuracy : {test_accuracy}')


# %%
# https://ravivaishnav20.medium.com/visualizing-feature-maps-using-pytorch-12a48cd1e573
# we will save the conv layer weights in this list
model_weights =[]
#we will save the 5 conv layers in this list
conv_layers = []  # get all the model children as list

model_children = list(model.module.net.children())  #list(model.children())  #counter to keep count of the conv layers
counter = 0  #append all the conv layers and their respective wights to the list
for i in range(len(model_children)):
    if type(model_children[i]) == nn.Conv2d:
        counter+=1
        model_weights.append(model_children[i].weight)
        conv_layers.append(model_children[i])
    elif type(model_children[i]) == nn.Sequential:
        for j in range(len(model_children[i])):
            for child in model_children[i][j].children():
                if type(child) == nn.Conv2d:
                    counter+=1
                    model_weights.append(child.weight)
                    conv_layers.append(child)
print(f"Total convolution layers: {counter}")
print("conv_layers")
#%%
outputs = []
names = []
processed = []

nx, ny = 4, 4

# plt.subplots(nx, ny, figsize = (12,12))

with torch.no_grad():
    model.eval()
    for X, _ in train_loader:
        # Ycv_pred = model(X.to(device))
        # X1 = invTF(X
        k = 0
        for layer in conv_layers[0:]:
            if k==1:
                break
            for n in range(nx * ny):
                layer = layer.to(device)
                image = layer(X[n, :, :, :].to(device))

                # image = TF(image)
                print(f"Image shape before: {image.shape}")
                image = image.unsqueeze(0)
                print(f"Image shape after: {image.shape}")
                # image = image.to(device)

                outputs.append(image)
                names.append(str(layer))
            print(len(outputs))  # print feature_maps

            for feature_map in outputs:
                print(feature_map.shape)

            # for feature_map in outputs:
            #     feature_map = feature_map.squeeze(0)
            #     gray_scale = torch.sum(feature_map, 0)
            #     gray_scale = gray_scale / feature_map.shape[0]
            #     processed.append(gray_scale.data.cpu().numpy())

            for fm in processed:
                print(fm.shape)

            k += 1

        if k == 1:
            break


#%% plot features from convlayer 1
nx1 = int(np.floor(np.sqrt(feature_map.shape[0])))

# nx1 = 4

fig ,ax = plt.subplots(nx1, nx1, figsize = (12,14))
plt.suptitle('Feature Map from 1st Convolution Layer:\nFist 16 features', fontsize=28, fontweight='bold')
for q in range(nx1**2):

    plt.subplot(nx1, nx1, q+1)
    #

    plt.imshow(feature_map[0, q, :, :].squeeze().cpu(), cmap='viridis', interpolation='none')

    plt.xticks([])
    plt.yticks([])

plt.tight_layout()
plt.show()

#%% extra code

for feature_map in outputs:
    print(feature_map.shape)

for feature_map in outputs:
    feature_map = feature_map.squeeze(0)
    gray_scale = torch.sum(feature_map, 0)
    gray_scale = gray_scale / feature_map.shape[0]
    processed.append(gray_scale.data.cpu().numpy())

for fm in processed:
    print(fm.shape)

#%%
processed = []
for feature_map in outputs:
    feature_map = feature_map.squeeze(0)
    gray_scale = torch.sum(feature_map,0)
    gray_scale = gray_scale / feature_map.shape[0]
    processed.append(gray_scale.data.cpu().numpy())

for fm in processed:
    print(fm.shape)


#%%
nx1 = int(np.floor(np.sqrt(feature_map.shape[0])))

nx1 = 4

fig ,ax = plt.subplots(nx1, nx1, figsize = (12,14))
plt.suptitle('Feature Map from 1st Convolution Layer:\nFist 16 features', fontsize=28, fontweight='bold')
for q in range(nx1**2):

    plt.subplot(nx1, nx1, q+1)
    plt.tight_layout()

    plt.imshow(processed[q], cmap='viridis', interpolation='none')

    plt.xticks([])
    plt.yticks([])

plt.show()