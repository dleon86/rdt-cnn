import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from torch.utils.data.sampler import SubsetRandomSampler
import os
from PIL import Image
from torchvision.utils import make_grid, save_image
from torch.utils.data import Dataset
from torchvision.io import read_image
from torch.utils import data
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from tensorboardX import SummaryWriter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from csv import reader
from CNet import CNet #as AlexNet
from RDTDataset_helper import RDTDataset
from Plot_helper import show_batch, show_images
# from transform_helper import TF, invTF

# clear gpu cache
torch.cuda.empty_cache()

# define pytorch device - useful for device-agnostic execution
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

title = '/RDTCNN_Quidel_01'
# #%% Loading data
df = pd.read_csv('data\\2022-05-uw-photos-metadata.csv')  #, sep=',')
set = ['uw-quidel-covid-2021']
dfq = df[df['project_id'].isin(set)].reset_index()  # choose only quidel data
col_id = list(dfq.columns)

# fix mislabeled data
dfq.loc[dfq['rdt_id']=='124121', 'rdt_id'] = "121"
dfq.loc[dfq['rdt_id']=='.214', 'rdt_id'] = "214"

# set the invalid dilution value to 11
invset = ['false']
dfq.loc[dfq['control_line'].isin(invset), 'dilution'] = 11

# mute this if you want to do subset (samp)
dfq = dfq[['dilution', 'photo_uid']]
dfq['loc'] = 'data\\2022-05-uw-quidel-covid-2021\\'  #'./qwork/'
dfq['photo_uid'] = dfq['loc'] + dfq['photo_uid']
dfq = dfq.drop(['loc'], axis=1)
dfq['dilution'] = dfq['dilution'].values
dfq.to_csv('.\\dfq_labels.csv', columns=['dilution'], index=False, header=None)
dfq.to_csv('.\\dfq_impath.csv', columns=['photo_uid'], index=False, header=None)

# separate subset of data for figuring out dataloader
# dfq_samp = dfq.iloc[:256]
#
# rind = np.random.randint(0, 2000, 512)
#
# dfq_samp = dfq.iloc[rind]
# dfq_samp = dfq_samp[['dilution', 'photo_uid']]
# dfq_samp['loc'] = 'data\\2022-05-uw-quidel-covid-2021\\'  #'./qwork/'
# dfq_samp['photo_uid'] = dfq_samp['loc'] + dfq_samp['photo_uid']
# dfq_samp = dfq_samp.drop(['loc'], axis=1)
# dfq_samp['dilution'] = dfq_samp['dilution'].values   #.astype(str)
# dfq_samp.to_csv('.\\dfq_samp_labels.csv', columns=['dilution'], index=False, header=None)
# dfq_samp.to_csv('.\\dfq_samp_impath.csv', columns=['photo_uid'], index=False, header=None)


# #%%
# define model parameters
NUM_EPOCHS = 25 #90  # original paper
BATCH_SIZE = 2**4 #
TEST_BATCH_SIZE = BATCH_SIZE #128
DROPOUT = 0.5
MOMENTUM = 0.95
LR_DECAY = 0.5
LR_INIT = 0.001
NUM_CLASSES = 11  # 11 Dilutions including invalid
DEVICE_IDS = [0]  # GPUs to use
train_loss, cv_loss, accuracy_list = [], [], []
VAL_INTERVAL = 1

IMAGE_DIM = (350, 1500)#(4032, 3024)  #227  # pixels

# labels_map = {
#     0: "Negative",
#     1: "1",
#     2: "2",
#     3: "3",
#     4: "4",
#     5: "5",
#     6: "6",
#     7: "7",
#     8: "8",
#     9: "9",
#     10: "10",
#     11: "Invalid"
# }

labels_map = dict([
                    ('negative', 0),
                    ('10.00 ng/mL', 1),
                    ('5.00 ng/mL', 2),
                    ('2.50 ng/mL', 3),
                    ('1.25 ng/mL', 4),
                    ('0.625 ng/mL', 5),
                    ('0.3125 ng/mL', 6),
                    ('0.1563 ng/mL', 7),
                    ('0.0781 ng/mL', 8),
                    ('0.0391 ng/mL', 9),
                    ('0.0195 ng/mL', 10),
                    ('invalid', 11)
                   ])

# modify this to point to your data directory
INPUT_ROOT_DIR = '.\\'
TRAIN_IMG_DIR = 'data\\qwork'
OUTPUT_DIR = 'E:\\GradSchool\\AMATH563\\Project\\CNet_data_out'
LOG_DIR = OUTPUT_DIR + '\\tblogs'  # tensorboard logs
CHECKPOINT_DIR = OUTPUT_DIR + '\\models'  # model checkpoints
# IMG_DIR = 'data/'
# TRAIN_IMG_DIR = 'data/2022-05-uw-quidel-covid-2021'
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
model = CNet(num_classes=NUM_CLASSES).to(device)

# train on multiple GPUs
model = torch.nn.parallel.DataParallel(model, device_ids=DEVICE_IDS)
print(model)
print('CNN created')


# #%%
# # create dataset and data loader
# dataset = datasets.ImageFolder(TRAIN_IMG_DIR, transforms.Compose([
#     transforms.RandomResizedCrop(IMAGE_DIM, scale=(0.9, 1.0), ratio=(0.9, 1.1)),  #
#     transforms.CenterCrop(IMAGE_DIM),
#     transforms.RandomHorizontalFlip(),  #
#     transforms.ToTensor(),
#     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  #(mean=[0.5, 0.5, 0.5], std=[0.25, 0.25, 0.25])
# ]))

trform = transforms.Compose([
    # transforms.ToPILImage(),
    # transforms.RandomResizedCrop(IMAGE_DIM, scale=(0.9, 1.0), ratio=(0.9, 1.1)),
    transforms.CenterCrop(IMAGE_DIM),
    #  transforms.RandomHorizontalFlip(),
    transforms.Resize(IMAGE_DIM),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                            ])

invTF = transforms.Compose([transforms.Normalize(mean=[-0.485, -0.456, -0.406], std=[1/0.229, 1/0.224, 1/0.225]),
                            transforms.ToPILImage()
                            ])

# #%%

# uncomment when set up helper function
# trform = TF
# invTF  = invTF

dataset = RDTDataset(annotations_file='dfq_samp_labels.csv', img_dir='dfq_samp_impath.csv', transform=trform)

# #%%
print('Datasets created')

dataloader = data.DataLoader(
                            dataset,
                            shuffle=True,
                            pin_memory=True,
                            num_workers=3,
                            drop_last=False,   #True,
                            batch_size=BATCH_SIZE
                            )
print('Dataloader created')

# make test dataset
# test_dataloader = data.SubsetRandomSampler()

## %%
itf = False
show_batch(dataloader, nmax=10)
show_batch(dataloader, nmax=10, iTF=itf)
# %%
# Display image and label.
train_features, train_labels = next(iter(dataloader))
print(f"Feature batch shape: {train_features.size()}")
# print(f"Labels batch shape: {train_labels.size()}")
print(f"Labels batch shape: {len(train_labels)}")
img = train_features[0].squeeze()
label = train_labels[0]
plt.imshow(invTF(img))  #, cmap="gray")
plt.show()
print(f"Label: {label}")

#%%


# figure = plt.figure(figsize=(8, 8))
# cols, rows = 3, 3
# for i in range(1, cols * rows + 1):
#     sample_idx = torch.randint(len(dataloader), size=(1,)).item()
#     img, label = dataloader[sample_idx]
#     figure.add_subplot(rows, cols, i)
#     plt.title(labels_map[label])
#     plt.axis("off")
# plt.show()
#     plt.imshow(img.squeeze(), cmap="gray")

# Display image and label.
train_features, train_labels = next(iter(dataloader))
print(f"Feature batch shape: {train_features.size()}")
print(f"Labels batch shape: {len(train_labels)}")
img = train_features[0].squeeze()
print(f"Squeezed feature batch shape: {img.size()}")
label = train_labels[0]
plt.imshow(invTF(img))  #, cmap="gray")
plt.show()
print(f"Label: {label}")

#%%
# set up for validation set
idx = list(range(len(dataset)))
np.random.shuffle(idx)
# split 20% of training set for validation
split = int(np.floor(0.2*len(dataset)))
cv_samp = SubsetRandomSampler(idx[:split])
train_samp = SubsetRandomSampler(idx[split:])


# Use Data Loader
train_loader = torch.utils.data.DataLoader(dataloader.dataset, sampler=train_samp, batch_size=BATCH_SIZE)
val_loader   = torch.utils.data.DataLoader(dataloader.dataset, sampler=cv_samp, batch_size=BATCH_SIZE)

print('Dataloaders created')

# create optimizer
optimizer = optim.SGD(params=model.parameters(), lr=LR_INIT, weight_decay=0.00001 , momentum=MOMENTUM)

print('Optimizer created')

# create loss function
error = nn.CrossEntropyLoss()

# multiply LR by 1 / 10 after every 30 epochs
lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=LR_DECAY)
print('LR Scheduler created')

cont = total_steps = count1 = count3 = 0 # counters for averaging batch losses

cv_loss_min = np.Inf  # Makes sure that we save the weights first time

#%%

# Training AlexNet!!
print('Starting Training...')
total_steps += 1
cont += 1
for epoch in tqdm(range(NUM_EPOCHS), ascii=True):
    print('space')
    training_loss = cving_loss = 0
    count2 = 0
    model.train()
    if epoch > 0:
        lr_scheduler.step()
    for X, Y in train_loader:
        X, Y = X.to(device), Y.to(device)
        # break

        # calculate the loss
        # model.train()
        Y_pred = model(X)
        # loss = F.cross_entropy(output, classes)
        loss = error(Y_pred, Y)
        training_loss += loss.item()  #*Y.size(0)

        # update the parameters
        # with torch.autograd.set_detect_anomaly(True):
        optimizer.zero_grad()
        loss.backward()#retain_graph=True)

        # update weights
        optimizer.step()

        count1 += 1
        count2 += 1

        # log the information and add to tensorboard
        if total_steps % 10 == 0:
            with torch.no_grad():
                _, preds = torch.max(Y_pred, 1)

                # print('Ground truth', Y[0:24].cpu().detach(), '\nprediction : ',preds[0:24].cpu().detach())
                accuracy = torch.sum(preds == Y)

                print('Epoch: {} \tStep: {} \tLoss: {:.5f} \tAcc: {}'
                    .format(epoch+1+(cont-1)*NUM_EPOCHS, total_steps, loss.item(), accuracy.item()/BATCH_SIZE)) # epoch+1
                tbwriter.add_scalar('loss', loss.item(), total_steps)
                tbwriter.add_scalar('accuracy', accuracy.item(), total_steps)

        # print out gradient values and parameter average values
        if total_steps % 100 == 0:
            with torch.no_grad():
                # print and save the grad of the parameters
                # also print and save parameter values
                print('*' * 50)
                for name, parameter in model.named_parameters():
                    if parameter.grad is not None:
                        avg_grad = torch.mean(parameter.grad)
                        print('\t{} - grad_avg: {}'.format(name, avg_grad))
                        tbwriter.add_scalar('grad_avg/{}'.format(name), avg_grad.item(), total_steps)
                        tbwriter.add_histogram('grad/{}'.format(name),
                                parameter.grad.cpu().numpy(), total_steps)
                    if parameter.data is not None:
                        avg_weight = torch.mean(parameter.data)
                        print('\t{} - param_avg: {}'.format(name, avg_weight))
                        tbwriter.add_histogram('weight/{}'.format(name),
                                parameter.data.cpu().numpy(), total_steps)
                        tbwriter.add_scalar('weight_avg/{}'.format(name), avg_weight.item(), total_steps)


        total_steps += 1
        # lr_scheduler.step()

    training_loss = training_loss / len(train_loader.sampler)
    train_loss.append(training_loss)

    # start validation!!
    if (epoch +1) % VAL_INTERVAL == 0:
        print('Starting Cross Validation...')
        total_Vsteps = 1
        CVcorrect = tot = count4 = 0
        with torch.no_grad():
            model.eval()
            for Xv, Yv in val_loader:
                count3 += 1
                count4 += 1
                Xv, Yv = Xv.to(device), Yv.to(device)

                # calculate the loss
                Yv_pred = model(Xv)
                # CVloss = F.cross_entropy(output, classes)
                CVloss = error(Yv_pred, Yv)
                cving_loss += CVloss.item()#*classes.size(0)

                # Compute accuracy
                for j, i in enumerate(Yv_pred):
                    if torch.argmax(i) == Yv[j]:
                        CVcorrect += 1

                    tot += 1

                accuracy_list.append(round(100 * CVcorrect / tot, 1))

                # log the information and add to tensorboard
                if total_Vsteps % 10 == 0:
                    with torch.no_grad():
                        _, CVpreds = torch.max(Yv_pred, 1)
                        CVaccuracy = torch.sum(CVpreds == Yv)

                        print('Epoch: {} \tCVStep: {} \tCVLoss: {:.4f} \tCVAcc: {}'
                            .format(epoch+1+(cont-1)*NUM_EPOCHS, total_Vsteps, CVloss.item(), CVaccuracy.item()/BATCH_SIZE)) # epoch+1
                        tbwriter.add_scalar('CVloss', CVloss.item(), total_Vsteps)
                        tbwriter.add_scalar('CVaccuracy', CVaccuracy.item(), total_Vsteps)

                total_Vsteps += 1

        ####
        cving_loss = cving_loss / len(val_loader.sampler)
        cv_loss.append(cving_loss)

        print(f"Validation Loss: {cving_loss: .5f}")
        # print(f"Average Validation Accuracy: {np.mean(accuracy_list[(count3 - count4):-1]): .3f} %")  # epoch
        print(f"Validation Accuracy: {CVcorrect/tot*100: .3f} %")  # epoch
        print(f"Max Validation Accuracy: {np.max(accuracy_list[(count3 - count4):-1]): .3f} %")

    # save checkpoints
    checkpoint_path = os.path.join(CHECKPOINT_DIR, 'alexnet_states_e{}.pkl'.format(epoch + 1))
    checkpoint_path2 = os.path.join(CHECKPOINT_DIR, 'alexnet_state_e{}.pkl'.format(epoch + 1))
    state = {
        'epoch': epoch+1+(cont-1)*NUM_EPOCHS,
        'total_steps': total_steps,
        'optimizer': optimizer.state_dict(),
        'model': model.state_dict(),
        # 'seed': seed,
    }
    if cving_loss <= cv_loss_min:
        print(f"Validation loss decreased({cv_loss_min: .6f} ==>{cving_loss: .6f}). Saving Model ...")
        torch.save(state, checkpoint_path)
        torch.save(model.state_dict(), checkpoint_path2)
        cv_loss_min = cving_loss


#%%
# Plot loss and accuracy
# title = 'AlexNet_03'

fig, (ax1, ax2) = plt.subplots(2, figsize=(16, 12))#, sharex=True)

ax1.plot(np.arange(1, len(accuracy_list)+1), accuracy_list, linewidth=2)
ax1.set_ylabel("Validation Accuracy", fontsize=14, fontweight='bold')
ax1.set_xlabel("Iterations", fontsize=22, fontweight='bold')
ax2.plot(np.arange(1,len(train_loss)+1), train_loss, linewidth=2, c='r', label='Training Loss')#(cont)*epochs+1
ax2.plot(np.arange(1,len(cv_loss)+1), cv_loss, linewidth=2, c='g', label='Validation Loss')
ax2.set_ylabel("Training/CV Loss", fontsize=14, fontweight='bold')
ax2.set_xlabel("Epochs", fontsize=22, fontweight='bold')
ax2.legend(fontsize=22)
for lab in (ax1.get_xticklabels() + ax1.get_yticklabels() + ax2.get_xticklabels() + ax2.get_yticklabels()):
    lab.set_fontsize(20)
fig.suptitle(title, fontsize=24, fontweight='bold')
plt.savefig('AlexNet_05.png')  #(title+'.png')
plt.show()
#%%
# Plot loss and accuracy
# title = 'AlexNet_03'

fig, (ax1, ax2) = plt.subplots(2, figsize=(16, 12))#, sharex=True)

ax1.plot(np.arange(1, 1251), accuracy_list[:1250], linewidth=2)
ax1.set_ylabel("Validation Accuracy", fontsize=14, fontweight='bold')
ax1.set_xlabel("Iterations", fontsize=22, fontweight='bold')
ax2.plot(np.arange(1,27), train_loss[:26], linewidth=2, c='r', label='Training Loss')#(cont)*epochs+1
ax2.plot(np.arange(1,27), cv_loss[:26], linewidth=2, c='g', label='Validation Loss')
ax2.set_ylabel("Training/CV Loss", fontsize=14, fontweight='bold')
ax2.set_xlabel("Epochs", fontsize=22, fontweight='bold')
ax2.legend(fontsize=22)
for lab in (ax1.get_xticklabels() + ax1.get_yticklabels() + ax2.get_xticklabels() + ax2.get_yticklabels()):
    lab.set_fontsize(20)
fig.suptitle(title, fontsize=24, fontweight='bold')
plt.savefig('AlexNet_05.png')  #(title+'.png')
plt.show()
#%%
# create test dataset and test data loader
testdataset = datasets.ImageFolder(TEST_IMG_DIR, transforms.Compose([
    transforms.RandomResizedCrop(IMAGE_DIM, scale=(0.9, 1.0), ratio=(0.9, 1.1)),
    transforms.CenterCrop(IMAGE_DIM),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
]))

TF =transforms.Compose([
    transforms.RandomResizedCrop(IMAGE_DIM, scale=(0.9, 1.0), ratio=(0.9, 1.1)),
    transforms.CenterCrop(IMAGE_DIM),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

invTF = transforms.Compose([transforms.Normalize(mean=[-0.485, -0.456, -0.406], std=[1/0.229, 1/0.224, 1/0.225]),])

# (mean=[0.5, 0.5, 0.5], std=[1, 1, 1])
# (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),

testdataloader = data.DataLoader(
    testdataset,
    shuffle=True,
    pin_memory=True,
    num_workers=3,
    drop_last=True,
    batch_size=TEST_BATCH_SIZE)

test_loader  = torch.utils.data.DataLoader(testdataloader.dataset, batch_size=TEST_BATCH_SIZE, shuffle=True)


#%%
# plot for viewing results of model
# all categories
# title2 = CHECKPOINT_DIR + '/alexnet_states_e6.pkl'
# model.load_state_dict(torch.load(title2))
nx, ny = 4, 4

plt.subplots(nx, ny, figsize = (12,12))

with torch.no_grad():
    model.eval()
    for X, _ in train_loader:
        Ycv_pred = model(X.to(device))
        X = invTF(X)
        # loss =  error(Ycv_pred, Y.to(device))
        # testing_loss += loss.item()*Y.size(0)

        # Compute accuracy
        for j, i in enumerate(Ycv_pred):
            plt.subplot(nx, ny, j+1)

            plt.imshow(X[j].permute(1, 2, 0))#.view(28, 28), cmap='gray', interpolation='none')
            plt.title(f"Prediction: \n {torch.argmax(i)}", fontsize=16, fontweight='bold')
            plt.xticks([])
            plt.yticks([])
            if j == (nx*ny-1):
                break
        if j == (nx*ny-1):
            break

plt.tight_layout()
plt.show()

#%%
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