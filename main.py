import os
import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from tensorboardX import SummaryWriter
from CNet import CNet
from RDT_trainer import RDT_trainer
from ImagePlot_helper import show_batch
from loadQuideldata import loadQuideldata
from TestPlot_helper import show_testimages
from transform_helper import trform
from cross_validation import k_fold_cross_validation
from visualization_helpers import plot_test_results, visualize_feature_maps, analyze_model_architecture
from RDTDataset_helper import RDTDataset

## %%

# title = 'RDTCNN_Quidel_04_class_'
title = 'RDTCNN_Quidel_12_reg_'
# title = 'RDTCNN_Quidel_09_reg_'
# title = 'RDTCNN_Quidel_03_state_e19'
# reg_05: switch to leakyrelu(), Lrate:, Mom: .95, Dropout: .4,
# reg_06: switch to tanh()
# reg_07: switch to tanh() switched initiallization and adjusting weight_decay
# reg_08: switch to sigmoid()
# reg_08: switch back to Leakyrelu(alpha=0.1), .9, Dropout: .4, Lrate: 7.5e-4
# reg_08: switch back to Leakyrelu(alpha=0.05), .98, Dropout: .5, Lrate: 2.5e-4

# define pytorch device - useful for device-agnostic execution
torch.cuda.empty_cache()  # clear gpu cache
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# device = torch.device('cpu')

# choose classification (reg=False) or regression
# reg = False   #True
reg = True

# define model parameters
NUM_EPOCHS   = 40   # 20 #90  # original paper
BATCH_SIZE   = 2**4 #
DROPOUT      = 0.4
LR_INIT      = 0.0001
W_DECAY      = 0.00005   # 0.00005
MOMENTUM     = 0.9
LR_DECAY     = 0.8
LR_STEP      = 5
VAL_INTERVAL = 1
DEVICE_IDS   = [0]  # GPUs to use
TEST_BATCH_SIZE = BATCH_SIZE #128

if reg == False:
    NUM_CLASSES  = 12  # 12 Dilutions including null & invalid
else:
    NUM_CLASSES  = 1

IMAGE_DIM = (350, 1500) #(4032, 3024)  #227  # pixels

# modify this to point to your data directory
DATA_DIR = 'data/preprocessed_quidel_images'  # Directory with preprocessed images
OUTPUT_DIR = 'D:\\GradSchool\\AMATH563\\Project\\CNet_data_out'  # Keep this for model outputs
LOG_DIR = OUTPUT_DIR + '\\tblogs'  # tensorboard logs
CHECKPOINT_DIR = OUTPUT_DIR + '\\models'  # model checkpoints

# make checkpoint path directory
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# #%%


tbwriter = SummaryWriter(log_dir=LOG_DIR)
print('TensorboardX summary writer created')

# # First run loadQuideldata to create the label files
# loadQuideldata(BATCH_SIZE=16, TEST_BATCH_SIZE=16, subset=False, regression=reg)

# Then create the dataset
dataset = RDTDataset(
    annotations_file='dfq_labels.csv',  # Contains dilution values
    img_dir='data\preprocessed_quidel_images\processed_images.csv'  # Contains paths to preprocessed images
    # img_dir='dfq_impath.csv'  # Contains paths to preprocessed images
)

# Run k-fold cross-validation
best_model, fold_results = k_fold_cross_validation(
    dataset,
    k=5, 
    batch_size=BATCH_SIZE, 
    num_epochs=NUM_EPOCHS,
    learning_rate=LR_INIT, 
    device=device, 
    regression=reg, 
    dropout=DROPOUT, 
    w_decay=W_DECAY,
    # momentum=MOMENTUM, 
    # lr_decay=LR_DECAY, 
    # lr_step=LR_STEP, 
    val_interval=VAL_INTERVAL,
    checkpoint_dir=CHECKPOINT_DIR, 
    title=title,
    tbwriter=tbwriter  # Pass the TensorBoard writer
)


# k_fold_cross_validation(dataset, k=5, batch_size=BATCH_SIZE, num_epochs=NUM_EPOCHS, learning_rate=LR_INIT, device=device)

# Perform analysis on the best model
test_loader = loadQuideldata(BATCH_SIZE, TEST_BATCH_SIZE, subset=False, regression=reg)[2]  # Get test loader

# Plot test results
plot_test_results(best_model, test_loader, device, title)

# Visualize feature maps
visualize_feature_maps(best_model, test_loader, device, title)

# Analyze model architecture
analyze_model_architecture(best_model)

# Close the TensorBoard writer
tbwriter.close()
