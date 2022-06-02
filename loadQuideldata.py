import torch
import numpy as np
import pandas as pd
from torch.utils import data
from torch.utils.data.sampler import SubsetRandomSampler
from RDTDataset_helper import RDTDataset
from transform_helper import trform

def loadQuideldata(BATCH_SIZE, TEST_BATCH_SIZE, subet=False):
    # prep the transforms
    transform = trform()

    # #%% Loading full dataset
    df = pd.read_csv('data\\2022-05-uw-photos-metadata.csv')  # , sep=',')
    set = ['uw-quidel-covid-2021']
    dfq = df[df['project_id'].isin(set)].reset_index()  # choose only quidel data
    col_id = list(dfq.columns)

    # fix mislabeled data
    dfq.loc[dfq['rdt_id'] == '124121', 'rdt_id'] = "121"
    dfq.loc[dfq['rdt_id'] == '.214', 'rdt_id'] = "214"

    # set the invalid dilution value to 11
    invset = ['false']
    dfq.loc[dfq['control_line'].isin(invset), 'dilution'] = 11

    # this is for loading the full dataset
    if subet==False:
        # mute this if you want to do subset (samp)
        dfq = dfq[['dilution', 'photo_uid']]
        dfq['loc'] = 'data\\2022-05-uw-quidel-covid-2021\\'  # './qwork/'
        dfq['photo_uid'] = dfq['loc'] + dfq['photo_uid']
        dfq = dfq.drop(['loc'], axis=1)
        dfq['dilution'] = dfq['dilution'].values
        dfq.to_csv('.\\dfq_labels.csv', columns=['dilution'], index=False, header=None)
        dfq.to_csv('.\\dfq_impath.csv', columns=['photo_uid'], index=False, header=None)

        dataset = RDTDataset(annotations_file='dfq_labels.csv', img_dir='dfq_impath.csv', transform=transform)

    else:
        # separate subset of data for figuring out dataloader
        dfq_samp = dfq.iloc[:256]

        rind = np.random.randint(0, 2000, 512)

        # # mute this if you want to do full set (above)
        dfq_samp = dfq.iloc[rind]
        dfq_samp = dfq_samp[['dilution', 'photo_uid']]
        dfq_samp['loc'] = 'data\\2022-05-uw-quidel-covid-2021\\'  #'./qwork/'
        dfq_samp['photo_uid'] = dfq_samp['loc'] + dfq_samp['photo_uid']
        dfq_samp = dfq_samp.drop(['loc'], axis=1)
        dfq_samp['dilution'] = dfq_samp['dilution'].values   #.astype(str)
        dfq_samp.to_csv('.\\dfq_samp_labels.csv', columns=['dilution'], index=False, header=None)
        dfq_samp.to_csv('.\\dfq_samp_impath.csv', columns=['photo_uid'], index=False, header=None)

        dataset = RDTDataset(annotations_file='dfq_samp_labels.csv', img_dir='dfq_samp_impath.csv', transform=transform)

    print('Datasets created')

    dataloader = data.DataLoader(
        dataset,
        shuffle=True,
        pin_memory=True,
        num_workers=3,
        drop_last=False,  # True,
        batch_size=BATCH_SIZE
    )
    print('Dataloader created')

    # set up for validation set
    idx = list(range(len(dataset)))
    np.random.shuffle(idx)
    # split 20% of training set for validation and test set
    split = int(np.floor(0.2 * len(dataset)))
    cv_samp    = SubsetRandomSampler(idx[:int(split / 2)])
    test_samp  = SubsetRandomSampler(idx[int(split / 2):split])
    train_samp = SubsetRandomSampler(idx[split:])

    # Use Data Loader
    train_loader = torch.utils.data.DataLoader(dataloader.dataset, sampler=train_samp, batch_size=BATCH_SIZE)
    val_loader = torch.utils.data.DataLoader(dataloader.dataset, sampler=cv_samp, batch_size=BATCH_SIZE)
    test_loader = torch.utils.data.DataLoader(dataloader.dataset, sampler=test_samp, batch_size=TEST_BATCH_SIZE)

    print('Dataloaders created')

    return train_loader, val_loader, test_loader