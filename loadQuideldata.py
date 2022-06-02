import pandas as pd
import numpy as np

def loadQuideldata(subet=False):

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

    if subet==False:
        # mute this if you want to do subset (samp)
        dfq = dfq[['dilution', 'photo_uid']]
        dfq['loc'] = 'data\\2022-05-uw-quidel-covid-2021\\'  # './qwork/'
        dfq['photo_uid'] = dfq['loc'] + dfq['photo_uid']
        dfq = dfq.drop(['loc'], axis=1)
        dfq['dilution'] = dfq['dilution'].values
        dfq.to_csv('.\\dfq_labels.csv', columns=['dilution'], index=False, header=None)
        dfq.to_csv('.\\dfq_impath.csv', columns=['photo_uid'], index=False, header=None)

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
