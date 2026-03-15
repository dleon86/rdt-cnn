import torch
import numpy as np
import pandas as pd
from torch.utils import data
from torch.utils.data.sampler import SubsetRandomSampler, WeightedRandomSampler
from RDTDataset_helper import RDTDataset
from sklearn.model_selection import StratifiedShuffleSplit
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_weighted_sampler(dataset):
    """Create a weighted sampler for imbalanced dataset (Classification Only)"""
    targets = torch.tensor(dataset.targets, dtype=torch.long)
    
    if not torch.all(targets >= 0):
        raise ValueError("Targets contain negative values, which are invalid for bincount.")
    
    class_counts = torch.bincount(targets)
    
    if len(class_counts) == 0:
        raise ValueError("No classes found in targets.")
    
    class_weights = 1. / class_counts.float()
    sample_weights = class_weights[targets]
    return WeightedRandomSampler(sample_weights, len(sample_weights))

def loadQuideldata(BATCH_SIZE, TEST_BATCH_SIZE, subset=False, regression=False):
    """
    Load preprocessed Quidel dataset with all necessary preprocessing steps
    """
    # Load original metadata and path mapping
    df = pd.read_csv('data\\2022-05-uw-photos-metadata.csv')
    path_mapping = pd.read_csv('data\\preprocessed_quidel_images\\processed_images.csv')
    
    # Filter for quidel project and merge with path mapping
    dfq = df[df['project_id'].isin(['uw-quidel-covid-2021'])].reset_index(drop=True)
    dfq = dfq.merge(path_mapping, left_on='photo_uid', right_on='original_path', how='left')
    
    # Clean 'rdt_id' by stripping whitespace
    dfq['rdt_id'] = dfq['rdt_id'].astype(str).str.strip()
    
    # Store original length of dfq
    original_len = len(dfq)
    logger.info(f"Original dataset size: {original_len}")
    
    # Remove problematic rdt_ids (46, 47)
    problematic_ids = ['46', '47']
    logger.info("Rows with problematic rdt_id (46, 47) and their surrounding entries:")
    logger.info(dfq[dfq['rdt_id'].isin(['45', '46', '47', '48'])][['rdt_id', 'notes']])
    
    to_remove = dfq[
        (dfq['rdt_id'].isin(problematic_ids)) & 
        (~dfq['notes'].str.contains('replace', case=False, na=False))
    ]

    rows_removed = len(to_remove)
    logger.info(f"Rows to be removed: {rows_removed}")
    
    if rows_removed != 10:
        raise ValueError(f"Expected to remove exactly 10 rows, but removed {rows_removed} rows.")
    
    # Clean up control line labels
    control_line_map = {
        'true': 'positive',
        'false': 'negative',
        'saturated': 'positive'
    }
    dfq['control_line'] = dfq['control_line'].map(control_line_map).fillna(dfq['control_line'])
    
    # Remove the problematic rows and filter for valid tests
    dfq = dfq.drop(to_remove.index).reset_index(drop=True)
    df_valid = dfq[dfq['control_line'] == 'positive'].reset_index(drop=True)
    
    logger.info(f"Dataset size after filtering: {len(df_valid)}")

    # Create concentration mapping (ng/mL)
    concentration_map = {
        0: 0.0,       # negative control
        1: 10.0,      # 10 ng/mL
        2: 5.0,       # 5 ng/mL
        3: 2.5,       # 2.5 ng/mL
        4: 1.25,      # 1.25 ng/mL
        5: 0.625,     # 0.625 ng/mL
        6: 0.3125,    # 0.3125 ng/mL
        7: 0.156,     # 0.156 ng/mL
        8: 0.078,     # 0.078 ng/mL
        9: 0.0195,    # 0.0195 ng/mL
        10: 0.009765625  # 0.009765625 ng/mL
    }

    # Handle subset case if needed
    if subset and not regression:
        if len(df_valid) < 512:
            raise ValueError("Not enough samples to create a subset of 512.")
        rind = np.random.choice(len(df_valid), 512, replace=False)
        df_valid = df_valid.iloc[rind]
        logger.info(f"Creating subset of size: {len(df_valid)}")

    # Map photo paths to processed image paths
    df_valid['processed_path'] = df_valid['photo_uid'].apply(
        lambda x: path_mapping.get(f'data\\2022-05-uw-quidel-covid-2021\\{x}')
    )

    # Save labels and image paths
    df_valid[['dilution']].to_csv('.\\data\\preprocessed_quidel_images\\dfq_labels.csv', index=False, header=None)
    
    # Save processed paths correctly
    df_valid[['processed_path']].to_csv('.\\data\\preprocessed_quidel_images\\dfq_impath.csv', 
                                      index=False, 
                                      header=['processed_path'])  # Keep the header

    class RDTDatasetWithConversion(RDTDataset):
        def __init__(self, annotations_file, img_dir, regression=False, concentration_map=None):
            super().__init__(annotations_file, img_dir, regression=regression)
            self.regression = regression
            self.concentration_map = concentration_map
            
            # Store dilution values for weighted sampling
            self.targets = self.img_labels.iloc[:, 0].values
            
        def __getitem__(self, idx):
            image, dilution_label = super().__getitem__(idx)
            
            if self.regression and self.concentration_map is not None:
                # Convert dilution to concentration for regression
                concentration = self.concentration_map[int(dilution_label)]
                # Add small constant before log transform
                epsilon = 0.001
                log_concentration = np.log2(concentration + epsilon)
                return image, torch.tensor(log_concentration, dtype=torch.float32)
            
            return image, dilution_label

    # Create dataset with conversion capability
    dataset = RDTDatasetWithConversion(
        annotations_file='.\\data\\preprocessed_quidel_images\\dfq_labels.csv',
        img_dir='.\\data\\preprocessed_quidel_images\\dfq_impath.csv',
        regression=regression,
        concentration_map=concentration_map
    )

    # Stratified split using dilution classes
    stratify_labels = df_valid['dilution']
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, temp_idx = next(sss.split(np.zeros(len(df_valid)), stratify_labels))
    
    # Split temp_idx into validation and test
    val_idx = temp_idx[:len(temp_idx)//2]
    test_idx = temp_idx[len(temp_idx)//2:]
    
    logger.info(f"Train size: {len(train_idx)}, Val size: {len(val_idx)}, Test size: {len(test_idx)}")

    # Always use weighted sampling for training split
    sample_weights = create_weighted_sampler(dataset).weights
    train_sampler = WeightedRandomSampler(
        weights=sample_weights[train_idx],
        num_samples=len(train_idx)
    )
    
    val_sampler = SubsetRandomSampler(val_idx)
    test_sampler = SubsetRandomSampler(test_idx)
    
    # Create data loaders
    train_loader = data.DataLoader(dataset, sampler=train_sampler, batch_size=BATCH_SIZE)
    val_loader = data.DataLoader(dataset, sampler=val_sampler, batch_size=BATCH_SIZE)
    test_loader = data.DataLoader(dataset, sampler=test_sampler, batch_size=TEST_BATCH_SIZE)
    
    logger.info('Dataloaders created')
    
    return train_loader, val_loader, test_loader
