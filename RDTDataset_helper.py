from torch.utils.data import Dataset
import pandas as pd
from PIL import Image
import torch
import numpy as np

class RDTDataset(Dataset):
    def __init__(self, annotations_file, img_dir, regression=False):
        """
        Args:
            annotations_file: Path to CSV with labels (dilution values)
            img_dir: Path to CSV with preprocessed image paths
        """
        self.regression = regression
        # Read labels CSV
        try:
            self.img_labels = pd.read_csv(annotations_file, header=None)
        except:
            self.img_labels = pd.read_csv(annotations_file, header=0)
        
        # Read image paths CSV
        try:
            self.img_dir = pd.read_csv(img_dir)
            if 'processed_path' in self.img_dir.columns:
                image_paths = self.img_dir['processed_path'].values
            else:
                image_paths = self.img_dir.values.squeeze()
        except:
            # If simple CSV without headers
            self.img_dir = pd.read_csv(img_dir, header=None)
            image_paths = self.img_dir.values.squeeze()
        
        # Handle labels
        if isinstance(self.img_labels, pd.DataFrame) and 'dilution' in self.img_labels.columns:
            labels = self.img_labels['dilution'].values
        else:
            labels = self.img_labels.values.squeeze()
        
        # Create samples list and ensure labels are integers for classification
        self.samples = list(zip(
            list(image_paths.astype(str)),
            list(labels.astype(int))  # Changed from float to int
        ))
        
        # Store targets for sampler (as integers)
        self.targets = [int(s[1]) for s in self.samples]  # Ensure integers
        
        # Set up class names and mapping
        self.classes = [
            'negative',
            '10.00 ng/mL',
            '5.00 ng/mL',
            '2.50 ng/mL',
            '1.25 ng/mL',
            '0.625 ng/mL',
            '0.3125 ng/mL',
            '0.1563 ng/mL',
            '0.0781 ng/mL',
            '0.0391 ng/mL',
            '0.0195 ng/mL',
            '0.009765625 ng/mL',
            'invalid'
        ]
        
        self.class_to_idx = dict([
            ('negative',      0),
            ('10.00 ng/mL',   1),
            ('5.00 ng/mL',    2),
            ('2.50 ng/mL',    3),
            ('1.25 ng/mL',    4),
            ('0.625 ng/mL',   5),
            ('0.3125 ng/mL',  6),
            ('0.1563 ng/mL',  7),
            ('0.0781 ng/mL',  8),
            ('0.0391 ng/mL',  9),
            ('0.0195 ng/mL', 10),
            ('0.009765625 ng/mL', 11),
            ('invalid',      12)
        ])
        
        self.imgs = self.samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Args:
            idx: Index of the sample to fetch
            
        Returns:
            tuple: (image, label) where image is a preprocessed PIL Image and 
                  label is the class index or regression value
        """
        # Load preprocessed image
        img_path = self.samples[idx][0]
        image = Image.open(img_path).convert('RGB')
        
        # Convert to tensor
        image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        
        # Get label
        if self.regression:
            label = torch.tensor(self.img_labels.iloc[idx, 0], dtype=torch.float32)
        else:
            label = torch.tensor(self.img_labels.iloc[idx, 0], dtype=torch.long)
            
        return image, label
