from torch.utils.data import Dataset
import pandas as pd
from PIL import Image

class RDTDataset(Dataset):
    def __init__(self, annotations_file, img_dir, transform=None):
        self.class_to_idx = dict([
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

        # self.class_to_idx = dict([
        #     (0, 'negative'),
        #     (1, '10.00 ng/mL'),
        #     (2, '5.00 ng/mL'),
        #     (3, '2.50 ng/mL'),
        #     (4, '1.25 ng/mL'),
        #     (5, '0.625 ng/mL'),
        #     (6, '0.3125 ng/mL'),
        #     (7, '0.1563 ng/mL'),
        #     (8, '0.0781 ng/mL'),
        #     (9, '0.0391 ng/mL'),
        #     (10, '0.0195 ng/mL'),
        #     (11, 'invalid')
        # ])

        # samples = self.make_dataset(self.root, self.class_to_idx)
        self.img_labels = pd.read_csv(annotations_file, header=None)
        # self.img_labels = annotations_file.values[0]
        # self.img_dir = img_dir
        self.img_dir = pd.read_csv(img_dir, header=None)
        # self.samples = list((self.img_labels, self.class_to_idx[[1]]))
        self.samples = list(zip(
            list(self.img_dir.values.squeeze().astype(str)),
            list(self.img_labels.values.squeeze().astype(int))
        ))
        self.transform = transform
        self.targets = [s[1] for s in self.samples]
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
                        'invalid'
                        ]
        self.imgs = self.samples

    def __len__(self):
        return len(list(self.img_labels.values.squeeze().astype(int)))

    def __getitem__(self, idx):
        # img_path = os.path.join(self.img_dir, self.img_labels.iloc[idx, 0])
        # img_path = os.path.join(self.img_dir.iloc[idx], str(self.img_labels.iloc[idx, 0]))
        # image = Image.open(img_path)  #.convert('RGB')

        image = Image.open(str(self.img_dir.iloc[idx, 0])).convert('RGB')  #[idx])
        # image = Image.open(list(self.img_dir.values.squeeze().astype(str))).convert('RGB')  #[idx])
        # image = read_image(self.img_dir[idx])   #[idx, 0])
        label = str(self.img_labels.iloc[idx, 0])   #[idx, 1]
        if self.transform:
            image = self.transform(image)
        # if self.target_transform:
        #     label = self.target_transform(label)
        return image, label
