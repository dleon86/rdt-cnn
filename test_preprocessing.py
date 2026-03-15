import os
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from transform_helper import extract_roi, enhance_image, simple_crop, tight_crop
from torchvision.transforms.functional import to_pil_image
import numpy as np  # Add this import

def test_image_preprocessing(csv_path, num_samples=5, random_seed=None):
    """
    Test image preprocessing showing each step
    """
    # Read the image paths
    df = pd.read_csv(csv_path, header=None, names=['photo_uid'])
    
    if random_seed is not None:
        df = df.sample(n=min(num_samples, len(df)), random_state=random_seed)
    else:
        df = df.sample(n=min(num_samples, len(df)))

    IMAGE_DIM = (350, 1500)
    
    for idx, img_path in enumerate(df['photo_uid']):
        try:
            # Load image
            original_image = Image.open(img_path).convert('RGB')
            
            # Apply each transformation step
            cropped_image = simple_crop(original_image, IMAGE_DIM)
            tight_cropped = tight_crop(cropped_image, debug=True)  # Added debug=True
            enhanced_image = enhance_image(tight_cropped)
            
            # Create figure with subplots
            plt.figure(figsize=(20, 5))
            
            # Original
            plt.subplot(141)
            plt.imshow(original_image)
            plt.title('Original')
            plt.axis('off')
            
            # After center crop
            plt.subplot(142)
            plt.imshow(cropped_image)
            plt.title('Center Cropped')
            plt.axis('off')
            
            # After tight crop
            plt.subplot(143)
            plt.imshow(tight_cropped)
            plt.title('Tight Cropped')
            plt.axis('off')
            
            # After enhancement
            plt.subplot(144)
            plt.imshow(enhanced_image)
            plt.title('Enhanced')
            plt.axis('off')
            
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            print(f"Error processing image {img_path}: {str(e)}")

if __name__ == "__main__":
    test_image_preprocessing('dfq_impath.csv', num_samples=5, random_seed=8)
