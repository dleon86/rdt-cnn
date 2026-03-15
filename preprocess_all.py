import os
import pandas as pd
from PIL import Image
from tqdm import tqdm  # For progress bar
from transform_helper import extract_roi, tight_crop, enhance_image, simple_crop

def create_path_mapping(metadata_csv='data\\2022-05-uw-photos-metadata.csv', 
                       output_dir='data\\preprocessed_quidel_images'):
    """
    Create mapping between original and processed image paths
    """
    # Read the metadata and filter for quidel project
    df = pd.read_csv(metadata_csv)
    dfq = df[df['project_id'].isin(['uw-quidel-covid-2021'])].reset_index(drop=True)
    
    # Create mapping dictionary
    processed_paths = []
    
    print(f"Creating path mapping for {len(dfq)} images...")
    for _, row in dfq.iterrows():
        img_path = row['photo_uid']
        output_filename = f"processed_{os.path.basename(img_path)}"
        output_path = os.path.join(output_dir, output_filename).replace('\\', '/')
        
        processed_paths.append({
            'original_path': img_path,
            'processed_path': output_path
        })
    
    # Create and save the processed images CSV
    processed_df = pd.DataFrame(processed_paths)
    processed_df.to_csv(os.path.join(output_dir, 'processed_images.csv'), index=False)
    
    print(f"Path mapping complete. Created {len(processed_paths)} mappings.")
    print(f"Mapping saved to {os.path.join(output_dir, 'processed_images.csv')}")

def preprocess_all_images(metadata_csv='data\\2022-05-uw-photos-metadata.csv', 
                         output_dir='data\\preprocessed_quidel_images', 
                         image_dim=(200, 800)):
    """
    Preprocess all images from the metadata CSV and save them to output directory
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Read the metadata and filter for quidel project
    df = pd.read_csv(metadata_csv)
    dfq = df[df['project_id'].isin(['uw-quidel-covid-2021'])].reset_index(drop=True)
    
    # Create lists to store new paths and any errors
    processed_paths = []
    error_paths = []
    
    # Process each image
    print(f"Processing {len(dfq)} images...")
    for idx, row in tqdm(dfq.iterrows(), total=len(dfq)):
        try:
            img_path = row['photo_uid']
            # Load image
            input_path = os.path.join('data', '2022-05-uw-quidel-covid-2021', img_path)
            original_image = Image.open(input_path).convert('RGB')
            
            # Apply transformations in the same order as test script
            cropped_image = simple_crop(original_image, IMAGE_DIM=(200, 1500))
            tight_cropped = tight_crop(cropped_image, target_dim=image_dim)
            enhanced_image = enhance_image(tight_cropped)
            
            # Create output filename
            output_filename = f"processed_{os.path.basename(img_path)}"
            output_path = os.path.join(output_dir, output_filename).replace('\\', '/')
            
            # Save processed image
            enhanced_image.save(output_path)
            
            # Store the new path (using forward slashes)
            processed_paths.append({
                'original_path': img_path,
                'processed_path': output_path
            })
            
        except Exception as e:
            print(f"\nError processing image {img_path}: {str(e)}")
            error_paths.append({
                'original_path': img_path,
                'error': str(e)
            })
    
    # Create and save the processed images CSV
    processed_df = pd.DataFrame(processed_paths)
    processed_df.to_csv(os.path.join(output_dir, 'processed_images.csv'), index=False)
    
    # If there were any errors, save them to a separate CSV
    if error_paths:
        error_df = pd.DataFrame(error_paths)
        error_df.to_csv(os.path.join(output_dir, 'processing_errors.csv'), index=False)
        print(f"\nEncountered {len(error_paths)} errors. See processing_errors.csv for details.")
    
    print(f"\nProcessing complete. Processed {len(processed_paths)} images.")
    print(f"Results saved to {output_dir}")
    print(f"New image paths saved to {os.path.join(output_dir, 'processed_images.csv')}")

if __name__ == "__main__":
    print("uncomment to run")
    # preprocess_all_images(
    #     metadata_csv='data\\2022-05-uw-photos-metadata.csv',
    #     output_dir='data\\preprocessed_quidel_images',
    #     image_dim=(200, 800)
    # )
    create_path_mapping()