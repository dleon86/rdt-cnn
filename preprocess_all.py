import os
import argparse
import pandas as pd
from PIL import Image
from tqdm import tqdm  # For progress bar
from transform_helper import extract_roi, tight_crop, enhance_image, simple_crop

# Default configurations per dataset
DATASET_CONFIGS = {
    'quidel': {
        'project_ids': ['uw-quidel-covid-2021'],
        'image_base_dirs': {
            'uw-quidel-covid-2021': 'data/2022-05-uw-quidel-covid-2021',
        },
        'output_dir': 'data/preprocessed_quidel_images',
    },
    'access_bio': {
        'project_ids': ['uw-access-bio', 'uw-access-bio-2'],
        'image_base_dirs': {
            'uw-access-bio': 'data/2022-05-uw-access-bio',
            'uw-access-bio-2': 'data/2022-05-uw-access-bio-2',
        },
        'output_dir': 'data/preprocessed_access_bio_images',
    },
}

def create_path_mapping(metadata_csv='data/2022-05-uw-photos-metadata.csv',
                       output_dir='data/preprocessed_quidel_images',
                       project_ids=None,
                       image_base_dirs=None):
    """
    Create mapping between original and processed image paths.

    Parameters
    ----------
    metadata_csv : str
        Path to the shared photos metadata CSV.
    output_dir : str
        Directory where processed images (and the mapping CSV) will be saved.
    project_ids : list of str, optional
        Project IDs to include. Defaults to ['uw-quidel-covid-2021'].
    image_base_dirs : dict, optional
        Mapping of project_id -> base directory for raw images.
        Included for API consistency; not used in path-mapping logic.
    """
    if project_ids is None:
        project_ids = ['uw-quidel-covid-2021']
    if image_base_dirs is None:
        image_base_dirs = {'uw-quidel-covid-2021': 'data/2022-05-uw-quidel-covid-2021'}

    # Read the metadata and filter for requested projects
    df = pd.read_csv(metadata_csv)
    dfq = df[df['project_id'].isin(project_ids)].reset_index(drop=True)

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

    # Create output directory if needed
    os.makedirs(output_dir, exist_ok=True)

    # Create and save the processed images CSV
    processed_df = pd.DataFrame(processed_paths)
    processed_df.to_csv(os.path.join(output_dir, 'processed_images.csv'), index=False)

    print(f"Path mapping complete. Created {len(processed_paths)} mappings.")
    print(f"Mapping saved to {os.path.join(output_dir, 'processed_images.csv')}")

def preprocess_all_images(metadata_csv='data/2022-05-uw-photos-metadata.csv',
                         output_dir='data/preprocessed_quidel_images',
                         image_dim=(200, 800),
                         project_ids=None,
                         image_base_dirs=None):
    """
    Preprocess all images from the metadata CSV and save them to output directory.

    Parameters
    ----------
    metadata_csv : str
        Path to the shared photos metadata CSV.
    output_dir : str
        Directory where processed images will be saved.
    image_dim : tuple of int
        Target dimensions (height, width) for tight cropping.
    project_ids : list of str, optional
        Project IDs to include. Defaults to ['uw-quidel-covid-2021'].
    image_base_dirs : dict, optional
        Mapping of project_id -> base directory containing raw images.
        Defaults to Quidel paths.
    """
    if project_ids is None:
        project_ids = ['uw-quidel-covid-2021']
    if image_base_dirs is None:
        image_base_dirs = {'uw-quidel-covid-2021': 'data/2022-05-uw-quidel-covid-2021'}

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Read the metadata and filter for requested projects
    df = pd.read_csv(metadata_csv)
    dfq = df[df['project_id'].isin(project_ids)].reset_index(drop=True)

    # Create lists to store new paths and any errors
    processed_paths = []
    error_paths = []

    # Process each image
    print(f"Processing {len(dfq)} images...")
    # Validate that every project_id has a matching entry in image_base_dirs
    missing_keys = set(project_ids) - set(image_base_dirs.keys())
    if missing_keys:
        raise ValueError(
            f"image_base_dirs is missing entries for project_id(s): {missing_keys}. "
            f"Available keys: {list(image_base_dirs.keys())}"
        )

    for idx, row in tqdm(dfq.iterrows(), total=len(dfq)):
        img_path = "unknown"
        try:
            img_path = row['photo_uid']
            # Look up the correct base directory for this project
            base_dir = image_base_dirs[row['project_id']]
            input_path = os.path.join(base_dir, img_path)

            # Load image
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
    parser = argparse.ArgumentParser(
        description="Preprocess RDT images for a given dataset."
    )
    parser.add_argument(
        '--dataset',
        choices=['quidel', 'access_bio'],
        default='quidel',
        help="Which dataset to preprocess (default: quidel)"
    )
    args = parser.parse_args()

    config = DATASET_CONFIGS[args.dataset]

    print(f"Preprocessing dataset: {args.dataset}")
    print(f"  Project IDs: {config['project_ids']}")
    print(f"  Output dir:  {config['output_dir']}")

    preprocess_all_images(
        metadata_csv='data/2022-05-uw-photos-metadata.csv',
        output_dir=config['output_dir'],
        image_dim=(200, 800),
        project_ids=config['project_ids'],
        image_base_dirs=config['image_base_dirs'],
    )
