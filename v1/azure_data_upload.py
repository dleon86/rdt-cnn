import os
import glob
from azure.storage.blob import BlobServiceClient, BlobClient, ContainerClient

connection_string = os.environ.get('AZURE_STORAGE_CONNECTION_STRING', '')  # key removed — set via environment variable
container_name = 'leon-cnnlfa-data'

# Create a BlobServiceClient object
blob_service_client = BlobServiceClient.from_connection_string(connection_string)

# Create a container client object
container_client = blob_service_client.get_container_client(container_name)

# Get the list of directories in the data folder
data_path = os.path.join(r'C:\Users\danny\Documents\School\Spr2022\Project563', 'data')
batch_folders = [f for f in glob.glob(os.path.join(data_path, '*')) if os.path.isdir(f)]

# Upload each batch of images to a separate subdirectory within the container
for batch_dir in batch_folders:
    batch_folder = os.path.basename(batch_dir)
    for root, dirs, files in os.walk(batch_dir):
        for file in files:
            # Create a blob name with the prefix (subdirectory) included
            blob_name = os.path.join(batch_folder, file)

            # Upload each file to the subdirectory in the container with the same name
            blob_client = container_client.get_blob_client(blob=blob_name)
            with open(os.path.join(root, file), 'rb') as data:
                blob_client.upload_blob(data)