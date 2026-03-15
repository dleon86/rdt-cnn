import os
import torch
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from CNet import CNet
from RDTDataset_helper import RDTDataset
from loadQuideldata import loadQuideldata
from visualization_helpers import plot_test_results
from regAccuracy import print_accuracy_stats
from sklearn.metrics import confusion_matrix
import seaborn as sns

def analyze_saved_model(model_path, title, batch_size=16, regression=True):
    """
    Analyze a saved model's performance
    Args:
        model_path (str): Path to the saved model
        title (str): Title for the plots
        batch_size (int): Batch size for evaluation
        regression (bool): Whether the model was trained for regression
    """
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Initialize model with correct regression flag
    model = CNet(regression=regression).to(device)
    
    # Load the state dict
    checkpoint = torch.load(model_path)
    if 'model' in checkpoint:  # If it's the full checkpoint
        model.load_state_dict(checkpoint['model'])
    else:  # If it's just the model state dict
        model.load_state_dict(checkpoint)
    
    model.eval()
    
    # Get test data with matching regression flag
    test_loader = loadQuideldata(batch_size, batch_size, subset=False, regression=regression)[2]
    
    # Create figures directory
    figures_dir = './figures'
    os.makedirs(figures_dir, exist_ok=True)
    
    # Evaluate model
    test_predictions = []
    test_targets = []
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            
            if not regression:
                # For classification, get the predicted class
                outputs = outputs.argmax(dim=1)
            
            # Store predictions and targets
            test_predictions.extend(outputs.cpu().numpy())
            test_targets.extend(targets.cpu().numpy())
    
    # Convert to tensors for analysis
    test_predictions = torch.tensor(test_predictions)
    test_targets = torch.tensor(test_targets)
    
    # Calculate and print accuracy statistics
    print_accuracy_stats(test_targets, test_predictions, regression=regression)
    
    if regression:
        # Regression plots
        plt.figure(figsize=(10, 10))
        plt.scatter(test_targets, test_predictions, alpha=0.5)
        plt.plot([min(test_targets), max(test_targets)], 
                [min(test_targets), max(test_targets)], 'r--', label='Perfect Prediction')
        
        # Add error bounds (±20%)
        x = np.linspace(min(test_targets), max(test_targets), 100)
        plt.fill_between(x, x*0.8, x*1.2, alpha=0.2, color='g', label='±20% Error Band')
        
        plt.xlabel('True Values')
        plt.ylabel('Predictions')
        plt.title(f'Model Predictions vs True Values\n(Points in green band are considered correct)')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(figures_dir, f'{title}_predictions.png'))
        plt.close()
        
        # Plot prediction error distribution
        errors = [pred - target for pred, target in zip(test_predictions, test_targets)]
        plt.figure(figsize=(10, 6))
        plt.hist(errors, bins=50)
        plt.xlabel('Prediction Error')
        plt.ylabel('Count')
        plt.title('Distribution of Prediction Errors')
        plt.grid(True)
        plt.savefig(os.path.join(figures_dir, f'{title}_error_distribution.png'))
        plt.close()
    else:
        # Classification plots
        # Plot confusion matrix
        cm = confusion_matrix(test_targets, test_predictions)
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.title('Confusion Matrix')
        plt.savefig(os.path.join(figures_dir, f'{title}_confusion_matrix.png'))
        plt.close()
    
    # Plot test results
    plot_test_results(model, test_loader, device, title, regression=regression)

if __name__ == "__main__":
    # Example usage
    OUTPUT_DIR = 'D:\\GradSchool\\AMATH563\\Project\\CNet_data_out'  # Keep this for model outputs
    LOG_DIR = OUTPUT_DIR + '\\tblogs'  # tensorboard logs
    CHECKPOINT_DIR = OUTPUT_DIR + '\\models'  # model checkpoints
    model_path = CHECKPOINT_DIR + '\\RDTCNN_Quidel_11_reg__fold_0_states.pkl'  # Update this path
    title = "RDTCNN_Quidel_11_reg_fold_0"  # Update this title
    analyze_saved_model(model_path, title, batch_size=16, regression=True)
    
    # df = pd.read_csv('.\\data\\2022-05-uw-photos-metadata.csv')
    # # see how many of each dilution there are
    # print(df['dilution'].value_counts().sort_index())
    
    # # see how many of each control_line there are
    # print(df['control_line'].value_counts().sort_index())
    
    # # see what all of the notes are and their counts
    # print(df['notes'].value_counts().sort_index())
