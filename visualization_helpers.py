import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage

def plot_test_results(model, test_loader, device, title):
    model.eval()
    Yt_labs, Yt_plabs = [], []
    with torch.no_grad():
        for X, Y in test_loader:
            X, Y = X.to(device), Y.to(device)
            Y_pred = model(X)
            Yt_labs.extend(Y.cpu().numpy())
            Yt_plabs.extend(Y_pred.cpu().numpy())
    
    Yt_labs = np.array(Yt_labs)
    Yt_plabs = np.array(Yt_plabs)
    
    # Full range plot
    plt.figure(figsize=(12, 12))
    plt.scatter(2**Yt_plabs-2, 2**Yt_labs-2, c=np.log2(Yt_labs+0.1), cmap='prism', alpha=0.5)
    plt.plot((-1, 11), (-1, 11), '--', c='c')
    plt.xlabel('Predicted Value (ng/mL)')
    plt.ylabel('True Value (ng/mL)')
    plt.title(f'Test Set Predictions\nQuidel COVID-19 Dataset\n{title}')
    plt.savefig(f'./figures/TestPredictions_{title}.png')
    plt.close()
    
    # Zoomed-in plot
    plt.figure(figsize=(12, 15))
    plt.scatter(2**Yt_plabs-2, 2**Yt_labs-2, c=np.log2(Yt_labs+0.1), cmap='prism', alpha=0.5)
    plt.plot((-1, 11), (-1, 11), '--', c='c')
    plt.xlim(-1.05, 0.7)
    plt.ylim(-1.04, 0.7)
    plt.xlabel('Predicted Value (ng/mL)')
    plt.ylabel('True Value (ng/mL)')
    plt.title(f'Test Set Predictions (Zoomed)\nQuidel COVID-19 Dataset\n{title}')
    plt.savefig(f'./figures/TestPredictions_{title}_Zoomed.png')
    plt.close()

def visualize_feature_maps(model, test_loader, device, title):
    model.eval()
    X, _ = next(iter(test_loader))
    X = X.to(device)
    
    # Pass input through initial layers
    with torch.no_grad():
        initial_output = model.initial(X)
        feature_maps = model.layer1(initial_output)  # Get feature maps from the first residual block
    
    # Plot first 16 feature maps
    fig, axs = plt.subplots(4, 4, figsize=(20, 20))
    for i, ax in enumerate(axs.flat):
        if i < feature_maps.size(1):
            ax.imshow(ndimage.rotate(feature_maps[0, i].cpu().detach().numpy(), -90), cmap='viridis')
        ax.axis('off')
    plt.suptitle('Feature Maps from First Residual Block', fontsize=16)
    plt.savefig(f'./figures/FeatureMaps_{title}.png')
    plt.close()

def analyze_model_architecture(model):
    conv_layers = 0
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d):
            conv_layers += 1
    print(f"Total convolutional layers: {conv_layers}")
