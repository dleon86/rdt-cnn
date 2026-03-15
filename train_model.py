import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.utils.data import random_split
from model import CNet
from trainer import RDT_trainer
from evaluate import evaluate_model

def train_model(dataset, batch_size=16, num_epochs=40, 
                learning_rate=0.0003,
                device='cuda', 
                regression=True, 
                dropout=0.2,
                w_decay=0.0001,
                grad_clip=1.0,
                checkpoint_dir='./checkpoints', 
                title='RDTCNN', 
                tbwriter=None):
    
    # Split data: 70% train, 15% validation, 15% test
    train_size = int(0.7 * len(dataset))
    val_size = int(0.15 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size]
    )
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    
    # Initialize model with regression flag
    model = CNet(regression=regression, dropout=dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), 
                               lr=learning_rate, 
                               weight_decay=w_decay)
    criterion = nn.HuberLoss(delta=1.0) if regression else nn.CrossEntropyLoss()
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True, min_lr=1e-6
    )
    
    # Train the model
    model, train_loss, cv_loss, accuracy_list, _, _, _, _ = RDT_trainer(
        model, train_loader, val_loader, optimizer, criterion, lr_scheduler, 
        tbwriter, [], [], [], num_epochs, batch_size, 1, checkpoint_dir,
        title, device, grad_clip=grad_clip, th=1e-7, cont_train=False, reg=regression
    )
    
    # Final evaluation on test set
    test_metrics = evaluate_model(model, test_loader, criterion, device, regression)
    print(f"Final Test Results:")
    print(f"Loss: {test_metrics['loss']:.4f}")
    print(f"Accuracy: {test_metrics['accuracy']:.2f}%")
    
    return model, test_metrics
