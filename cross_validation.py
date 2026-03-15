import os
import torch
import numpy as np
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, SubsetRandomSampler
from torch.utils.data.sampler import WeightedRandomSampler
from CNet import CNet
from RDT_trainer import RDT_trainer
from loadQuideldata import loadQuideldata
from sklearn.metrics import r2_score
from regAccuracy import regAcc
import torch.nn as nn

def k_fold_cross_validation(dataset, k=5, batch_size=16, num_epochs=40, 
                          learning_rate=0.0003,  # Adjusted for Adam
                          device='cuda', 
                          regression=True, 
                          dropout=0.2,
                          w_decay=0.0001,  # Adjusted for Adam
                          grad_clip=1.0,  # Add gradient clipping
                          val_interval=1, 
                          checkpoint_dir='./checkpoints', 
                          title='RDTCNN', 
                          tbwriter=None):
    kfold = KFold(n_splits=k, shuffle=True)
    
    all_fold_results = []
    
    # Create test set (20% of data)
    test_size = int(0.2 * len(dataset))
    train_val_size = len(dataset) - test_size
    train_val_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_val_size, test_size], generator=torch.Generator().manual_seed(42))
    
    # Create test loader
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    
    for fold, (train_ids, val_ids) in enumerate(kfold.split(range(train_val_size))):
        print(f'FOLD {fold}')
        print('--------------------------------')
        
        train_subsampler = SubsetRandomSampler(train_ids)
        val_subsampler = SubsetRandomSampler(val_ids)
        
        train_loader = DataLoader(dataset, batch_size=batch_size, sampler=train_subsampler)
        val_loader = DataLoader(dataset, batch_size=batch_size, sampler=val_subsampler)
        
        model = CNet(num_classes=1 if regression else 12, dropout=dropout).to(device)
        
        # Use Adam optimizer
        optimizer = torch.optim.Adam(model.parameters(), 
                                   lr=learning_rate, 
                                   weight_decay=w_decay,
                                   betas=(0.9, 0.999))
        
        # Use Huber Loss (combination of L1 and L2 loss)
        criterion = nn.HuberLoss(delta=1.0) if regression else nn.CrossEntropyLoss()
        
        # Learning rate scheduler with better parameters
        lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',           # Reduce LR when metric stops decreasing
            factor=0.5,          # Multiply LR by this factor
            patience=5,          # Number of epochs with no improvement after which LR will be reduced
            verbose=True,        # Print message when LR is reduced
            min_lr=1e-6         # Don't reduce LR below this value
        )
        
        # Train and evaluate the model for this fold
        model, train_loss, cv_loss, accuracy_list, _, _, _, _ = RDT_trainer(
            model, train_loader, val_loader, optimizer, criterion, lr_scheduler, tbwriter,
            [], [], [], num_epochs, batch_size, val_interval, checkpoint_dir,
            f"{title}_fold_{fold}", device, grad_clip=grad_clip, th=1e-7, cont_train=False, reg=regression
        )
        
        # Test evaluation
        model.eval()
        test_loss = 0
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                test_loss += loss.item()
                
                if regression:
                    # Calculate relative accuracy with 20% tolerance
                    relative_error = torch.abs(outputs - targets) / (torch.abs(targets) + 1e-8)
                    test_correct += torch.sum(relative_error <= 0.2).item()
                else:
                    _, predicted = outputs.max(1)
                    test_correct += predicted.eq(targets).sum().item()
                test_total += targets.size(0)
        
        avg_test_loss = test_loss / len(test_loader)
        test_accuracy = 100. * test_correct / test_total
        
        print(f'Test Loss for Fold {fold}: {avg_test_loss}')
        print(f'Test Accuracy for Fold {fold}: {test_accuracy}%')
        
        # Save the model for this fold
        torch.save(model.state_dict(), os.path.join(checkpoint_dir, f'{title}_fold_{fold}.pth'))
        
        # Collect metrics for later analysis
        fold_results = {
            'fold': fold,
            'test_loss': avg_test_loss,
            'test_accuracy': test_accuracy
        }
        all_fold_results.append(fold_results)
    
    # After all folds, calculate average metrics and find the best model
    avg_test_loss = sum(fold['test_loss'] for fold in all_fold_results) / len(all_fold_results)
    avg_test_accuracy = sum(fold['test_accuracy'] for fold in all_fold_results) / len(all_fold_results)
    
    print(f'Average Test Loss across all folds: {avg_test_loss}')
    print(f'Average Test Accuracy across all folds: {avg_test_accuracy}%')
    
    # Find the best model based on test accuracy
    best_fold = max(all_fold_results, key=lambda x: x['test_accuracy'])
    print(f'Best model is from Fold {best_fold["fold"]} with Test Accuracy: {best_fold["test_accuracy"]}%')
    
    # Load the best model
    best_model = CNet(num_classes=1 if regression else 12, dropout=dropout).to(device)
    best_model.load_state_dict(torch.load(os.path.join(checkpoint_dir, f'{title}_fold_{best_fold["fold"]}.pth')))
    
    # Log overall results to TensorBoard
    if tbwriter:
        tbwriter.add_scalar('Average Test Loss', avg_test_loss, 0)
        tbwriter.add_scalar('Average Test Accuracy', avg_test_accuracy, 0)
    
    return best_model, all_fold_results

# Usage in main.py or another script:
# best_model, fold_results = k_fold_cross_validation(k=5, batch_size=32, test_batch_size=32, num_epochs=40, learning_rate=0.001, device='cuda')
