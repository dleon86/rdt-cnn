import torch
import numpy as np


def regAcc(Y, Y_pred, correct, relative_threshold=0.2):  # 20% relative error threshold
    """
    Calculate accuracy for regression predictions using relative error
    Args:
        Y: Ground truth values
        Y_pred: Predicted values
        correct: Running count of correct predictions
        relative_threshold: Maximum allowed relative error (default 20%)
    """
    # Calculate relative error: |pred - true| / (|true| + epsilon)
    relative_error = torch.abs(Y_pred - Y) / (torch.abs(Y) + 1e-8)
    
    # Count predictions with relative error below threshold as correct
    correct += torch.sum(relative_error <= relative_threshold).item()
    
    return Y_pred, correct


def regAccBatch(Y, Y_pred, relative_threshold=0.2):
    """
    Calculate accuracy for a batch, returns accuracy percentage
    Args:
        Y: Ground truth values
        Y_pred: Predicted values
        relative_threshold: Maximum allowed relative error (default 20%)
    Returns:
        accuracy: Percentage of correct predictions
    """
    relative_error = torch.abs(Y_pred - Y) / (torch.abs(Y) + 1e-8)
    correct = torch.sum(relative_error <= relative_threshold).item()
    total = Y.size(0)
    return (correct / total) * 100


def print_accuracy_stats(Y, Y_pred):
    """
    Print detailed accuracy statistics at different thresholds
    """
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5]  # 10%, 20%, 30%, 40%, 50% relative error
    print("\nAccuracy at different relative error thresholds:")
    for threshold in thresholds:
        acc = regAccBatch(Y, Y_pred, threshold)
        print(f"Threshold {threshold*100}%: {acc:.2f}% accurate")
    
    # Print error statistics
    relative_error = torch.abs(Y_pred - Y) / (torch.abs(Y) + 1e-8)
    print("\nError Statistics:")
    print(f"Mean relative error: {torch.mean(relative_error)*100:.2f}%")
    print(f"Median relative error: {torch.median(relative_error)*100:.2f}%")
    print(f"Std relative error: {torch.std(relative_error)*100:.2f}%")

    # torch.abs(torch.diff(Y_true[1:-1]))
    #
    # (torch.mean(torch.abs(torch.diff(Y_true[1:-1]))),torch.std(torch.abs(torch.diff(Y_true[1:-1]))),torch.min(torch.abs(
    #     torch.diff(Y_true[1:-1]))),torch.max(torch.abs(torch.diff(Y_true[1:-1]))))
    # # >> output
    # # (tensor(0.2857, device='cuda:0', dtype=torch.float64),
    # #  tensor(0.2827, device='cuda:0', dtype=torch.float64),
    # #  tensor(0.0139, device='cuda:0', dtype=torch.float64),
    # #  tensor(0.7776, device='cuda:0', dtype=torch.float64))
