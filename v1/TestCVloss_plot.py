import matplotlib.pyplot as plt
import os
plt.ion()  # Turn on interactive mode

def TestCVloss_plot(accuracy_list, train_loss, cv_loss, title):
    """
    Plot and save training metrics
    Args:
        accuracy_list: List of accuracy values
        train_loss: List of training loss values
        cv_loss: List of cross-validation loss values
        title: Title for the plot
    """
    # Create figures directory if it doesn't exist
    figures_dir = './figures'
    os.makedirs(figures_dir, exist_ok=True)
    
    # Create new figure if it doesn't exist, otherwise clear and reuse
    try:
        fig = plt.figure(1)  # Use figure 1 consistently
        plt.clf()  # Clear the figure
    except:
        fig = plt.figure(1, figsize=(8, 12))  # Adjust size for 1 column, 2 rows
    
    # Ensure figure is visible
    plt.figure(1)  # Make this the active figure
    
    # Create subplots with 1 column and 2 rows
    ax1 = fig.add_subplot(211)  # 2 rows, 1 column, first subplot
    ax2 = fig.add_subplot(212)  # 2 rows, 1 column, second subplot
    
    # Plot data
    ax1.clear()  # Clear previous plots
    ax2.clear()
    
    ax1.plot(train_loss, 'b-', label='Training Loss')
    ax1.plot(cv_loss, 'r-', label='Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(accuracy_list, 'g-')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.grid(True)
    
    plt.suptitle(title)
    plt.tight_layout()
    
    # Save the figure
    save_path = os.path.join(figures_dir, f'{title}_training_progress.png')
    plt.savefig(save_path)
    
    # Force display update
    plt.show()
    plt.pause(0.1)  # Small pause to allow the plot to update

    return fig
