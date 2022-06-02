# compute test accuracy
import torch

def TestAcc(model, test_loader, error,
            device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')):

    test_correct = testing_loss = 0

    n_test = len(test_loader.sampler.indices)

    with torch.no_grad():
        model.eval()
        for Xt, Yt in test_loader:
            Yt_pred = model(Xt.to(device))
            loss =  error(Yt_pred, Yt.to(device))
            testing_loss += loss.item()
            test_correct += (torch.argmax(Yt_pred.cpu(), dim=1) == Yt).sum()

    test_accuracy = test_correct/n_test*100

    print(f'Test set accuracy : {test_accuracy}')
    return test_accuracy
