import os
import torch
import numpy as np
from tqdm import tqdm
from TestCVloss_plot import TestCVloss_plot
from regAccuracy import regAcc

def RDT_trainer(model, train_loader, val_loader, optimizer, criterion, lr_scheduler, tbwriter,
                train_loss, cv_loss, accuracy_list, num_epochs, batch_size, val_interval, 
                checkpoint_dir, title, device, grad_clip=1.0, th=1e-7, cont_train=False, reg=True):

    # Clear GPU cache at the start
    torch.cuda.empty_cache()  # Add this line here
    
    # set up counting variables that don't initialize if training is continuing
    if cont_train==False:
        # model = pind['model']
        # train_loader = pind['train_loader']
        # val_loader = pind['val_loader']
        # optimizer = pind['optimizer']
        # error = pind['error']
        # lr_scheduler = pind['lr_scheduler']
        # tbwriter = pind['tbwriter']
        # train_loss = pind['train_loss']
        # cv_loss = pind['cv_loss']
        # accuracy_list = pind['accuracy_list']
        # NUM_EPOCHS = pind['NUM_EPOCHS']
        # BATCH_SIZE = pind['BATCH_SIZE']
        # VAL_INTERVAL = pind['VAL_INTERVAL']
        # CHECKPOINT_DIR = pind['CHECKPOINT_DIR']
        # title = pind['title']
        # device = pind['device']

        # counters for averaging batch losses, among other things
        cont = total_steps = count1 = count3 = 0
        cv_loss_min = np.Inf  # Makes sure that we save the weights first time
        train_loss = []
        cv_loss = []
        accuracy_list = []

    # Training RDTNet!!
    print('Starting Training...')
    total_steps += 1
    cont += 1
    for epoch in tqdm(range(num_epochs), ascii=True):
        training_loss = cving_loss = correct_train = 0
        count2 = 0
        model.train()
        
        # Remove this lr_scheduler.step() from here
        # if epoch > 0:
        #     lr_scheduler.step()
        
        # Clear cache at start of epoch
        torch.cuda.empty_cache()  # Add this line here
        
        for X, Y in train_loader:
            X, Y = X.to(device), Y.to(device)   # adding 430 (itr2: additional 476) MB to cuda memory
            # break

            # calculate the loss
            # model.train()
            Y_pred = model(X)   # adding 1318 MB to mem
            if reg==False:
                loss = criterion(Y_pred, Y)   # version for class
            else:
                # Fix dimension mismatch - squeeze predictions to match target
                Y_pred = Y_pred.squeeze()  # Remove extra dimension
                Y_pred_class, correct_train = regAcc(Y, Y_pred, correct_train, th)
                loss = criterion(Y_pred, Y.float()) # version for regres

            # training_loss += loss   # .detach()  # for classification
            training_loss += loss.item()  # for regression
            current_loss = loss.item()  # Store current loss value

            # update the parameters
            # with torch.autograd.set_detect_anomaly(True):
            optimizer.zero_grad()  # adds to memory 262 Mb
            loss.backward()  # retain_graph=True)
            # loss.backward(retain_graph=False)   # adding 956 MB to mem

            # Add gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            
            optimizer.step()

            # Delete loss and clear cache after backward pass
            del loss  # Add this line here
            if total_steps % 50 == 0:  # Clear cache periodically
                torch.cuda.empty_cache()  # Add this line here
            
            count1 += 1
            count2 += 1

            # log the information and add to tensorboard
            if total_steps % 10 == 0:
                with torch.no_grad():
                    if reg == False:
                        preds = torch.argmax(Y_pred, dim=1)
                        accuracy = torch.sum(preds == Y)
                    else:
                        # Calculate relative accuracy with 20% threshold
                        relative_error = torch.abs(Y_pred - Y) / (torch.abs(Y) + 1e-8)
                        accuracy = torch.sum(relative_error <= 0.2)  # 20% error tolerance

                    # Ensure accuracy is properly calculated as percentage
                    batch_size = Y.size(0)
                    accuracy_pct = min((accuracy.item() / batch_size) * 100, 100.0)  # Cap at 100%

                    print('Epoch: {} \tStep: {} \tLoss: {:.5f} \tAcc: {:.2f} %'
                          .format(epoch + 1 + (cont - 1) * num_epochs, total_steps, current_loss,
                                  accuracy_pct))
                    tbwriter.add_scalar('loss', current_loss, total_steps)
                    tbwriter.add_scalar('accuracy', accuracy_pct / 100, total_steps)  # Store as decimal

            # print out gradient values and parameter average values
            if total_steps % 100 == 0:
                with torch.no_grad():
                    # print and save the grad of the parameters
                    # also print and save parameter values
                    print('*' * 50)
                    for name, parameter in model.named_parameters():
                        if parameter.grad is not None:
                            avg_grad = torch.mean(parameter.grad)
                            print('\t{} - grad_avg: {}'.format(name, avg_grad))
                            tbwriter.add_scalar('grad_avg/{}'.format(name), avg_grad.item(), total_steps)
                            tbwriter.add_histogram('grad/{}'.format(name),
                                                   parameter.grad.cpu().numpy(), total_steps)
                        if parameter.data is not None:
                            avg_weight = torch.mean(parameter.data)
                            print('\t{} - param_avg: {}'.format(name, avg_weight))
                            tbwriter.add_histogram('weight/{}'.format(name),
                                                   parameter.data.cpu().numpy(), total_steps)
                            tbwriter.add_scalar('weight_avg/{}'.format(name), avg_weight.item(), total_steps)

            # Add these near the start of the training loop
            torch.cuda.empty_cache()  # Clear GPU cache before training

            total_steps += 1
            # lr_scheduler.step()

        training_loss = training_loss / len(train_loader.sampler)
        train_loss.append(training_loss)

        # start validation!!
        if (epoch + 1) % val_interval == 0:
            print('Starting Cross Validation...')
            total_Vsteps = 1
            CVcorrect = count4 = 0
            total_val_samples = 0  # Add counter for total validation samples
            
            with torch.no_grad():
                model.eval()
                for Xv, Yv in val_loader:
                    count3 += 1
                    count4 += 1
                    Xv, Yv = Xv.to(device), Yv.to(device)
                    total_val_samples += Yv.size(0)  # Count total samples

                    # calculate the loss
                    Yv_pred = model(Xv)
                    if reg == False:  # for classification
                        CVloss = criterion(Yv_pred, Yv)
                        cving_loss += CVloss.item()
                        _, predicted = Yv_pred.max(1)
                        CVcorrect += predicted.eq(Yv).sum().item()
                    else:   # for regression
                        # Fix dimension mismatch
                        Yv_pred = Yv_pred.squeeze()  # Remove extra dimension
                        CVloss = criterion(Yv_pred, Yv.float())
                        cving_loss += CVloss.item()
                        # Calculate relative accuracy
                        relative_error = torch.abs(Yv_pred - Yv) / (torch.abs(Yv) + 1e-8)
                        CVcorrect += torch.sum(relative_error <= 0.2).item()  # 20% tolerance

                    # log the information and add to tensorboard
                    if total_Vsteps % 10 == 0:
                        current_accuracy = 100.0 * CVcorrect / total_val_samples
                        print('Epoch: {} \tCVStep: {} \tCVLoss: {:.4f} \tCVAcc: {:.2f} %'
                              .format(epoch + 1 + (cont - 1) * num_epochs, 
                                     total_Vsteps, 
                                     CVloss.item(),
                                     current_accuracy))
                        
                        if tbwriter:
                            tbwriter.add_scalar('CVloss', CVloss.item(), total_Vsteps)
                            tbwriter.add_scalar('CVaccuracy', current_accuracy, total_Vsteps)

                    total_Vsteps += 1

                # Final validation metrics
                cving_loss = cving_loss / len(val_loader)
                # Fix: Calculate accuracy percentage correctly
                final_accuracy = (CVcorrect / total_val_samples) * 100
                
                # Append metrics to lists
                cv_loss.append(cving_loss)
                accuracy_list.append(final_accuracy)
                
                # Update the plot
                TestCVloss_plot(accuracy_list, train_loss, cv_loss, title)
                
                print(f"Validation Loss: {cving_loss:.5f}")
                print(f"Validation Accuracy: {final_accuracy:.2f}%")

        # save checkpoints
        CHECKPOINT_DIR = checkpoint_dir
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f'{title}_states.pkl')
        checkpoint_path2 = os.path.join(CHECKPOINT_DIR, f'{title}_state.pkl')
        state = {
            'epoch': epoch + 1 + (cont - 1) * num_epochs,
            'total_steps': total_steps,
            'optimizer': optimizer.state_dict(),
            'model': model.state_dict(),
            # 'seed': seed,
        }
        if cving_loss <= cv_loss_min:
            print(f"Validation loss decreased({cv_loss_min: .6f} ==>{cving_loss: .6f}). Saving Model ...")
            torch.save(state, checkpoint_path)
            torch.save(model.state_dict(), checkpoint_path2)
            cv_loss_min = cving_loss

        # Update learning rate based on validation loss
        if isinstance(lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            lr_scheduler.step(cving_loss)
    return(model, train_loss, cv_loss, accuracy_list, Y, Y_pred, Yv, Yv_pred)

    # paramOutDict = {
    #     'model': model,
    #     'train_loss': train_loss,
    #     'cv_loss': cv_loss,
    #     'accuracy_list': accuracy_list,
    #     'Y': Y,
    #     'Y_pred': Y_pred,
    #     'Yv': Yv,
    #     'Yv_pred': Yv_pred,
    #     'cont': cont,
    #     'total_steps': total_steps,
    #     'count1': count1,
    #     'count3': count3,
    #     'cv_loss_min': cv_loss_min
    # }

