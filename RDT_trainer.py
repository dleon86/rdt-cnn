import os
import torch
import numpy as np
from tqdm import tqdm

def RDT_trainer(model, train_loader, val_loader,
                optimizer, error, lr_scheduler, tbwriter,
                train_loss, cv_loss, accuracy_list,
                NUM_EPOCHS, BATCH_SIZE, VAL_INTERVAL, CHECKPOINT_DIR,
                title, device, cont_train=False):
    # set up counting variables that don't initialize if training is continuing
    if cont_train==False:
        cont = total_steps = count1 = count3 = 0  # counters for averaging batch losses
        cv_loss_min = np.Inf  # Makes sure that we save the weights first time

    # Training RDTNet!!
    print('Starting Training...')
    total_steps += 1
    cont += 1
    for epoch in tqdm(range(NUM_EPOCHS), ascii=True):
        print('space')
        training_loss = cving_loss = 0
        count2 = 0
        model.train()
        if epoch > 0:
            lr_scheduler.step()
        for X, Y in train_loader:
            X, Y = X.to(device), Y.to(device)
            # break

            # calculate the loss
            # model.train()
            Y_pred = model(X)
            # loss = F.cross_entropy(output, classes)
            # loss = error(torch.argmax(Y_pred, dim=1).float(), Y.float())
            loss = error(Y_pred, Y)
            training_loss += loss.item()  # *Y.size(0)

            # update the parameters
            # with torch.autograd.set_detect_anomaly(True):
            optimizer.zero_grad()
            loss.backward()  # retain_graph=True)

            # update weights
            optimizer.step()

            count1 += 1
            count2 += 1

            # log the information and add to tensorboard
            if total_steps % 10 == 0:
                with torch.no_grad():
                    _, preds = torch.max(Y_pred, 1)

                    # print('Ground truth', Y[0:24].cpu().detach(), '\nprediction : ',preds[0:24].cpu().detach())
                    accuracy = torch.sum(preds == Y)

                    print('Epoch: {} \tStep: {} \tLoss: {:.5f} \tAcc: {}'
                          .format(epoch + 1 + (cont - 1) * NUM_EPOCHS, total_steps, loss.item(),
                                  accuracy.item() / BATCH_SIZE))  # epoch+1
                    tbwriter.add_scalar('loss', loss.item(), total_steps)
                    tbwriter.add_scalar('accuracy', accuracy.item(), total_steps)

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

            total_steps += 1
            # lr_scheduler.step()

        training_loss = training_loss / len(train_loader.sampler)
        train_loss.append(training_loss)

        # start validation!!
        if (epoch + 1) % VAL_INTERVAL == 0:
            print('Starting Cross Validation...')
            total_Vsteps = 1
            CVcorrect = tot = count4 = 0
            with torch.no_grad():
                model.eval()
                for Xv, Yv in val_loader:
                    count3 += 1
                    count4 += 1
                    Xv, Yv = Xv.to(device), Yv.to(device)

                    # calculate the loss
                    Yv_pred = model(Xv)
                    CVloss = error(Yv_pred, Yv)
                    cving_loss += CVloss.item()

                    # Compute accuracy
                    for j, i in enumerate(Yv_pred):
                        if torch.argmax(i) == Yv[j]:
                            CVcorrect += 1

                        tot += 1

                    accuracy_list.append(round(100 * CVcorrect / tot, 1))

                    # log the information and add to tensorboard
                    if total_Vsteps % 10 == 0:
                        with torch.no_grad():
                            _, CVpreds = torch.max(Yv_pred, 1)
                            CVaccuracy = torch.sum(CVpreds == Yv)

                            print('Epoch: {} \tCVStep: {} \tCVLoss: {:.4f} \tCVAcc: {}'
                                  .format(epoch + 1 + (cont - 1) * NUM_EPOCHS, total_Vsteps, CVloss.item(),
                                          CVaccuracy.item() / BATCH_SIZE))  # epoch+1
                            tbwriter.add_scalar('CVloss', CVloss.item(), total_Vsteps)
                            tbwriter.add_scalar('CVaccuracy', CVaccuracy.item(), total_Vsteps)

                    total_Vsteps += 1

            ####
            cving_loss = cving_loss / len(val_loader.sampler)
            cv_loss.append(cving_loss)

            print(f"Validation Loss: {cving_loss: .5f}")
            print(f"Validation Accuracy: {CVcorrect / tot * 100: .3f} %")  # epoch

        # save checkpoints
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f'{title}_states.pkl')
        checkpoint_path2 = os.path.join(CHECKPOINT_DIR, f'{title}_state.pkl')
        state = {
            'epoch': epoch + 1 + (cont - 1) * NUM_EPOCHS,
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

    return model, train_loss, cv_loss, accuracy_list
