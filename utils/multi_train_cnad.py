import time
import torch
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
import wandb

from .fold_evaluation import evaluate_fold, save_epoch
from .dis_recon_loss import cross_expert_loss


def train_cnad(fold, model, opt, train_loader, test_loader, epochs, optimizer, scheduler, criterion,
               expr_dir, print_freq, save_epoch_freq, loss_scaler, accum_iter, device='cpu'):
    """
    Executes the fixed-epoch training loop for the multi-modal network.
    """
    start = time.time()
    if epochs < 1:
        raise ValueError("Set --epoch_count to a positive number")

    for e in tqdm(range(1, epochs + 1), desc=f"Fold {fold} Training"):
        model.train()

        # Clean slate for gradient accumulation at the start of epoch
        optimizer.zero_grad()

        train_loss = 0.0
        train_correct_sum = 0.0
        train_simple_cnt = 0.0

        train_prob_all = []
        train_label_all = []

        for ii, item in enumerate(tqdm(train_loader, desc=f"Epoch {e}/{epochs}", leave=False)):

            # Data loading & device allocation
            mri_images = item['mri_x_lb'].to(device)
            pet_images = item['pet_x_lb'].to(device)
            atlases = item['atlas_x_lb'].to(device)
            labels = item['y_lb'].to(device)

            # Forward pass
            outputs, _, expert_outputs, shared_outputs, expert_inputs, recon_outputs, _ = model(mri_images, pet_images,
                                                                                                atlases)

            # Loss computation
            loss_cls = criterion(outputs, labels)
            loss_share, loss_distenglement, loss_recon = cross_expert_loss(
                shared_outputs, expert_outputs, recon_outputs, expert_inputs
            )

            loss = loss_cls + opt.lda_sh * loss_share + opt.lda_dis * loss_distenglement + opt.lda_rec * loss_recon
            loss = loss / accum_iter

            update_grad = ((ii + 1) % accum_iter == 0 or (ii + 1) == len(train_loader))

            loss_scaler(loss,
                optimizer,
                parameters=model.parameters(),
                update_grad=update_grad,)

            if update_grad:
                optimizer.zero_grad()
            train_loss += loss.item() * accum_iter  # Re-scale for accurate logging

            # Step-level WandB logging
            wandb.log({
                'lr': optimizer.param_groups[0]['lr'],
                'cls_loss': loss_cls.item(),
                'share_loss': loss_share.item(),
                'distenglement_loss': loss_distenglement.item(),
                'recon_loss': loss_recon.item(),
                'step_train_loss': loss.item() * accum_iter
            })

            # Metrics aggregation
            _, train_predicted = torch.max(outputs.data, 1)
            train_correct_sum += (labels.data == train_predicted).sum().item()
            train_simple_cnt += labels.size(0)

            outputs_softmax = outputs.softmax(dim=-1)
            train_prob_all.extend(outputs_softmax[:, 1].cpu().detach().numpy())
            train_label_all.extend(labels.cpu().numpy())  # [FIX] Converted to numpy to prevent memory leak

        if scheduler:
            scheduler.step()

        if e % print_freq == 0:
            train_acc = train_correct_sum / train_simple_cnt
            train_auc = roc_auc_score(train_label_all, train_prob_all) if len(set(train_label_all)) == 2 else float("nan")
            wandb.log({"epoch": e, "train_acc": train_acc, "train_auc": train_auc})
            print(f"Epoch {e}/{epochs} train loss {train_loss / len(train_loader):.3f} "
                  f"ACC {train_acc:.3f} AUC {train_auc:.3f}")

        if e == epochs or (save_epoch_freq > 0 and e % save_epoch_freq == 0):
            save_epoch(model, expr_dir, fold, e)

    test_acc, test_auc = evaluate_fold(model, test_loader, device, paired=True)
    wandb.log({"epoch": epochs, "test_acc": test_acc, "test_auc": test_auc})
    print(f"Fold {fold} final test ACC {test_acc:.3f} AUC {test_auc:.3f} ({time.time() - start:.1f}s)")
    return test_acc, test_auc
