import time
import random
import torch
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
import wandb

from .fold_evaluation import evaluate_fold, save_epoch
from .dis_recon_loss import cross_expert_loss


def train_cnad(fold, model, train_loader_pet, train_loader_mri, test_loader, epochs,trainable_params,
               optimizer, scheduler, criterion, expr_dir, print_freq,
               save_epoch_freq, loss_scaler, accum_iter, device='cpu'):
    """
    Knowledge Distillation training loop alternating between paired (PET/MRI) and single (MRI) modalities.
    """
    start = time.time()
    if epochs < 1:
        raise ValueError("Set --epoch_count to a positive number")

    for e in tqdm(range(1, epochs + 1), desc=f"Fold {fold} Training"):
        model.train()
        distiller = model.module if isinstance(model, torch.nn.DataParallel) else model
        distiller.t_net.eval()

        # Clean slate for gradient accumulation
        optimizer.zero_grad()

        train_loss = 0.0
        train_correct_sum = 0.0
        train_simple_cnt = 0.0

        train_prob_all = []
        train_label_all = []

        # Initialize PET iterator
        pet_iterator = iter(train_loader_pet)

        for ii, item in enumerate(tqdm(train_loader_mri, desc=f"Epoch {e}/{epochs}", leave=False)):
            random_num = random.random()

            # Dictionary to accumulate logs for a single WandB step
            step_metrics = {}

            # [Branch 1] Single Modality (MRI)
            if random_num >= 0.5:
                images = item['x_lb'].to(device)
                atlases = item['atlas_x_lb'].to(device)
                labels = item['y_lb'].to(device)

                outputs, loss, loss_cls, loss_share, loss_distenglement, loss_recon = model(
                    images, None, atlases, labels, 'single'
                )

                step_metrics['train_loss_mri'] = loss.item()

            # [Branch 2] Paired Modality (PET & MRI) Distillation
            else:
                try:
                    pet_item = next(pet_iterator)
                except StopIteration:
                    pet_iterator = iter(train_loader_pet)
                    pet_item = next(pet_iterator)

                mri_images = pet_item['mri_x_lb'].to(device)
                pet_images = pet_item['pet_x_lb'].to(device)
                atlases = pet_item['atlas_x_lb'].to(device)
                labels = pet_item['y_lb'].to(device)

                outputs, loss, loss_cls, loss_share, loss_distenglement, loss_recon, \
                    loss_soft, loss_feat, loss_cross_t2s, loss_cross_s2t, loss_cross_s2s, loss_attn = model(
                    mri_images, pet_images, atlases, labels
                )

                step_metrics.update({
                    'train_loss_pet': loss.item(),
                    'soft_loss': loss_soft.item(),
                    'feat_distill_loss': loss_feat.item(),
                    'attn_distill_loss': loss_attn.item(),
                    'feat_cross_t2s_loss': loss_cross_t2s.item(),
                    'feat_cross_s2t_loss': loss_cross_s2t.item(),
                    'feat_cross_s2s_loss': loss_cross_s2s.item(),
                })

            # Common metrics for both branches
            step_metrics.update({
                'lr': optimizer.param_groups[0]['lr'],
                'cls_loss': loss_cls.item(),
                'share_loss': loss_share.item(),
                'distenglement_loss': loss_distenglement.item(),
                'recon_loss': loss_recon.item(),
            })

            #  Log all metrics together to keep WandB steps synchronized
            wandb.log(step_metrics)

            # Optimization step with accumulation
            loss = loss / accum_iter
            update_grad = ((ii + 1) % accum_iter == 0
                    or (ii + 1) == len(train_loader_mri))

            loss_scaler(
                loss,
                optimizer,
                parameters=trainable_params,
                update_grad=update_grad,)

            if update_grad:
                optimizer.zero_grad()

            train_loss += loss.item() * accum_iter  # Rescale for accurate tracking

            # Track training metrics
            _, train_predicted = torch.max(outputs.data, 1)
            train_correct_sum += (labels.data == train_predicted).sum().item()
            train_simple_cnt += labels.size(0)

            outputs_softmax = outputs.softmax(dim=-1)
            train_prob_all.extend(outputs_softmax[:, 1].cpu().detach().numpy())
            train_label_all.extend(labels.cpu().numpy())  # [FIX] Convert to numpy to prevent memory leak

        if scheduler:
            scheduler.step()

        if e % print_freq == 0:
            train_acc = train_correct_sum / train_simple_cnt
            train_auc = roc_auc_score(train_label_all, train_prob_all) if len(set(train_label_all)) == 2 else float("nan")
            wandb.log({"epoch": e, "train_acc": train_acc, "train_auc": train_auc})
            print(f"Epoch {e}/{epochs} train loss {train_loss / len(train_loader_mri):.3f} "
                  f"ACC {train_acc:.3f} AUC {train_auc:.3f}")

        if e == epochs or (save_epoch_freq > 0 and e % save_epoch_freq == 0):
            save_epoch(distiller.s_net, expr_dir, fold, e)

    test_acc, test_auc = evaluate_fold(distiller.s_net, test_loader, device)
    wandb.log({"epoch": epochs, "test_acc": test_acc, "test_auc": test_auc})
    print(f"Fold {fold} final test ACC {test_acc:.3f} AUC {test_auc:.3f} ({time.time() - start:.1f}s)")
    return test_acc, test_auc
