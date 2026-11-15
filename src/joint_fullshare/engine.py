"""Train/eval loops extracted from the Kaggle notebook.

One epoch covers Strike train once, paired with the same number of OCR batches.
The OCR iterator continues across epochs; train_seen is not full-train evaluation.
"""
import torch
import torch.nn as nn
from tqdm.auto import tqdm
from .metrics import calculate_metrics

def repeat_loader(loader):
    while True:
        yield from loader

class JointEngine:

    def __init__(self, model, codec, train_loaders, eval_loaders, device, settings):
        self.model = model
        self.codec = codec
        self.train_loaders = train_loaders
        self.eval_loaders = eval_loaders
        self.device = device
        self.settings = settings
        self.strike_criterion = nn.CrossEntropyLoss()
        self.optimizer = None
        self.ocr_batches = repeat_loader(train_loaders['ocr']) if train_loaders else None

    @torch.no_grad()
    def evaluate_task(self, task, loader, description):
        self.model.eval()
        truths = []
        predictions = []
        loss_sum = 0.0
        sample_count = 0
        for images, targets in tqdm(loader, desc=description, leave=False):
            images = images.to(self.device, non_blocking=True)
            batch_size = images.size(0)
            if task == 'ocr':
                texts = list(targets)
                ocr_logits, _ = self.model(images)
                loss = self.codec.calculate_ctc_loss(ocr_logits, texts)
                truths.extend(texts)
                predictions.extend(self.codec.decode_ocr(ocr_logits))
            else:
                batch_labels = targets.to(self.device, dtype=torch.long, non_blocking=True)
                _, strike_logits = self.model(images, return_ocr=False)
                assert strike_logits.shape == (batch_size, 2)
                assert batch_labels.shape == (batch_size,)
                loss = self.strike_criterion(strike_logits, batch_labels)
                truths.extend(batch_labels.cpu().tolist())
                predictions.extend(strike_logits.argmax(dim=1).cpu().tolist())
            if not torch.isfinite(loss):
                raise RuntimeError(f'Loss không hữu hạn trong {description}')
            loss_sum += loss.item() * batch_size
            sample_count += batch_size
        metrics = calculate_metrics(task, truths, predictions)
        metrics['loss'] = loss_sum / sample_count
        return metrics

    def evaluate_split(self, split, description):
        return {task: self.evaluate_task(task, self.eval_loaders[task][split], f'{description} / {task}') for task in ('ocr', 'strike')}

    def train_one_epoch(self, epoch):
        self.model.train()
        if not self.model.ocr.training:
            raise RuntimeError('OCR vẫn ở eval trong lúc joint train.')
        ocr_truths = []
        ocr_predictions = []
        strike_truths = []
        strike_predictions = []
        ctc_loss_sum = 0.0
        ce_loss_sum = 0.0
        joint_loss_sum = 0.0
        ocr_count = 0
        strike_count = 0
        step_count = 0
        pbar = tqdm(self.train_loaders['strike'], desc=f'Joint epoch {epoch}/{self.settings.epochs}')
        for strike_images, strike_labels in pbar:
            ocr_images, ocr_texts = next(self.ocr_batches)
            ocr_texts = list(ocr_texts)
            n_ocr = ocr_images.size(0)
            n_strike = strike_images.size(0)
            images = torch.cat([ocr_images, strike_images], dim=0).to(self.device, non_blocking=True)
            strike_labels = strike_labels.to(self.device, dtype=torch.long, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            all_ocr_logits, all_strike_logits = self.model(images)
            ocr_logits = all_ocr_logits[:n_ocr]
            strike_logits = all_strike_logits[n_ocr:]
            assert strike_logits.shape == (n_strike, 2)
            assert strike_labels.shape == (n_strike,)
            loss_ctc = self.codec.calculate_ctc_loss(ocr_logits, ocr_texts)
            loss_ce = self.strike_criterion(strike_logits, strike_labels)
            loss = loss_ctc + self.settings.lambda_strike * loss_ce
            if not torch.isfinite(loss):
                raise RuntimeError(f'Loss không hữu hạn: CTC={loss_ctc.item()}, CE={loss_ce.item()}')
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.settings.max_grad_norm, error_if_nonfinite=True)
            self.optimizer.step()
            ctc_loss_sum += loss_ctc.item() * n_ocr
            ce_loss_sum += loss_ce.item() * n_strike
            joint_loss_sum += loss.item()
            ocr_count += n_ocr
            strike_count += n_strike
            step_count += 1
            ocr_truths.extend(ocr_texts)
            ocr_predictions.extend(self.codec.decode_ocr(ocr_logits))
            strike_truths.extend(strike_labels.detach().cpu().tolist())
            strike_predictions.extend(strike_logits.detach().argmax(dim=1).cpu().tolist())
            pbar.set_postfix(CTC=f'{ctc_loss_sum / ocr_count:.4f}', CE=f'{ce_loss_sum / strike_count:.4f}', joint=f'{joint_loss_sum / step_count:.4f}')
        ocr_metrics = calculate_metrics('ocr', ocr_truths, ocr_predictions)
        ocr_metrics['loss'] = ctc_loss_sum / ocr_count
        strike_metrics = calculate_metrics('strike', strike_truths, strike_predictions)
        strike_metrics['loss'] = ce_loss_sum / strike_count
        return {'ocr': ocr_metrics, 'strike': strike_metrics, 'joint_loss': joint_loss_sum / step_count}
