"""Notebook metrics; EM/CER/WER/F1 are fractions, not percentages."""
import json
from jiwer import cer, wer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from .data import normalize_text

def exact_match(truths, predictions):
    return sum((truth == prediction for truth, prediction in zip(truths, predictions))) / len(truths)

def calculate_metrics(task, truths, predictions):
    if not truths or len(truths) != len(predictions):
        raise ValueError('Nhãn và dự đoán không hợp lệ.')
    if task == 'ocr':
        normalized_truths = [normalize_text(text) for text in truths]
        normalized_predictions = [normalize_text(text) for text in predictions]
        return {'samples': len(truths), 'EM': exact_match(normalized_truths, normalized_predictions), 'CER': float(cer(normalized_truths, normalized_predictions)), 'WER': float(wer(normalized_truths, normalized_predictions)), 'raw_EM': exact_match(truths, predictions), 'raw_CER': float(cer(truths, predictions)), 'raw_WER': float(wer(truths, predictions))}
    report = classification_report(truths, predictions, labels=[0, 1], target_names=['Gach_Ten', 'Ten'], output_dict=True, zero_division=0)
    return {'samples': len(truths), 'accuracy': float(accuracy_score(truths, predictions)), 'precision_macro': float(report['macro avg']['precision']), 'recall_macro': float(report['macro avg']['recall']), 'F1_macro': float(report['macro avg']['f1-score']), 'precision_weighted': float(report['weighted avg']['precision']), 'recall_weighted': float(report['weighted avg']['recall']), 'F1_weighted': float(report['weighted avg']['f1-score']), 'confusion_matrix': confusion_matrix(truths, predictions, labels=[0, 1]).tolist(), 'classification_report': report}

def show_metrics(title, metrics, detailed=False):
    ocr_metrics = metrics['ocr']
    strike_metrics = metrics['strike']
    print(f'\n--- {title} ---')
    print(f"OCR: loss={ocr_metrics['loss']:.4f} | EM={ocr_metrics['EM']:.4f} | CER={ocr_metrics['CER']:.4f} | WER={ocr_metrics['WER']:.4f}")
    print(f"Strike: loss={strike_metrics['loss']:.4f} | Acc={strike_metrics['accuracy']:.4f} | P={strike_metrics['precision_macro']:.4f} | R={strike_metrics['recall_macro']:.4f} | F1={strike_metrics['F1_macro']:.4f}")
    if detailed:
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
