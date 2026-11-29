import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.preprocessing import label_binarize

def compute_sensitivity(y_true, y_pred, average=None, class_idx=None, zero_division=0, **kwargs):
    """
    Compute sensitivity/recall metric.
    
    If average is None and class_idx is provided, computes per-class sensitivity.
    Otherwise, computes overall sensitivity with specified averaging method.
    """
    cm = confusion_matrix(y_true, y_pred)
    
    if average is None and class_idx is not None:
        # Per-class sensitivity: TP / (TP + FN)
        
        # True Positives for this class
        TP = cm[class_idx, class_idx]
        
        # All actual positives for this class
        actual_positives = np.sum(cm[class_idx, :])
        
        # Calculate per-class sensitivity
        if actual_positives > 0:
            return 100.0 * TP / actual_positives
        else:
            return 0.0 if zero_division == 0 else 100.0
    else:
        # Calculate sensitivity for each class
        sensitivities = []
        class_weights = []
        
        n_classes = cm.shape[0]
        for i in range(n_classes):
            # True Positives for this class
            TP = cm[i, i]
            
            # False Negatives for this class
            FN = np.sum(cm[i, :]) - TP
            
            # Calculate sensitivity
            if TP + FN > 0:
                sensitivities.append(TP / (TP + FN))
            else:
                sensitivities.append(0.0 if zero_division == 0 else 1.0)
            
            # Store class weight for weighted average
            class_weights.append(np.sum(cm[i, :]))
        
        # Average the sensitivities according to the specified method
        if average == 'micro':
            # Micro-average: sum of all TP divided by sum of all (TP + FN)
            TP_sum = np.sum(np.diag(cm))
            actual_positives_sum = np.sum(cm)
            return 100.0 * TP_sum / actual_positives_sum if actual_positives_sum > 0 else 0.0
        elif average == 'macro':
            # Simple average across all classes
            return 100.0 * np.mean(sensitivities)
        elif average == 'weighted':
            # Weighted by class support
            return 100.0 * np.average(sensitivities, weights=class_weights)
        else:
            # Return all sensitivities
            return 100.0 * np.array(sensitivities)
        
def compute_recall(y_true, y_pred, average=None, class_idx=None, **kwargs):
    """
    Alias for sensitivity.
    """
    return compute_sensitivity(y_true, y_pred, average, class_idx, **kwargs)
    
def compute_specificity(y_true, y_pred, average=None, class_idx=None, zero_division=0, **kwargs):
    """
    Compute specificity metric.
    
    If average is None and class_idx is provided, computes per-class specificity.
    Otherwise, computes overall specificity with specified averaging method.
    """
    cm = confusion_matrix(y_true, y_pred)
    
    if average is None and class_idx is not None:
        # Per-class specificity: TN / (TN + FP)
        
        # True Negatives for this class: all correctly predicted non-class samples
        TN = np.sum(cm) - np.sum(cm[class_idx, :]) - np.sum(cm[:, class_idx]) + cm[class_idx, class_idx]
        
        # False Positives for this class: predicted as this class but actually not
        FP = np.sum(cm[:, class_idx]) - cm[class_idx, class_idx]
        
        # Calculate per-class specificity
        if TN + FP > 0:
            return 100.0 * TN / (TN + FP)
        else:
            return 0.0 if zero_division == 0 else 100.0
    else:
        # Calculate specificity for each class
        specificities = []
        class_weights = []
        
        n_classes = cm.shape[0]
        for i in range(n_classes):
            # True Negatives for this class
            TN = np.sum(cm) - np.sum(cm[i, :]) - np.sum(cm[:, i]) + cm[i, i]
            
            # False Positives for this class
            FP = np.sum(cm[:, i]) - cm[i, i]
            
            # Calculate specificity
            if TN + FP > 0:
                specificities.append(TN / (TN + FP))
            else:
                specificities.append(0.0 if zero_division == 0 else 1.0)
            
            # Store class weight for weighted average
            class_weights.append(np.sum(cm[:, i]))
        
        # Average the specificities according to the specified method
        if average == 'micro':
            # For micro-average, we compute from the confusion matrix directly
            TN = np.sum(np.diag(cm))  # Sum of TP for all classes is TN for the rest
            FP = np.sum(cm) - TN
            return 100.0 * TN / (TN + FP) if TN + FP > 0 else 0.0
        elif average == 'macro':
            # Simple average across all classes
            return 100.0 * np.mean(specificities)
        elif average == 'weighted':
            # Weighted by class support
            return 100.0 * np.average(specificities, weights=class_weights)
        else:
            # Return all specificities
            return 100.0 * np.array(specificities)
            
def compute_precision(y_true, y_pred, average=None, class_idx=None, zero_division=0, **kwargs):
    """
    Compute precision metric.
    
    If average is None and class_idx is provided, computes per-class precision.
    Otherwise, computes overall precision with specified averaging method.
    """
    cm = confusion_matrix(y_true, y_pred)
    
    if average is None and class_idx is not None:
        # Per-class precision: TP / (TP + FP)
        
        # True Positives for this class
        TP = cm[class_idx, class_idx]
        
        # All predicted positives for this class
        predicted_positives = np.sum(cm[:, class_idx])
        
        # Calculate per-class precision
        if predicted_positives > 0:
            return 100.0 * TP / predicted_positives
        else:
            return 0.0 if zero_division == 0 else 100.0
    else:
        # Calculate precision for each class
        precisions = []
        class_weights = []
        
        n_classes = cm.shape[0]
        for i in range(n_classes):
            # True Positives for this class
            TP = cm[i, i]
            
            # False Positives for this class
            FP = np.sum(cm[:, i]) - TP
            
            # Calculate precision
            if TP + FP > 0:
                precisions.append(TP / (TP + FP))
            else:
                precisions.append(0.0 if zero_division == 0 else 1.0)
            
            # Store class weight for weighted average
            class_weights.append(np.sum(cm[:, i]))
        
        # Average the precisions according to the specified method
        if average == 'micro':
            # Micro-average: sum of all TP divided by sum of all (TP + FP)
            TP_sum = np.sum(np.diag(cm))
            predicted_positives_sum = np.sum(cm)
            return 100.0 * TP_sum / predicted_positives_sum if predicted_positives_sum > 0 else 0.0
        elif average == 'macro':
            # Simple average across all classes
            return 100.0 * np.mean(precisions)
        elif average == 'weighted':
            # Weighted by class support
            return 100.0 * np.average(precisions, weights=class_weights)
        else:
            # Return all precisions
            return 100.0 * np.array(precisions)
        
def compute_f1_score(y_true, y_pred, average=None, class_idx=None, zero_division=0, **kwargs):
    """
    Compute F1 score metric.
    
    If average is None and class_idx is provided, computes per-class F1 score.
    Otherwise, computes overall F1 score with specified averaging method.
    """
    cm = confusion_matrix(y_true, y_pred)
    
    if average is None and class_idx is not None:
        # Per-class F1 score: 2 * precision * recall / (precision + recall)
        
        # True Positives for this class
        TP = cm[class_idx, class_idx]
        
        # False Positives for this class
        FP = np.sum(cm[:, class_idx]) - TP
        
        # False Negatives for this class
        FN = np.sum(cm[class_idx, :]) - TP
        
        # Calculate precision and recall
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0 if zero_division == 0 else 1.0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0 if zero_division == 0 else 1.0
        
        # Calculate F1 score
        if precision + recall > 0:
            return 100.0 * 2 * precision * recall / (precision + recall)
        else:
            return 0.0 if zero_division == 0 else 100.0
    else:
        # Calculate F1 score for each class
        f1_scores = []
        class_weights = []
        
        n_classes = cm.shape[0]
        for i in range(n_classes):
            # True Positives for this class
            TP = cm[i, i]
            
            # False Positives for this class
            FP = np.sum(cm[:, i]) - TP
            
            # False Negatives for this class
            FN = np.sum(cm[i, :]) - TP
            
            # Calculate precision and recall
            precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0 if zero_division == 0 else 1.0
            recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0 if zero_division == 0 else 1.0
            
            # Calculate F1 score
            if precision + recall > 0:
                f1_scores.append(2 * precision * recall / (precision + recall))
            else:
                f1_scores.append(0.0 if zero_division == 0 else 1.0)
            
            # Store class weight for weighted average
            class_weights.append(np.sum(cm[i, :]))
        
        # Average the F1 scores according to the specified method
        if average == 'micro':
            # For micro-average F1, calculate from micro precision and recall
            TP_sum = np.sum(np.diag(cm))
            FP_sum = np.sum(cm) - TP_sum
            FN_sum = FP_sum  # In a confusion matrix, total FP = total FN
            
            micro_precision = TP_sum / (TP_sum + FP_sum) if (TP_sum + FP_sum) > 0 else 0.0
            micro_recall = TP_sum / (TP_sum + FN_sum) if (TP_sum + FN_sum) > 0 else 0.0
            
            if micro_precision + micro_recall > 0:
                return 100.0 * 2 * micro_precision * micro_recall / (micro_precision + micro_recall)
            else:
                return 0.0
        elif average == 'macro':
            # Simple average across all classes
            return 100.0 * np.mean(f1_scores)
        elif average == 'weighted':
            # Weighted by class support
            return 100.0 * np.average(f1_scores, weights=class_weights)
        else:
            # Return all F1 scores
            return 100.0 * np.array(f1_scores)
        
def compute_auc(y_true, y_pred=None, y_prob=None, average=None, class_idx=None, **kwargs):
    """
    Compute AUC (Area Under the ROC Curve) metric.
    
    If average is None and class_idx is provided, computes per-class AUC.
    Otherwise, computes overall AUC with specified averaging method.
    
    Requires y_prob (predicted probabilities) to be provided.
    """
    if y_prob is None:
        return 0.0  # Cannot compute AUC without probabilities
        
    # Get unique classes
    unique_classes = np.unique(np.concatenate([y_true, y_pred if y_pred is not None else []]))
    n_classes = len(unique_classes)
    
    # Binarize labels for multi-class AUC calculation
    y_true_bin = label_binarize(y_true, classes=range(n_classes))
    
    if average is None and class_idx is not None:
        # Per-class AUC
        if 0 <= class_idx < n_classes and class_idx < y_prob.shape[1]:
            try:
                # Try to compute AUC for the specific class
                class_auc = roc_auc_score(
                    y_true_bin[:, class_idx], 
                    y_prob[:, class_idx]
                )
                return 100.0 * class_auc
            except ValueError:
                # Handle case where there's only one class in the data
                return 0.0
        else:
            return 0.0  # Invalid class index
    else:
        try:
            # Overall AUC with specified averaging
            if average == 'micro':
                # Compute micro-average AUC
                return 100.0 * roc_auc_score(
                    y_true_bin.ravel(), 
                    y_prob.reshape(-1), 
                    average='micro'
                )
            elif average in ['macro', 'weighted']:
                # Compute macro/weighted average AUC
                return 100.0 * roc_auc_score(
                    y_true_bin, 
                    y_prob, 
                    average=average,
                    multi_class='ovr'
                )
            else:
                # Default to macro
                return 100.0 * roc_auc_score(
                    y_true_bin, 
                    y_prob, 
                    average='macro',
                    multi_class='ovr'
                )
        except ValueError:
            # Handle various error cases (e.g., only one class present)
            return 0.0 