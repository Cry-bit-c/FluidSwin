import logging
import numpy as np
from sklearn.metrics import classification_report
from plot import Plotter
from pathlib import Path
from calculate import (
    compute_sensitivity, compute_recall, compute_specificity, 
    compute_precision, compute_f1_score, compute_auc
)

class Evaluator:
    """
    Handles detailed evaluation of model predictions and visualization.
    """
    
    def __init__(self, writer=None, save_dir=None):
        """
        Initialize the Evaluator.
        
        Args:
            writer: TensorBoard writer for logging metrics and images
            save_dir: Directory to save evaluation outputs
        """
        self.writer = writer
        self.save_dir = Path(save_dir) if save_dir else None
        
        # Initialize history records in a structured format
        # Format: {'Train': [], 'Val': [], 'Test': []} where each list contains dicts with 'epoch' and 'metrics'
        self.history = {
            'Train': [],  # Each element will be {'epoch': epoch_num, 'metrics': {metric_name: value}}
            'Val': [],
            'Test': []
        }
        
        # Create save directory if specified
        if self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize plotter for visualization
        self.plotter = Plotter()
        
    def compute_target_metrics(self, metrics_dict, target_metrics, average='macro', classes=None, zero_division=0):
        """
        Compute target metrics based on the prediction results.
        
        Args:
            metrics_dict: Dictionary containing 'labels', 'predictions', and optionally 'probabilities'
            target_metrics: List of metrics to compute, e.g., ['accuracy', 'sensitivity', 'f1_score']
            average: How to average the per-class metrics
                    - 'macro': Simple average across all classes
                    - 'weighted': Weighted by class support
                    - 'micro': Aggregate TP, FP, TN, FN of all classes
                    - None: Return per-class metrics
            classes: List of class names (used for naming in per-class results)
            zero_division: Value to return when division by zero occurs
            
        Returns:
            Dictionary containing computed metrics
        """
        # Extract required data
        y_true = metrics_dict['labels']
        y_pred = metrics_dict['predictions']
        y_prob = metrics_dict.get('probabilities', None)
        
        # Prepare result dictionary
        results = {}
        
        # Get unique classes from data
        unique_classes = np.unique(np.concatenate([y_true, y_pred]))
        n_classes = len(unique_classes)
        
        # Use provided class names or create defaults
        if classes is None:
            class_names = [f"Class {i}" for i in range(n_classes)]
        else:
            # Ensure classes has at least as many elements as unique_classes
            if len(classes) < n_classes:
                class_names = classes + [f"Class {i}" for i in range(len(classes), n_classes)]
            else:
                class_names = classes
                
        # Record the class mapping for return
        class_mapping = {i: class_names[i] if i < len(class_names) else f"Class {i}" 
                         for i in unique_classes}
                
        # Map metric names to calculation functions imported from calculate.py
        metric_functions = {
            'sensitivity': compute_sensitivity,
            'recall': compute_recall,  # Alias for sensitivity
            'specificity': compute_specificity,
            'precision': compute_precision,
            'f1_score': compute_f1_score,
            'auc': compute_auc
        }
        
        # Compute each requested metric
        if average is None:
            # Per-class mode: Return metrics for each class
            for class_idx in unique_classes:
                class_name = class_mapping[class_idx]
                results[class_name] = {}
                
                for metric in target_metrics:
                    if metric in metric_functions:
                        # Skip AUC if probabilities not provided
                        if metric == 'auc' and y_prob is None:
                            continue
                            
                        # Call the appropriate metric function with class_idx
                        metric_value = metric_functions[metric](
                            y_true=y_true,
                            y_pred=y_pred,
                            y_prob=y_prob if metric == 'auc' else None,
                            average=None,
                            class_idx=class_idx,
                            zero_division=zero_division
                        )
                        
                        # Store the result
                        results[class_name][metric] = metric_value
        else:
            # Aggregated mode: Return overall metrics
            for metric in target_metrics:
                if metric in metric_functions:
                    # Skip AUC if probabilities not provided
                    if metric == 'auc' and y_prob is None:
                        continue
                        
                    # Call the appropriate metric function
                    metric_value = metric_functions[metric](
                        y_true=y_true,
                        y_pred=y_pred,
                        y_prob=y_prob if metric == 'auc' else None,
                        average=average,
                        zero_division=zero_division
                    )
                    
                    # Store the result
                    results[metric] = metric_value
                    
        return results
        
    def render_target_plots(self, metrics_dict, target_plots, epoch, tag, classes=None):
        """
        Render specified plots based on the current evaluation metrics.
        This handles plots like confusion matrix and ROC curves that show
        performance for a single evaluation.
        
        Args:
            metrics_dict: Dictionary containing 'labels', 'predictions', and optionally 'probabilities'
            target_plots: List of plots to render (e.g., ['confusion_matrix', 'roc_curve'])
            epoch: Current epoch number
            tag: Tag for the evaluation (Train/Val/Test)
            classes: List of class names
            
        Returns:
            Dictionary of rendered figures/plots
        """
        # Skip if no writer available or no plots requested
        if not self.writer or not target_plots:
            return {}
            
        # Extract data from metrics_dict
        true_labels = metrics_dict['labels']
        predictions = metrics_dict['predictions']
        probabilities = metrics_dict.get('probabilities', None)
        
        # Common parameters for all rendering functions
        render_params = {
            'true_labels': true_labels,
            'predictions': predictions,
            'writer': self.writer,
            'epoch': epoch,
            'tag': tag,
            'classes': classes
        }
        
        # Add probabilities if available
        if probabilities is not None:
            render_params['probabilities'] = probabilities
        
        # Define plot rendering functions
        plot_renderers = {
            'confusion_matrix': self.plotter.render_confusion_matrix,
            'confusion_matrix_counts': self.plotter.render_confusion_matrix_counts,
            'roc_curve': self.plotter.render_roc_curve if probabilities is not None else None
        }
        
        # Store rendered plots
        rendered_plots = {}
        
        # Render each requested plot
        for plot_name in target_plots:
            renderer = plot_renderers.get(plot_name)
            if renderer:
                # Prepare parameters for this specific renderer
                # For ROC curve we need probabilities, for others we don't
                if plot_name == 'roc_curve':
                    params = render_params
                else:
                    # Remove probabilities for functions that don't need it
                    params = {k: v for k, v in render_params.items() if k != 'probabilities'}
                
                # Call the renderer with appropriate parameters
                rendered_fig = renderer(**params)
                if rendered_fig is not None:
                    rendered_plots[plot_name] = rendered_fig
        
        return rendered_plots
        
    def render_learning_curves(self, target_metrics=None, source_tags=None, epoch=None):
        """
        Render learning curves for specified metrics across training history.
        
        Args:
            target_metrics: List of specific metrics to plot
            source_tags: List of tags to use as data sources (e.g., ['Train', 'Val'])
                         Defaults to ['Train', 'Val'] if not specified
            epoch: Current epoch number (for TensorBoard logging)
            
        Returns:
            Dictionary of rendered learning curve figures
        """
        # Skip if no writer available or no metrics specified
        if not self.writer or not target_metrics:
            return {}
        
        # Default to Train and Val if not specified
        if source_tags is None or len(source_tags) < 2:
            source_tags = ['Train', 'Val']
        
        # Need at least two tags to compare
        if len(source_tags) < 2:
            return {}
        
        # Check if we have history data for all required tags
        for tag in source_tags:
            if tag not in self.history or len(self.history[tag]) < 2:
                return {}
        
        rendered_figures = {}
        
        # For each requested metric, try to render a learning curve
        for metric in target_metrics:
            # Collect data for each tag
            tag_data = {}
            for tag in source_tags:
                # Extract epochs and values for this metric from tag's history
                entries = [(entry['epoch'], entry['metrics'].get(metric)) 
                           for entry in self.history[tag] 
                           if metric in entry['metrics']]
                
                # Skip if not enough data points
                if len(entries) < 2:
                    break
                
                # Sort by epoch
                entries.sort(key=lambda x: x[0])
                
                # Extract epochs and values separately
                epochs = [e[0] for e in entries]
                values = [e[1] for e in entries]
                
                tag_data[tag] = (epochs, values)
            
            # Skip this metric if any tag is missing sufficient data
            if len(tag_data) != len(source_tags):
                continue
            
            # Prepare data for plot_learning_curve (epochs and values for each tag)
            tag_epochs = [tag_data[tag][0] for tag in source_tags]
            tag_values = [tag_data[tag][1] for tag in source_tags]
            
            # Plot the learning curve with separate data for each tag
            curve_fig = self.plotter.plot_learning_curve(
                tag_epochs=tag_epochs,
                tag_values=tag_values,
                metric_name=metric,
                labels=source_tags
            )
            
            # Log to TensorBoard
            if self.writer and epoch is not None:
                curve_tensor = self.plotter.figure_to_tensor(curve_fig)
                self.writer.add_image(f'learning_curves/{metric}', curve_tensor, epoch)
            
            # Store in result dictionary
            rendered_figures[f"learning_curve_{metric}"] = curve_fig
        
        return rendered_figures
        
    def evaluate(self, metrics_dict, epoch, tag, target_metrics=None, averaging_method='micro', 
             classes=None, target_learning_curve=None, target_plots=None, final_eval=False,
             learning_curve_tags=None):
        """
        Evaluate model predictions, compute metrics, and generate visualizations.
        
        Args:
            metrics_dict: Dictionary containing 'labels', 'predictions', and optionally 'probabilities'
            epoch: Current epoch number
            tag: Tag for the evaluation (Train/Val/Test)
            target_metrics: List of metrics to compute and log to TensorBoard
            averaging_method: Method for averaging metrics ('macro', 'micro', 'weighted')
            classes: List of class names
            target_learning_curve: List of metrics to track for history (for later learning curve plotting)
            target_plots: List of evaluation plots to render (e.g., ['confusion_matrix', 'roc_curve'])
            final_eval: Whether this is the final evaluation (for detailed logging)
            learning_curve_tags: NOT USED anymore, kept for backwards compatibility
            
        Returns:
            Updated metrics dictionary with computed metrics and rendered plots
        """
        # Set defaults for target_metrics if none provided
        if target_metrics is None:
            target_metrics = ['accuracy']
        
        # Create special metrics dict for all metrics we want to track
        # This includes metrics directly provided in metrics_dict like 'loss'
        tracked_metrics = {}
        
        # Add direct metrics that don't need to be computed (like loss and accuracy)
        direct_metrics = ['loss', 'accuracy']
        for metric in direct_metrics:
            if metric in metrics_dict:
                tracked_metrics[metric] = metrics_dict[metric]
        
        # Step 1: Calculate metrics using compute_target_metrics
        # First, compute global metrics with specified averaging method
        global_metrics = self.compute_target_metrics(
            metrics_dict=metrics_dict,
            target_metrics=[m for m in target_metrics if m not in direct_metrics],  # Exclude direct metrics
            average=averaging_method,
            classes=classes
        )
        
        # Add computed metrics to tracked_metrics
        tracked_metrics.update(global_metrics)
        
        # Next, compute per-class metrics if classes are provided
        per_class_metrics = None
        if classes:
            per_class_metrics = self.compute_target_metrics(
                metrics_dict=metrics_dict,
                target_metrics=[m for m in target_metrics if m not in direct_metrics],  # Exclude direct metrics
                average=None,  # None means per-class metrics
                classes=classes
            )
        
        # Step 2: Store computed metrics in the metrics_dict
        for metric_name, value in global_metrics.items():
            metrics_dict[f'{metric_name}_{averaging_method}'] = value
        
        # Also add direct metrics with averaging method suffix for consistency
        for metric_name in direct_metrics:
            if metric_name in tracked_metrics:
                metrics_dict[f'{metric_name}_{averaging_method}'] = tracked_metrics[metric_name]
        
        if per_class_metrics:
            metrics_dict['per_class'] = per_class_metrics
        
        # Step 3: Record metrics to TensorBoard
        if self.writer:
            # Log direct metrics first
            for metric_name in direct_metrics:
                if metric_name in tracked_metrics:
                    self.writer.add_scalar(f'{tag}/{metric_name}', tracked_metrics[metric_name], epoch)
            
            # Log computed global metrics
            for metric_name, value in global_metrics.items():
                self.writer.add_scalar(f'{tag}/{metric_name}_{averaging_method}', value, epoch)
            
            # Log per-class metrics if available
            if per_class_metrics:
                for class_name, class_metrics in per_class_metrics.items():
                    for metric_name, value in class_metrics.items():
                        self.writer.add_scalar(f'{tag}/{class_name}/{metric_name}', value, epoch)
        
        # Step 4: Track metrics for learning curves if requested
        if target_learning_curve:
            # Ensure tag exists in history dictionary
            if tag not in self.history:
                self.history[tag] = []
                
            # Check if we already have an entry for this epoch
            epoch_entry = next((item for item in self.history[tag] if item['epoch'] == epoch), None)
            
            if epoch_entry is None:
                # Create new entry with empty metrics
                epoch_entry = {
                    'epoch': epoch,
                    'metrics': {}
                }
                self.history[tag].append(epoch_entry)
                
                # Sort history by epoch to ensure proper order
                self.history[tag] = sorted(self.history[tag], key=lambda x: x['epoch'])
            
            # Collect and update metrics directly in the epoch entry
            for metric in target_learning_curve:
                # First check if it's a direct metric
                if metric in direct_metrics and metric in tracked_metrics:
                    epoch_entry['metrics'][metric] = tracked_metrics[metric]
                # Then check if it's a computed metric
                elif metric in global_metrics:
                    epoch_entry['metrics'][metric] = global_metrics[metric]
                # Finally check if it's in metrics_dict with averaging method
                elif f'{metric}_{averaging_method}' in metrics_dict:
                    epoch_entry['metrics'][metric] = metrics_dict[f'{metric}_{averaging_method}']
                # If it's just in metrics_dict directly
                elif metric in metrics_dict:
                    epoch_entry['metrics'][metric] = metrics_dict[metric]
        
        # Step 5: Initialize rendered_plots dictionary
        rendered_plots = {}
        
        # Step 6: Render evaluation plots if requested
        if target_plots:
            eval_plots = self.render_target_plots(
                metrics_dict=metrics_dict,
                target_plots=target_plots,
                epoch=epoch,
                tag=tag,
                classes=classes
            )
            rendered_plots.update(eval_plots)
        
        # Step 7: Store rendered plots in metrics_dict if any were produced
        if rendered_plots:
            metrics_dict['rendered_plots'] = rendered_plots
        
        # Step 8: Generate detailed output for final evaluation
        if final_eval:
            logging.info(f"\n{tag} Evaluation Results:")
            
            # Log global metrics
            logging.info("Global metrics:")
            for metric_name, value in global_metrics.items():
                logging.info(f"  {metric_name} ({averaging_method}): {value:.2f}")
            
            # Log per-class metrics if available
            if per_class_metrics:
                logging.info("\nPer-class metrics:")
                for class_name, class_metrics in per_class_metrics.items():
                    logging.info(f"  {class_name}:")
                    for metric_name, value in class_metrics.items():
                        logging.info(f"    {metric_name}: {value:.2f}")
            
            # Print classification report for reference
            report = classification_report(
                metrics_dict['labels'], 
                metrics_dict['predictions'], 
                target_names=classes if classes else None,
                digits=3
            )
            logging.info(f"\nClassification Report:\n{report}")
        
        return metrics_dict
    
    def close(self):
        """Close the TensorBoard writer."""
        if self.writer:
            self.writer.close() 