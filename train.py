import os
import logging
import copy
import torch
import torch.optim as optim
from tqdm import tqdm
from pathlib import Path
import numpy as np
from abc import ABC, abstractmethod

class OutputProcessor(ABC):
    """Base class for processing model outputs into probabilities."""
    
    @abstractmethod
    def compute_probs(self, outputs, device):
        """Convert model outputs to probabilities."""
        pass
    
class StandardOutputProcessor(OutputProcessor):
    """Standard softmax-based probability computation."""
    
    def compute_probs(self, outputs, device):
        """Apply softmax to get standard class probabilities."""
        return torch.softmax(outputs, dim=1)

class AccumulativeOutputProcessor(OutputProcessor):
    """Specialized processor for accumulative model outputs."""
    
    def __init__(self, num_classes):
        self.num_classes = num_classes
    
    def compute_probs(self, outputs, device):
        """
        Convert accumulative outputs to probabilities.
        For accumulative models, outputs represent cumulative probabilities
        that need to be converted to per-class probabilities.
        """
        probs_cumulative = torch.sigmoid(outputs)
        probs = torch.zeros((probs_cumulative.size(0), self.num_classes), device=device)
        probs[:, 0] = 1 - probs_cumulative[:, 0]
        for i in range(1, self.num_classes - 1):
            probs[:, i] = probs_cumulative[:, i - 1] - probs_cumulative[:, i]
        probs[:, self.num_classes - 1] = probs_cumulative[:, self.num_classes - 2]
        probs = probs / probs.sum(dim=1, keepdim=True)
        return probs

def create_output_processor(config):
    """Factory function to create the appropriate output processor."""
    if config.is_accumulative:
        return AccumulativeOutputProcessor(config.num_classes)
    else:
        return StandardOutputProcessor()

class Trainer:
    def __init__(
        self,
        model,
        cls_criterion,
        gate_criterion,
        optimizer,
        scheduler,
        device,
        config,
        evaluator=None,
        classes=None,
        lamda=0.001
    ):
        """
        Initialize the Trainer to handle model training and validation.
        
        Args:
            model: The neural network model to train
            criterion: Loss function
            optimizer: Optimizer for updating weights
            scheduler: Learning rate scheduler
            device: Device to run the model on (cuda/cpu)
            config: Configuration object with training parameters
            evaluator: Optional Evaluator object for detailed metrics and visualization
            classes: List of class names
        """
        self.model = model
        self.cls_criterion = cls_criterion
        self.gate_criterion=gate_criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config
        self.evaluator = evaluator
        self.classes = classes
        self.best_model_state = None
        self.best_target_index = 0.0
        self.best_epoch = 0
        self.best_metrics = None
        self.lamda=lamda
        
        # Create the appropriate output processor based on the configuration
        self.output_processor = create_output_processor(config)
    
    def train_epoch(self, dataloader):
        """
        Train the model for one epoch.
        """
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        all_labels = []
        all_preds = []
        all_probs = []

        progress_bar = tqdm(dataloader, desc='Training', leave=False)
        for images, labels in progress_bar:
            images = images.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()
            outputs,gates = self.model(images)
            cls_loss = self.cls_criterion(outputs, labels)
            gate_loss = self.gate_criterion(gates)
            loss=cls_loss+self.lamda*gate_loss
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item() * images.size(0)

            # Use the output processor to get probabilities
            probs = self.output_processor.compute_probs(outputs, self.device)
            _, predicted = torch.max(probs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_labels.extend(labels.detach().cpu().numpy())
            all_preds.extend(predicted.detach().cpu().numpy())
            all_probs.extend(probs.detach().cpu().numpy())

            batch_loss = loss.item()
            batch_acc = (predicted == labels).sum().item() / labels.size(0) * 100
            progress_bar.set_postfix({'Loss': f'{batch_loss:.4f}', 'Accuracy': f'{batch_acc:.2f}%'})

        epoch_loss = running_loss / total
        epoch_acc = 100.0 * correct / total
        
        # Return dictionary of metrics similar to validate_epoch
        return {
            'loss': epoch_loss,
            'accuracy': epoch_acc,
            'labels': np.array(all_labels),
            'predictions': np.array(all_preds),
            'probabilities': np.array(all_probs)
        }
    
    def validate_epoch(self, dataloader):
        """
        Validate the model for one epoch and collect predictions.
        Returns basic metrics and all predictions for detailed evaluation.
        """
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_labels = []
        all_preds = []
        all_probs = []

        progress_bar = tqdm(dataloader, desc='Validation', leave=False)
        with torch.no_grad():
            for images, labels in progress_bar:
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs,gates = self.model(images)
                # 测试时不加门控正则平滑项
                loss = self.cls_criterion(outputs, labels)
                running_loss += loss.item() * images.size(0)
                
                # Use the output processor to get probabilities
                probs = self.output_processor.compute_probs(outputs, self.device)
                _, predicted = torch.max(probs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(predicted.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

                batch_loss = loss.item()
                batch_acc = (predicted == labels).sum().item() / labels.size(0) * 100
                progress_bar.set_postfix({'Loss': f'{batch_loss:.4f}', 'Accuracy': f'{batch_acc:.2f}%'})

        epoch_loss = running_loss / total
        epoch_acc = 100.0 * correct / total
        
        # Return basic metrics and collected data for detailed evaluation
        return {
            'loss': epoch_loss,
            'accuracy': epoch_acc,
            'labels': np.array(all_labels),
            'predictions': np.array(all_preds),
            'probabilities': np.array(all_probs)
        }
    
    def train(self, train_loader, val_loader, test_loader=None, max_epochs=None, target_metrics=None, target_plots=None, target_learning_curve=None):
        """
        Train the model for the specified number of epochs.
        
        Args:
            train_loader: DataLoader for training data
            val_loader: DataLoader for validation data
            test_loader: DataLoader for test data (optional, for testing after each epoch)
            max_epochs: Maximum number of epochs to train for (defaults to config.num_epochs)
            target_metrics: List of metrics to compute (e.g., ['accuracy', 'f1_score'])
            target_plots: List of plots to generate (e.g., ['confusion_matrix'])
        """
        if max_epochs is None:
            max_epochs = self.config.num_epochs
            
        # Set default metrics if not provided
        if target_metrics is None:
            target_metrics = ['accuracy']
            
        best_target_index = 0.0
        best_epoch = 0
        counter = 0
        best_model_state = None
        best_metrics = None

        for epoch in range(1, max_epochs + 1):
            # Train for one epoch
            train_metrics = self.train_epoch(train_loader)
            
            # Pass training data to evaluator if available
            if self.evaluator:
                train_metrics = self.evaluator.evaluate(
                    metrics_dict=train_metrics, 
                    epoch=epoch, 
                    tag='Train', 
                    target_metrics=target_metrics,
                    averaging_method='macro',
                    classes=self.classes,
                    target_learning_curve=target_learning_curve,  # Track metrics for later plotting
                    target_plots=target_plots
                )
            
            # Validate and collect predictions
            val_metrics = self.validate_epoch(val_loader)
            
            # Pass validation data to evaluator if available
            if self.evaluator:
                val_metrics = self.evaluator.evaluate(
                    metrics_dict=val_metrics, 
                    epoch=epoch, 
                    tag='Val', 
                    target_metrics=target_metrics,
                    averaging_method='macro',
                    classes=self.classes,
                    target_learning_curve=target_learning_curve,  # Track metrics for later plotting
                    target_plots=target_plots
                )
            
            # Test after each epoch if test_loader is provided
            if test_loader is not None:
                test_metrics = self.validate_epoch(test_loader)
                
                # Pass test data to evaluator if available
                if self.evaluator:
                    test_metrics = self.evaluator.evaluate(
                        metrics_dict=test_metrics, 
                        epoch=epoch, 
                        tag='Test', 
                        target_metrics=target_metrics,
                        averaging_method='macro',
                        classes=self.classes,
                        target_learning_curve=target_learning_curve,  # Track metrics for later plotting
                        target_plots=target_plots
                    )
                
                logging.info(
                    f'Epoch {epoch}/{max_epochs} | Test Loss: {test_metrics["loss"]:.4f}, Test Accuracy: {test_metrics["accuracy"]:.2f}%'
                )
            
            # Update learning rate scheduler
            self.scheduler.step(val_metrics['accuracy'])
            
            # Log basic metrics
            logging.info(
                f'Epoch {epoch}/{max_epochs} | '
                f'Train Loss: {train_metrics["loss"]:.4f}, Train Accuracy: {train_metrics["accuracy"]:.2f}% | '
                f'Val Loss: {val_metrics["loss"]:.4f}, Val Accuracy: {val_metrics["accuracy"]:.2f}%'
            )
            
            # Save best model based on target metric
            # Use test accuracy if test_loader is provided, otherwise use validation accuracy
            if test_loader is not None and 'test_metrics' in locals():
                target_index_value = test_metrics['accuracy']  # Use test accuracy for model selection
                target_metric_name = 'test_acc'
            else:
                target_index_value = val_metrics['accuracy']  # Fallback to validation accuracy
                target_metric_name = 'val_acc'

            if target_index_value > best_target_index:
                best_target_index = target_index_value
                best_epoch = epoch
                best_model_state = copy.deepcopy(self.model.state_dict())
                # best_model_state = copy.deepcopy(self.state_dict())
                best_metrics = val_metrics
                counter = 0
                logging.info(f'New best {target_metric_name}: {best_target_index:.2f}% at epoch {epoch}')
            else:
                counter += 1
                logging.info(f'{target_metric_name} not improved, counter: {counter}/{self.config.patience}')
                if counter >= self.config.patience:
                    logging.info(f'Early stopping. Best {target_metric_name}: {best_target_index:.2f}% at epoch {best_epoch}')
                    break

        # Store best model information
        self.best_model_state = best_model_state
        self.best_target_index = best_target_index
        self.best_epoch = best_epoch
        self.best_metrics = best_metrics
        
        # Load best model weights
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
            # self.load_state_dict(best_model_state)
            logging.info(f'Loaded best model with best accuracy: {best_target_index:.2f}% at epoch {best_epoch}')
        
        # Generate learning curves at the end of training
        if self.evaluator and target_metrics:
            # Include Test in learning curves if test_loader was provided
            source_tags = ['Train', 'Val']
            if test_loader is not None:
                source_tags.append('Test')
            
            learning_curves = self.evaluator.render_learning_curves(
                target_metrics=target_metrics,
                source_tags=source_tags,
                epoch=max_epochs  # Use max_epochs as the final epoch number
            )
            logging.info(f"Generated learning curves for: {', '.join(target_metrics)}")
        
        return self.best_metrics
    
    def test(self, test_loader, target_metrics=None, target_plots=None):
        """
        Evaluate the model on a test set.
        
        Args:
            test_loader: DataLoader for test data
            target_metrics: List of metrics to compute (e.g., ['accuracy', 'f1_score'])
            target_plots: List of plots to generate (e.g., ['confusion_matrix', 'roc_curve'])
        """
        test_metrics = self.validate_epoch(test_loader)
        
        # Set default metrics if not provided
        if target_metrics is None:
            target_metrics = ['accuracy']
        
        if self.evaluator:
            test_metrics = self.evaluator.evaluate(
                metrics_dict=test_metrics, 
                epoch=0,  # Use 0 for final evaluation
                tag='Test', 
                target_metrics=target_metrics,
                averaging_method='macro',
                classes=self.classes,
                target_plots=target_plots,
                final_eval=True
            )
        
        logging.info(
            f'Test Evaluation | Loss: {test_metrics["loss"]:.4f}, Accuracy: {test_metrics["accuracy"]:.2f}%'
        )
        
        return test_metrics
    
    def save_model(self, save_path):
        """
        Save the best model to the specified path.
        """
        if self.best_model_state:
            torch.save(self.best_model_state, save_path)
            logging.info(f'Best model saved to {save_path}')
            return True
        return False
    
    def load_model(self, load_path):
        """
        Load model weights from the specified path.
        """
        self.model.load_state_dict(torch.load(load_path, map_location=self.device))
        logging.info(f'Model loaded from {load_path}') 