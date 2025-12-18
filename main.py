"""
Main entry point for UA-CLF Framework

Run this script to train and evaluate the model.
"""

import logging
import sys
from pathlib import Path
import yaml
import numpy as np
import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data.data_loader import DataLoader
from src.data.sprint_simulator import SprintSimulator, SprintConfig
from src.data.preprocessor import DataPreprocessor
from src.data.feature_engineer import FeatureEngineer
from src.models.ua_clf_model import UACLF
from src.training.trainer import Trainer, TrainingConfig, create_dataloaders
from src.evaluation import CostEstimationEvaluator, compute_all_metrics


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def setup_logging(log_level: str = "INFO"):
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('training.log')
        ]
    )


def main():
    """Main training and evaluation pipeline."""
    
    # Setup
    setup_logging()
    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("UA-CLF: Uncertainty-Aware Continual Learning Framework")
    logger.info("=" * 60)
    
    # Load configuration
    config_path = Path(__file__).parent / "config" / "config.yaml"
    if config_path.exists():
        config = load_config(str(config_path))
        logger.info(f"Loaded configuration from {config_path}")
    else:
        logger.warning("Config file not found, using defaults")
        config = {}
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Set random seed
    seed = config.get('training', {}).get('seed', 42)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
    # =========================================================================
    # Step 1: Load and Prepare Data
    # =========================================================================
    logger.info("\n" + "=" * 40)
    logger.info("Step 1: Loading and Preparing Data")
    logger.info("=" * 40)
    
    # Load datasets
    data_loader = DataLoader()
    datasets = data_loader.load_all_datasets()
    
    # Combine datasets
    combined_data = data_loader.get_combined_dataset()
    logger.info(f"Combined dataset size: {len(combined_data)}")
    
    # Simulate sprints
    sprint_config = SprintConfig(
        min_sprints=config.get('data', {}).get('min_sprints', 5),
        max_sprints=config.get('data', {}).get('max_sprints', 20),
        sprint_duration_weeks=config.get('data', {}).get('sprint_duration', 14) // 7
    )
    simulator = SprintSimulator(sprint_config)
    
    logger.info("Simulating sprint sequences...")
    sprint_data = []
    for _, project in combined_data.iterrows():
        # Use simulate_project_sprints which expects a pandas Series
        sprints_df = simulator.simulate_project_sprints(project)
        sprint_data.append({
            'project_id': project['project_id'],
            'sprints': sprints_df.to_dict('records'),
            'total_effort': project.get('effort', 100)
        })
    
    logger.info(f"Generated {len(sprint_data)} sprint sequences")
    
    # =========================================================================
    # Step 2: Feature Engineering
    # =========================================================================
    logger.info("\n" + "=" * 40)
    logger.info("Step 2: Feature Engineering")
    logger.info("=" * 40)
    
    feature_engineer = FeatureEngineer()
    
    # Process each project
    X_sequences = []
    y_targets = []
    project_features = []
    
    for project in sprint_data:
        # Create sprint DataFrame
        import pandas as pd
        sprint_df = pd.DataFrame(project['sprints'])
        sprint_df['project_id'] = project['project_id']
        
        # Engineer features
        features = feature_engineer.engineer_features(sprint_df)
        
        # Get numeric feature columns
        feature_cols = [c for c in features.columns if features[c].dtype in ['float64', 'int64'] 
                       and c not in ['project_id', 'sprint_number', 'actual_effort']]
        
        # Create sequences
        max_seq_length = config.get('data', {}).get('sequence_length', 10)
        try:
            sequences, targets, masks, _ = feature_engineer.create_sequences(
                features, 
                feature_cols=feature_cols,
                target_col='actual_effort',  # Sprint effort prediction
                max_seq_length=max_seq_length
            )
        except Exception as e:
            logger.warning(f"Skipping project {project['project_id']}: {e}")
            continue
        
        if len(sequences) > 0:
            X_sequences.append(sequences)
            y_targets.append(targets)
            
            # Project-level features
            pf = [
                len(project['sprints']) / 20,  # Normalized sprint count
                project['total_effort'] / 1000,  # Normalized effort
                np.mean([s.get('team_size', 5) for s in project['sprints']]) / 10,
                np.mean([s.get('complexity', 3) for s in project['sprints']]) / 5,
            ]
            project_features.append(pf)
    
    # Concatenate all sequences
    X = np.vstack(X_sequences) if X_sequences else np.array([])
    y = np.vstack(y_targets) if y_targets else np.array([])
    P = np.array(project_features)
    
    logger.info(f"Feature dimensions: X={X.shape}, y={y.shape}, P={P.shape}")
    
    # Normalize features and targets for better training
    from sklearn.preprocessing import StandardScaler, RobustScaler
    
    # Normalize X features (reshape, scale, reshape back)
    X_original_shape = X.shape
    X_flat = X.reshape(-1, X.shape[-1])
    feature_scaler = RobustScaler()  # More robust to outliers
    X_flat_scaled = feature_scaler.fit_transform(X_flat)
    X = X_flat_scaled.reshape(X_original_shape)
    
    # Use LOG TRANSFORMATION for targets (standard practice for cost estimation)
    # This handles the high skew in software effort data
    y_original = y.copy()  # Keep original for evaluation
    y_log = np.log1p(y)  # log(1+y) to handle zeros
    
    # Then standardize the log-transformed values
    y_log_flat = y_log.reshape(-1, 1)
    target_scaler = StandardScaler()
    y_scaled_flat = target_scaler.fit_transform(y_log_flat)
    y_scaled = y_scaled_flat.reshape(y.shape)
    
    logger.info(f"Log transform applied - log(y) mean: {target_scaler.mean_[0]:.4f}, std: {target_scaler.scale_[0]:.4f}")
    logger.info(f"Original y range: [{y.min():.2f}, {y.max():.2f}]")
    
    # Train/Val/Test split
    n_samples = len(X)
    train_idx = int(0.7 * n_samples)
    val_idx = int(0.85 * n_samples)
    
    indices = np.random.permutation(n_samples)
    train_indices = indices[:train_idx]
    val_indices = indices[train_idx:val_idx]
    test_indices = indices[val_idx:]
    
    X_train, X_val, X_test = X[train_indices], X[val_indices], X[test_indices]
    y_train, y_val, y_test = y_scaled[train_indices], y_scaled[val_indices], y_scaled[test_indices]
    y_test_original = y_original[test_indices]  # Keep original for evaluation (not y which is now log-transformed)
    P_train, P_val, P_test = P[train_indices], P[val_indices], P[test_indices]
    
    logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Create data loaders
    batch_size = config.get('training', {}).get('batch_size', 32)
    train_loader, val_loader = create_dataloaders(
        X_train, y_train, X_val, y_val,
        batch_size=batch_size,
        project_features_train=P_train,
        project_features_val=P_val
    )
    
    # =========================================================================
    # Step 3: Create Model
    # =========================================================================
    logger.info("\n" + "=" * 40)
    logger.info("Step 3: Creating UA-CLF Model")
    logger.info("=" * 40)
    
    # Create model with parameters from config
    model = UACLF(
        input_size=X.shape[-1],
        hidden_size=config.get('model', {}).get('hidden_dim', 96),  # Moderate hidden size
        num_layers=config.get('model', {}).get('num_layers', 2),  # 2 layers
        output_size=24,  # Standard output
        dropout=config.get('model', {}).get('dropout', 0.25),  # Moderate dropout
        bidirectional=True,  # Use bidirectional LSTM
        use_attention=config.get('model', {}).get('use_attention', True),
        bayesian=config.get('model', {}).get('use_bayesian', True),
        prior_sigma=0.1,
        num_mc_samples=config.get('model', {}).get('mc_samples', 20),
        continual_method='ewc',
        ewc_lambda=config.get('model', {}).get('ewc_lambda', 5000.0),
        si_c=config.get('model', {}).get('si_lambda', 1.0),
        replay_capacity=1000,
        drift_delta=0.05,
        drift_sensitivity=0.1
    )
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # =========================================================================
    # Step 4: Train Model (Simplified loop)
    # =========================================================================
    logger.info("\n" + "=" * 40)
    logger.info("Step 4: Training Model")
    logger.info("=" * 40)
    
    # Create results directory
    results_path = Path("results")
    results_path.mkdir(exist_ok=True)
    
    # Enhanced training loop with scheduling
    epochs = config.get('training', {}).get('epochs', 300)  # More epochs for log-scale learning
    learning_rate = config.get('training', {}).get('learning_rate', 0.003)  # Higher initial LR for exploration
    
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2)
    
    # Use Smooth L1 loss - balances MSE and MAE
    criterion = torch.nn.SmoothL1Loss()
    
    best_val_loss = float('inf')
    patience = 60  # More patience
    patience_counter = 0
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            # Handle both 2-tuple and 3-tuple cases
            if len(batch) == 3:
                batch_x, batch_y, batch_p = batch
            else:
                batch_x, batch_y = batch
            batch_x = batch_x.to(device)
            # Use last timestep's target
            batch_y = batch_y[:, -1].to(device)
            
            optimizer.zero_grad()
            output = model(batch_x)
            
            pred = output['mean'] if isinstance(output, dict) else output
            loss = criterion(pred, batch_y)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Gradient clipping
            optimizer.step()
            train_loss += loss.item()
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                if len(batch) == 3:
                    batch_x, batch_y, batch_p = batch
                else:
                    batch_x, batch_y = batch
                batch_x = batch_x.to(device)
                batch_y = batch_y[:, -1].to(device)
                output = model(batch_x)
                pred = output['mean'] if isinstance(output, dict) else output
                val_loss += criterion(pred, batch_y).item()
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        scheduler.step()  # Step scheduler per epoch
        
        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), results_path / 'best_model.pt')
        else:
            patience_counter += 1
        
        if (epoch + 1) % 10 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            logger.info(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, LR: {current_lr:.6f}")
        
        if patience_counter >= patience:
            logger.info(f"Early stopping at epoch {epoch+1}")
            break
    
    logger.info(f"Training completed! Best val loss: {best_val_loss:.4f}")
    
    # Load best model
    model.load_state_dict(torch.load(results_path / 'best_model.pt'))
    
    # =========================================================================
    # Step 5: Evaluate Model
    # =========================================================================
    logger.info("\n" + "=" * 40)
    logger.info("Step 5: Evaluating Model")
    logger.info("=" * 40)
    
    # Make predictions on test set
    model.eval()
    predictions = []
    uncertainties = []
    actuals = []
    
    with torch.no_grad():
        # Create test loader
        test_dataset = torch.utils.data.TensorDataset(
            torch.from_numpy(X_test).float(),
            torch.from_numpy(y_test).float()
        )
        test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size)
        
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            output = model(batch_x)
            
            if isinstance(output, dict):
                predictions.append(output['mean'].cpu().numpy())
                if 'variance' in output:
                    uncertainties.append(output['variance'].cpu().numpy())
            else:
                predictions.append(output.cpu().numpy())
            actuals.append(batch_y[:, -1].numpy())  # Last timestep (normalized)
    
    y_pred_scaled = np.concatenate(predictions)
    y_actual_scaled = np.concatenate(actuals)
    y_std_scaled = np.concatenate(uncertainties) if uncertainties else np.zeros_like(y_pred_scaled)
    
    # Inverse transform: first undo standardization, then undo log transform
    y_pred_log = target_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    y_actual_log = target_scaler.inverse_transform(y_actual_scaled.reshape(-1, 1)).flatten()
    
    # Undo log1p: exp(y) - 1
    y_pred = np.expm1(y_pred_log)  # exp(y) - 1, inverse of log1p
    y_actual = np.expm1(y_actual_log)
    
    # Scale uncertainty (approximately, since log transform is nonlinear)
    # Use delta method approximation: std(exp(X)) ≈ exp(E[X]) * std(X)
    y_std = np.abs(y_pred) * np.sqrt(np.abs(y_std_scaled)) * target_scaler.scale_[0]
    
    # Ensure predictions are positive (effort can't be negative)
    y_pred = np.maximum(y_pred, 0)
    
    logger.info(f"Predictions range: [{y_pred.min():.2f}, {y_pred.max():.2f}]")
    logger.info(f"Actuals range: [{y_actual.min():.2f}, {y_actual.max():.2f}]")
    
    # Compute metrics
    metrics = compute_all_metrics(y_actual, y_pred, y_std)
    
    # Print evaluation report
    logger.info("\n📊 Evaluation Results:")
    logger.info("-" * 40)
    for metric_name, value in metrics.items():
        if isinstance(value, float):
            logger.info(f"  {metric_name}: {value:.4f}")
        else:
            logger.info(f"  {metric_name}: {value}")
    
    # Save results
    import json
    
    with open(results_path / "evaluation_results.json", 'w') as f:
        json.dump({k: float(v) if isinstance(v, (np.floating, float)) else v 
                   for k, v in metrics.items()}, f, indent=2)
    
    # Save model
    model_save_path = results_path / "final_model.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics
    }, model_save_path)
    logger.info(f"Model saved to: {model_save_path}")
    
    logger.info("\n" + "=" * 60)
    logger.info("Pipeline completed successfully!")
    logger.info(f"Results saved to: {results_path}")
    logger.info("=" * 60)
    
    return metrics


if __name__ == "__main__":
    results = main()
