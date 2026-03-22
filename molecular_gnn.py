"""
GNN for Molecular Property Prediction on QM9 Dataset
Predicts HOMO-LUMO gap
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_add_pool
from torch_geometric.datasets import QM9
from torch_geometric.loader import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
import os
warnings.filterwarnings('ignore')

# Set random seeds
torch.manual_seed(42)
np.random.seed(42)

# ============================================================================
# GNN Model Definition
# ============================================================================

class MolecularGNN(nn.Module):
    """
    Graph Neural Network for molecular property prediction
    """
    
    def __init__(self, input_dim=11, hidden_dim=128, output_dim=1, num_layers=3, dropout=0.2):
        super(MolecularGNN, self).__init__()
        
        self.num_layers = num_layers
        
        # Input embedding
        self.embedding = nn.Linear(input_dim, hidden_dim)
        
        # Graph convolution layers
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for i in range(num_layers):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        # MLP for final prediction
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 4, output_dim)
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        
        # Initial embedding
        x = self.embedding(x)
        
        # Message passing
        for i in range(self.num_layers):
            x = self.convs[i](x, edge_index)
            x = self.batch_norms[i](x)
            x = F.relu(x)
            x = self.dropout(x)
        
        # Global pooling
        x = global_add_pool(x, batch)
        
        # Final prediction
        out = self.mlp(x)
        
        return out.squeeze()

# ============================================================================
# Data Preparation with Custom Target Extraction
# ============================================================================

class QM9WithTarget:
    """
    Wrapper class to handle QM9 dataset with specific target
    """
    def __init__(self, dataset, target_idx):
        self.dataset = dataset
        self.target_idx = target_idx
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        data = self.dataset[idx]
        # Extract only the target property we want
        target = data.y[:, self.target_idx]
        # Create a new data object with only the target
        new_data = data.clone()
        new_data.y = target
        return new_data

def prepare_data(data_path='D:\molecular_gnn\data', target_idx=4):
    """
    Load and prepare QM9 dataset with specific target
    """
    # Convert to absolute path and handle Windows paths correctly
    data_path = os.path.abspath(data_path)
    print(f"Loading QM9 dataset from: {data_path}")
    
    # Check if dataset exists, if not, download
    if not os.path.exists(data_path):
        print("Dataset not found. Downloading... (this may take a few minutes)")
    
    try:
        # Load dataset
        raw_dataset = QM9(root=data_path)
        
        # Wrap dataset to extract only the target we want
        dataset = QM9WithTarget(raw_dataset, target_idx)
        
        print(f"✅ Dataset loaded: {len(dataset)} molecules")
        print(f"Example molecule has {dataset[0].num_nodes} atoms")
        print(f"Number of node features: {dataset[0].x.shape[1]}")
        print(f"Target property: HOMO-LUMO gap (index {target_idx})")
        
        return dataset, target_idx
    
    except Exception as e:
        print(f"Error loading dataset: {e}")
        raise

def split_and_normalize(dataset, test_size=0.2, val_size=0.1):
    """
    Split dataset and normalize targets
    """
    # Extract targets (now it's just a single value per molecule)
    targets = [data.y.item() for data in dataset]
    targets = np.array(targets).reshape(-1, 1)
    
    # Split indices
    indices = np.arange(len(dataset))
    train_val_indices, test_indices = train_test_split(
        indices, test_size=test_size, random_state=42
    )
    train_indices, val_indices = train_test_split(
        train_val_indices, test_size=val_size/(1-test_size), random_state=42
    )
    
    # Create datasets
    train_dataset = [dataset[i] for i in train_indices]
    val_dataset = [dataset[i] for i in val_indices]
    test_dataset = [dataset[i] for i in test_indices]
    
    # Calculate normalization stats from training data
    train_targets = np.array([dataset[i].y.item() for i in train_indices])
    target_mean = np.mean(train_targets)
    target_std = np.std(train_targets)
    
    print(f"\nDataset split:")
    print(f"Training: {len(train_dataset)} molecules")
    print(f"Validation: {len(val_dataset)} molecules")
    print(f"Test: {len(test_dataset)} molecules")
    print(f"Target mean: {target_mean:.4f}, std: {target_std:.4f}")
    print(f"Target range: [{train_targets.min():.4f}, {train_targets.max():.4f}] eV")
    
    # Normalize targets
    def normalize(data_list):
        normalized = []
        for data in data_list:
            data = data.clone()
            # y is now a scalar, so we can directly normalize
            data.y = (data.y - target_mean) / target_std
            normalized.append(data)
        return normalized
    
    train_dataset = normalize(train_dataset)
    val_dataset = normalize(val_dataset)
    test_dataset = normalize(test_dataset)
    
    return train_dataset, val_dataset, test_dataset, target_mean, target_std

# ============================================================================
# Training Function
# ============================================================================

def train_model(model, train_loader, val_loader, optimizer, scheduler, 
                device, num_epochs=100, patience=20):
    """
    Train the model with early stopping
    """
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience_counter = 0
    
    print("\nStarting training...")
    print("-" * 50)
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        total_train_loss = 0
        
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            
            # Forward pass
            pred = model(batch)
            
            # Ensure proper shapes
            if pred.dim() == 0:
                pred = pred.unsqueeze(0)
            
            # Calculate loss (both pred and target should be 1D tensors)
            target = batch.y.view(-1)  # Flatten to 1D
            
            # Verify shapes
            if pred.shape != target.shape:
                # If shapes don't match, reshape
                pred = pred.view(-1)
                target = target.view(-1)
            
            loss = F.mse_loss(pred, target)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_train_loss += loss.item()
        
        avg_train_loss = total_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        # Validation
        model.eval()
        total_val_loss = 0
        
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                pred = model(batch)
                
                # Ensure proper shapes
                if pred.dim() == 0:
                    pred = pred.unsqueeze(0)
                
                target = batch.y.view(-1)
                
                if pred.shape != target.shape:
                    pred = pred.view(-1)
                    target = target.view(-1)
                
                loss = F.mse_loss(pred, target)
                total_val_loss += loss.item()
        
        avg_val_loss = total_val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        
        # Learning rate scheduling
        scheduler.step(avg_val_loss)
        
        # Early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), 'best_model.pth')
        else:
            patience_counter += 1
        
        # Print progress (every 5 epochs)
        if (epoch + 1) % 5 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f'Epoch {epoch+1:3d}/{num_epochs} | '
                  f'Loss: Train={avg_train_loss:.4f}, Val={avg_val_loss:.4f} | '
                  f'LR: {current_lr:.6f}')
        
        if patience_counter >= patience:
            print(f'\nEarly stopping at epoch {epoch+1}')
            break
    
    print("-" * 50)
    return train_losses, val_losses

# ============================================================================
# Evaluation Function
# ============================================================================

def evaluate_model(model, test_loader, device, target_mean, target_std):
    """
    Evaluate model on test set
    """
    model.eval()
    predictions = []
    actuals = []
    
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            pred = model(batch)
            
            # Ensure proper shapes
            if pred.dim() == 0:
                pred = pred.unsqueeze(0)
            
            # Denormalize
            pred_denorm = pred.cpu().numpy() * target_std + target_mean
            actual_denorm = batch.y.cpu().numpy() * target_std + target_mean
            
            # Handle different shapes
            if pred_denorm.ndim == 0:
                pred_denorm = np.array([pred_denorm])
            if actual_denorm.ndim == 0:
                actual_denorm = np.array([actual_denorm])
            
            predictions.extend(pred_denorm.flatten())
            actuals.extend(actual_denorm.flatten())
    
    predictions = np.array(predictions)
    actuals = np.array(actuals)
    
    # Metrics
    mae = mean_absolute_error(actuals, predictions)
    r2 = r2_score(actuals, predictions)
    rmse = np.sqrt(np.mean((actuals - predictions) ** 2))
    
    print(f"\n{'='*50}")
    print(f"TEST SET RESULTS")
    print(f"{'='*50}")
    print(f"MAE:  {mae:.4f} eV")
    print(f"RMSE: {rmse:.4f} eV")
    print(f"R²:   {r2:.4f}")
    
    return predictions, actuals, mae, rmse, r2

# ============================================================================
# Visualization Function
# ============================================================================

def plot_results(train_losses, val_losses, predictions, actuals):
    """
    Create visualizations
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Training curves
    axes[0].plot(train_losses, label='Training Loss', linewidth=2)
    axes[0].plot(val_losses, label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('MSE Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Predictions vs actuals
    axes[1].scatter(actuals, predictions, alpha=0.5, s=10)
    min_val = min(actuals.min(), predictions.min())
    max_val = max(actuals.max(), predictions.max())
    axes[1].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    axes[1].set_xlabel('Actual HOMO-LUMO Gap (eV)')
    axes[1].set_ylabel('Predicted HOMO-LUMO Gap (eV)')
    axes[1].set_title('Predictions vs Actuals')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('gnn_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\n✅ Results saved as 'gnn_results.png'")
    
    # Also print some statistics
    errors = np.abs(predictions - actuals)
    print(f"\nPrediction Error Statistics:")
    print(f"Mean Error: {np.mean(errors):.4f} eV")
    print(f"Median Error: {np.median(errors):.4f} eV")
    print(f"Max Error: {np.max(errors):.4f} eV")
    print(f"Min Error: {np.min(errors):.4f} eV")
    print(f"Std Error: {np.std(errors):.4f} eV")

# ============================================================================
# Main Function
# ============================================================================

def main():
    """
    Main execution pipeline
    """
    # Configuration
    # Use raw string or double backslashes for Windows paths
    DATA_PATH = r'D:\molecular_gnn\data'  # Raw string to handle Windows paths
    
    BATCH_SIZE = 32  # Reduced for stability (was 64)
    HIDDEN_DIM = 128
    NUM_LAYERS = 3
    DROPOUT = 0.2
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 50
    PATIENCE = 15
    TARGET_IDX = 4  # HOMO-LUMO gap
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"PyTorch version: {torch.__version__}")
    
    # Load data
    try:
        dataset, target_idx = prepare_data(DATA_PATH, TARGET_IDX)
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        return
    
    # Split and normalize
    train_dataset, val_dataset, test_dataset, target_mean, target_std = \
        split_and_normalize(dataset)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # Initialize model
    model = MolecularGNN(
        input_dim=11,
        hidden_dim=HIDDEN_DIM,
        output_dim=1,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    ).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel Architecture:")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Optimizer and scheduler
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10
    )
    
    # Train
    train_losses, val_losses = train_model(
        model, train_loader, val_loader, optimizer, scheduler,
        device, num_epochs=NUM_EPOCHS, patience=PATIENCE
    )
    
    # Load best model
    if os.path.exists('best_model.pth'):
        model.load_state_dict(torch.load('best_model.pth'))
        print("\n✅ Loaded best model checkpoint")
    else:
        print("\n⚠️ No checkpoint found, using current model")
    
    # Evaluate
    predictions, actuals, mae, rmse, r2 = evaluate_model(
        model, test_loader, device, target_mean, target_std
    )
    
    # Plot
    plot_results(train_losses, val_losses, predictions, actuals)
    
    print("\n" + "="*50)
    print("✅ PROJECT COMPLETED SUCCESSFULLY!")
    print("="*50)
    
    # Save results summary
    with open('results_summary.txt', 'w') as f:
        f.write("GNN Molecular Property Prediction Results\n")
        f.write("="*50 + "\n")
        f.write(f"Model: {NUM_LAYERS}-layer GCN with hidden dim {HIDDEN_DIM}\n")
        f.write(f"MAE: {mae:.4f} eV\n")
        f.write(f"RMSE: {rmse:.4f} eV\n")
        f.write(f"R² Score: {r2:.4f}\n")
        f.write(f"Best validation loss: {min(val_losses):.4f}\n")
        f.write(f"Target range in test set: [{actuals.min():.4f}, {actuals.max():.4f}] eV\n")
    
    print("\n✅ Results saved to 'results_summary.txt'")

# ============================================================================
# Run
# ============================================================================

if __name__ == "__main__":
    main()