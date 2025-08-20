import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence
import numpy as np
from scan_dataset import load_scan_data
from tqdm import tqdm
import matplotlib.pyplot as plt

class ScanMLP(nn.Module):
    def __init__(self, command_vocab_size, action_vocab_size, hidden_dim=512, max_seq_len=32):
        super().__init__()
        self.command_vocab_size = command_vocab_size
        self.action_vocab_size = action_vocab_size
        self.max_seq_len = max_seq_len
        
        # Embedding layers
        self.command_embedding = nn.Embedding(command_vocab_size, 128)
        
        # Encoder: Process variable-length command sequences
        self.encoder = nn.Sequential(
            nn.Linear(128 * max_seq_len, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        
        # Decoder: Generate action sequences
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, action_vocab_size * max_seq_len),
        )
        
    def forward(self, commands):
        batch_size = commands.size(0)
        
        # Pad/truncate to fixed length
        if commands.size(1) > self.max_seq_len:
            commands = commands[:, :self.max_seq_len]
        elif commands.size(1) < self.max_seq_len:
            padding = torch.zeros(batch_size, self.max_seq_len - commands.size(1), 
                                dtype=commands.dtype, device=commands.device)
            commands = torch.cat([commands, padding], dim=1)
        
        # Embed and flatten
        embedded = self.command_embedding(commands)  # (batch, seq_len, embed_dim)
        flattened = embedded.view(batch_size, -1)    # (batch, seq_len * embed_dim)
        
        # Encode
        encoded = self.encoder(flattened)  # (batch, hidden_dim)
        
        # Decode to action logits
        output = self.decoder(encoded)  # (batch, action_vocab * max_seq_len)
        output = output.view(batch_size, self.max_seq_len, self.action_vocab_size)
        
        return output

def compute_accuracy(outputs, targets, pad_token_id=0):
    """Compute sequence-level accuracy."""
    pred_tokens = outputs.argmax(dim=-1)  # (batch, seq_len)
    
    correct = 0
    total = 0
    
    for pred_seq, target_seq in zip(pred_tokens, targets):
        # Find actual sequence length (before padding)
        target_len = (target_seq != pad_token_id).sum().item()
        pred_len = min(len(pred_seq), target_len)
        
        # Check if entire sequence matches
        if torch.equal(pred_seq[:target_len], target_seq[:target_len]):
            correct += 1
        total += 1
    
    return correct / total if total > 0 else 0.0

def train_model():
    # Load data
    print("Loading SCAN dataset...")
    train_loader, test_loader, dataset_info = load_scan_data(split_name="addprim_jump", batch_size=64)
    
    # Model parameters
    command_vocab_size = dataset_info['command_vocab_size']
    action_vocab_size = dataset_info['action_vocab_size']
    
    print(f"Command vocab size: {command_vocab_size}")
    print(f"Action vocab size: {action_vocab_size}")
    
    # Initialize model
    model = ScanMLP(command_vocab_size, action_vocab_size, hidden_dim=512)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    
    # Training loop
    num_epochs = 50
    train_losses = []
    train_accuracies = []
    test_accuracies = []
    
    print(f"\nTraining on device: {device}")
    print("Starting training...")
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        total_accuracy = 0
        num_batches = 0
        
        for commands, actions in tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}'):
            commands, actions = commands.to(device), actions.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(commands)  # (batch, seq_len, vocab_size)
            
            # Reshape for loss computation
            outputs_flat = outputs.view(-1, action_vocab_size)
            actions_flat = actions.view(-1)
            
            loss = criterion(outputs_flat, actions_flat)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Metrics
            total_loss += loss.item()
            accuracy = compute_accuracy(outputs, actions, pad_token_id=0)
            total_accuracy += accuracy
            num_batches += 1
        
        scheduler.step()
        
        # Average metrics
        avg_loss = total_loss / num_batches
        avg_accuracy = total_accuracy / num_batches
        
        train_losses.append(avg_loss)
        train_accuracies.append(avg_accuracy)
        
        # Evaluate on test set
        model.eval()
        test_accuracy = 0
        test_batches = 0
        
        with torch.no_grad():
            for commands, actions in test_loader:
                commands, actions = commands.to(device), actions.to(device)
                outputs = model(commands)
                accuracy = compute_accuracy(outputs, actions, pad_token_id=0)
                test_accuracy += accuracy
                test_batches += 1
        
        test_accuracy /= test_batches
        test_accuracies.append(test_accuracy)
        
        print(f'Epoch {epoch+1}: Loss={avg_loss:.4f}, Train Acc={avg_accuracy:.4f}, Test Acc={test_accuracy:.4f}')
    
    # Save model
    torch.save(model.state_dict(), 'scan_mlp_model.pth')
    print("Model saved as 'scan_mlp_model.pth'")
    
    # Plot training curves
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    
    plt.subplot(1, 2, 2)
    plt.plot(train_accuracies, label='Train')
    plt.plot(test_accuracies, label='Test')
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_curves.png')
    plt.show()
    
    return model, dataset_info

def test_model_examples():
    """Test the trained model on specific examples."""
    print("\nTesting model on examples...")
    
    # Load data and model
    train_loader, test_loader, dataset_info = load_scan_data(split_name="addprim_jump", batch_size=1)
    
    model = ScanMLP(
        dataset_info['command_vocab_size'], 
        dataset_info['action_vocab_size']
    )
    model.load_state_dict(torch.load('scan_mlp_model.pth'))
    model.eval()
    
    # Test on a few examples
    print("\nTest Examples:")
    print("=" * 50)
    
    with torch.no_grad():
        for i, (commands, actions) in enumerate(test_loader):
            if i >= 10:  # Show first 10 examples
                break
                
            outputs = model(commands)
            pred_tokens = outputs.argmax(dim=-1)[0]
            
            # Decode sequences
            def decode_sequence(tokens, vocab_dict):
                return ' '.join([vocab_dict.get(t.item(), '<UNK>') 
                               for t in tokens if t.item() != 0])
            
            cmd_text = decode_sequence(commands[0], dataset_info['idx_to_command'])
            true_action = decode_sequence(actions[0], dataset_info['idx_to_action'])
            pred_action = decode_sequence(pred_tokens, dataset_info['idx_to_action'])
            
            correct = "✓" if pred_action.strip() == true_action.strip() else "✗"
            
            print(f"{i+1:2d}. Command: '{cmd_text}'")
            print(f"    True:   '{true_action}'")
            print(f"    Pred:   '{pred_action}' {correct}")
            print()

if __name__ == "__main__":
    # Train the model
    model, dataset_info = train_model()
    
    # Test specific examples
    test_model_examples()