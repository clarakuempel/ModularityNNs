import torch
from torch.utils.data import Dataset, DataLoader
import json
import os
import urllib.request
from typing import Dict, List, Tuple

class SCANDataset(Dataset):
    def __init__(self, split_name: str = "addprim_jump", data_split: str = "train"):
        """
        Load SCAN dataset for compositional generalization experiments.
        
        Args:
            split_name: Which SCAN variant to use (e.g., 'addprim_jump')
            data_split: 'train' or 'test'
        """
        self.dataset = self._load_scan_data(split_name, data_split)
        
        # Build vocabularies
        self.command_vocab = self._build_vocab([item['commands'] for item in self.dataset])
        self.action_vocab = self._build_vocab([item['actions'] for item in self.dataset])
        
        # Create reverse mappings
        self.command_to_idx = {token: idx for idx, token in enumerate(self.command_vocab)}
        self.action_to_idx = {token: idx for idx, token in enumerate(self.action_vocab)}
        self.idx_to_command = {idx: token for token, idx in self.command_to_idx.items()}
        self.idx_to_action = {idx: token for token, idx in self.action_to_idx.items()}
        
        print(f"Loaded {len(self.dataset)} examples")
        print(f"Command vocab size: {len(self.command_vocab)}")
        print(f"Action vocab size: {len(self.action_vocab)}")
    
    def _load_scan_data(self, split_name: str, data_split: str):
        """Load SCAN data from local files or download if needed."""
        data_dir = "../scan_data"
        os.makedirs(data_dir, exist_ok=True)
        
        filename = f"{split_name}_{data_split}.txt"
        filepath = os.path.join(data_dir, filename)
        
        if not os.path.exists(filepath):
            # Download SCAN data from the original source
            base_url = "https://raw.githubusercontent.com/brendenlake/SCAN/master/add_prim_split"
            if split_name == "addprim_jump":
                if data_split == "train":
                    url = f"{base_url}/tasks_train_addprim_jump.txt"
                else:
                    url = f"{base_url}/tasks_test_addprim_jump.txt"
            else:
                # Fallback to simple split for other variants
                url = f"https://raw.githubusercontent.com/brendenlake/SCAN/master/{split_name}_{data_split}.txt"
            
            print(f"Downloading {filename} from {url}")
            try:
                urllib.request.urlretrieve(url, filepath)
                print(f"Downloaded {filename}")
            except Exception as e:
                print(f"Could not download {filename}: {e}")
                # Create some sample data for testing
                return self._create_sample_data()
        
        # Parse the downloaded file
        examples = []
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if line and 'OUT:' in line:
                    parts = line.split('OUT:')
                    if len(parts) == 2:
                        command = parts[0].replace('IN:', '').strip()
                        action = parts[1].strip()
                        examples.append({
                            'commands': command,
                            'actions': action
                        })
        
        return examples
    
    def _create_sample_data(self):
        """Create sample SCAN data for testing when download fails."""
        sample_data = [
            {'commands': 'walk left', 'actions': 'LTURN WALK'},
            {'commands': 'walk right', 'actions': 'RTURN WALK'},
            {'commands': 'turn left', 'actions': 'LTURN'},
            {'commands': 'turn right', 'actions': 'RTURN'},
            {'commands': 'walk', 'actions': 'WALK'},
            {'commands': 'look', 'actions': 'LOOK'},
            {'commands': 'run', 'actions': 'RUN'},
            {'commands': 'jump', 'actions': 'JUMP'},
            {'commands': 'walk left twice', 'actions': 'LTURN WALK LTURN WALK'},
            {'commands': 'turn right twice', 'actions': 'RTURN RTURN'},
            {'commands': 'look twice', 'actions': 'LOOK LOOK'},
            {'commands': 'run twice', 'actions': 'RUN RUN'},
            {'commands': 'walk opposite left', 'actions': 'LTURN LTURN WALK'},
            {'commands': 'turn opposite right', 'actions': 'RTURN RTURN'},
            {'commands': 'jump left', 'actions': 'LTURN JUMP'},
            {'commands': 'jump right', 'actions': 'RTURN JUMP'},
            {'commands': 'jump twice', 'actions': 'JUMP JUMP'},
            {'commands': 'jump left twice', 'actions': 'LTURN JUMP LTURN JUMP'},
            {'commands': 'walk and look', 'actions': 'WALK LOOK'},
            {'commands': 'run and turn left', 'actions': 'RUN LTURN'},
        ]
        return sample_data
        
    def _build_vocab(self, sequences: List[str]) -> List[str]:
        """Build vocabulary from sequences."""
        vocab = set()
        for seq in sequences:
            vocab.update(seq.split())
        vocab = sorted(list(vocab))
        vocab = ['<PAD>', '<UNK>', '<SOS>', '<EOS>'] + vocab
        return vocab
    
    def _tokenize(self, text: str, vocab_dict: Dict[str, int]) -> List[int]:
        """Convert text to token indices."""
        tokens = text.split()
        return [vocab_dict.get(token, vocab_dict['<UNK>']) for token in tokens]
    
    def get_raw_example(self, idx: int) -> Tuple[str, str]:
        """Get raw text example."""
        item = self.dataset[idx]
        return item['commands'], item['actions']
    
    def __len__(self) -> int:
        return len(self.dataset)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        item = self.dataset[idx]
        
        # Tokenize command and action sequences
        command_tokens = [self.command_to_idx['<SOS>']] + \
                        self._tokenize(item['commands'], self.command_to_idx) + \
                        [self.command_to_idx['<EOS>']]
        
        action_tokens = [self.action_to_idx['<SOS>']] + \
                       self._tokenize(item['actions'], self.action_to_idx) + \
                       [self.action_to_idx['<EOS>']]
        
        return torch.tensor(command_tokens, dtype=torch.long), \
               torch.tensor(action_tokens, dtype=torch.long)

def collate_fn(batch):
    """Collate function for batching variable length sequences."""
    commands, actions = zip(*batch)
    
    # Pad sequences to same length within batch
    max_cmd_len = max(len(cmd) for cmd in commands)
    max_act_len = max(len(act) for act in actions)
    
    padded_commands = torch.zeros(len(batch), max_cmd_len, dtype=torch.long)
    padded_actions = torch.zeros(len(batch), max_act_len, dtype=torch.long)
    
    for i, (cmd, act) in enumerate(zip(commands, actions)):
        padded_commands[i, :len(cmd)] = cmd
        padded_actions[i, :len(act)] = act
    
    return padded_commands, padded_actions

def load_scan_data(split_name="addprim_jump", batch_size=32):
    """
    Load SCAN dataset and create data loaders.
    
    Args:
        split_name: SCAN variant to use
        batch_size: Batch size for training
        
    Returns:
        train_loader, test_loader, dataset info
    """
    train_dataset = SCANDataset(split_name=split_name, data_split="train")
    test_dataset = SCANDataset(split_name=split_name, data_split="test")
    
    # Use same vocabularies for both splits
    test_dataset.command_vocab = train_dataset.command_vocab
    test_dataset.action_vocab = train_dataset.action_vocab
    test_dataset.command_to_idx = train_dataset.command_to_idx
    test_dataset.action_to_idx = train_dataset.action_to_idx
    test_dataset.idx_to_command = train_dataset.idx_to_command
    test_dataset.idx_to_action = train_dataset.idx_to_action
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                             shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, 
                            shuffle=False, collate_fn=collate_fn)
    
    dataset_info = {
        'command_vocab_size': len(train_dataset.command_vocab),
        'action_vocab_size': len(train_dataset.action_vocab),
        'train_size': len(train_dataset),
        'test_size': len(test_dataset),
        'command_vocab': train_dataset.command_vocab,
        'action_vocab': train_dataset.action_vocab,
        'command_to_idx': train_dataset.command_to_idx,
        'action_to_idx': train_dataset.action_to_idx,
        'idx_to_command': train_dataset.idx_to_command,
        'idx_to_action': train_dataset.idx_to_action
    }
    
    return train_loader, test_loader, dataset_info

if __name__ == "__main__":
    # Example usage
    print("Loading SCAN dataset...")
    train_loader, test_loader, info = load_scan_data()
    
    print(f"Dataset info:")
    print(f"  Train examples: {info['train_size']}")
    print(f"  Test examples: {info['test_size']}")
    print(f"  Command vocab: {info['command_vocab_size']}")
    print(f"  Action vocab: {info['action_vocab_size']}")
    
    # Show example batch
    for commands, actions in train_loader:
        print(f"\nExample batch shape:")
        print(f"  Commands: {commands.shape}")
        print(f"  Actions: {actions.shape}")
        break