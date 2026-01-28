"""
Device Configuration Module

Automatically detects and configures optimal computational device for ML operations.
Priority: NVIDIA GPU (CUDA) > Apple Silicon (MPS) > CPU
"""

import os
import platform
import warnings
from typing import Dict, Any

warnings.filterwarnings('ignore')


class DeviceConfig:
    """
    Detects and configures optimal device for ML operations
    """
    
    @staticmethod
    def get_device() -> Dict[str, Any]:
        """
        Detect and return optimal device configuration
        
        Returns:
            dict: Device configuration with keys:
                - type: 'cuda'/'mps'/'cpu'
                - device: device object (for PyTorch)
                - name: Human-readable device name
                - xgboost_tree_method: 'gpu_hist'/'hist'/'auto'
                - available_memory: Available device memory in GB (if applicable)
        """
        device_info = {
            'type': 'cpu',
            'device': None,
            'name': 'CPU',
            'xgboost_tree_method': 'hist',
            'available_memory': None
        }
        
        try:
            import torch
            
            # Check for NVIDIA GPU (CUDA)
            if torch.cuda.is_available():
                device_info['type'] = 'cuda'
                device_info['device'] = torch.device('cuda')
                device_info['name'] = torch.cuda.get_device_name(0)
                device_info['xgboost_tree_method'] = 'gpu_hist'
                device_info['available_memory'] = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                return device_info
            
            # Check for Apple Silicon (MPS)
            if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device_info['type'] = 'mps'
                device_info['device'] = torch.device('mps')
                device_info['name'] = f'Apple Silicon ({platform.machine()})'
                device_info['xgboost_tree_method'] = 'hist'  # MPS not directly supported by XGBoost
                return device_info
        
        except ImportError:
            pass
        
        # Default to CPU
        device_info['name'] = f'CPU ({platform.processor() or platform.machine()})'
        return device_info
    
    @staticmethod
    def configure_xgboost(device_info: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Configure XGBoost parameters for optimal device usage
        
        Args:
            device_info: Device configuration dict (if None, will auto-detect)
        
        Returns:
            dict: XGBoost parameters optimized for detected device
        """
        if device_info is None:
            device_info = DeviceConfig.get_device()
        
        xgb_params = {
            'tree_method': device_info['xgboost_tree_method'],
        }
        
        # Optimize n_jobs based on device type
        if device_info['type'] == 'mps':
            # For Apple Silicon, use 75% of cores to prevent system freeze
            import multiprocessing
            cpu_count = multiprocessing.cpu_count()
            optimal_cores = max(1, int(cpu_count * 0.75))
            xgb_params['n_jobs'] = optimal_cores
        else:
            # For CUDA or CPU, use all cores
            xgb_params['n_jobs'] = -1
        
        # Add GPU-specific parameters if using CUDA
        if device_info['type'] == 'cuda':
            xgb_params.update({
                'predictor': 'gpu_predictor',
                'gpu_id': 0,
            })
        
        return xgb_params
    
    @staticmethod
    def print_device_info(device_info: Dict[str, Any] = None) -> None:
        """
        Print detailed device information
        
        Args:
            device_info: Device configuration dict (if None, will auto-detect)
        """
        if device_info is None:
            device_info = DeviceConfig.get_device()
        
        print("\n" + "="*60)
        print("DEVICE CONFIGURATION")
        print("="*60)
        print(f"Device Type:     {device_info['type'].upper()}")
        print(f"Device Name:     {device_info['name']}")
        print(f"XGBoost Method:  {device_info['xgboost_tree_method']}")
        
        if device_info['available_memory']:
            print(f"Available Memory: {device_info['available_memory']:.2f} GB")
        
        # Show core count for MPS
        if device_info['type'] == 'mps':
            import multiprocessing
            cpu_count = multiprocessing.cpu_count()
            optimal_cores = max(1, int(cpu_count * 0.75))
            print(f"CPU Cores:       {cpu_count} (using {optimal_cores} for training)")
            print(f"NOTE: XGBoost on Apple M1 uses optimized CPU 'hist' method")
            print(f"      (Metal/MPS support not yet available in XGBoost)")
        
        print("="*60 + "\n")
    
    @staticmethod
    def get_optimal_batch_size(device_info: Dict[str, Any] = None) -> int:
        """
        Suggest optimal batch size based on available device
        
        Args:
            device_info: Device configuration dict (if None, will auto-detect)
        
        Returns:
            int: Recommended batch size
        """
        if device_info is None:
            device_info = DeviceConfig.get_device()
        
        if device_info['type'] == 'cuda':
            # For GPU, use larger batch sizes
            return 1024
        elif device_info['type'] == 'mps':
            # For Apple Silicon, moderate batch size
            return 512
        else:
            # For CPU, smaller batch size
            return 256
    
    @staticmethod
    def set_random_seeds(seed: int = 42) -> None:
        """
        Set random seeds for reproducibility across all libraries
        
        Args:
            seed: Random seed value
        """
        import random
        import numpy as np
        
        random.seed(seed)
        np.random.seed(seed)
        
        try:
            import torch
            torch.manual_seed(seed)
            
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
        except ImportError:
            pass
        
        # Set environment variable for hash seed
        os.environ['PYTHONHASHSEED'] = str(seed)


def main():
    """
    Test the device configuration
    """
    print("\nTesting Device Configuration...")
    
    # Get device info
    device_info = DeviceConfig.get_device()
    
    # Print detailed info
    DeviceConfig.print_device_info(device_info)
    
    # Get XGBoost configuration
    xgb_config = DeviceConfig.configure_xgboost(device_info)
    print("XGBoost Configuration:")
    for key, value in xgb_config.items():
        print(f"  {key}: {value}")
    
    # Get optimal batch size
    batch_size = DeviceConfig.get_optimal_batch_size(device_info)
    print(f"\nRecommended Batch Size: {batch_size}")
    
    # Set random seeds
    DeviceConfig.set_random_seeds(42)
    print("\nRandom seeds set for reproducibility (seed=42)")


if __name__ == "__main__":
    main()