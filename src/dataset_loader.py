"""
Dataset Loader for CAN Bus Intrusion Detection
=============================================

This module handles loading and preprocessing of various CAN bus datasets including:
- CANMAP Voltage Dataset (voltage traces for ECU fingerprinting)
- ROAD CAN IDS Dataset (CAN message logs with attack labels)
- Custom voltage data formats

Features:
- Automatic dataset detection and loading
- Data validation and preprocessing
- Train/validation/test splitting
- Attack scenario simulation
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Dict, List, Tuple, Optional, Union
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pickle
import json


class CANDatasetLoader:
    """
    Comprehensive dataset loader for CAN bus intrusion detection.
    
    Supports multiple dataset formats and provides preprocessing utilities
    for both voltage fingerprinting and deep learning models.
    """
    
    def __init__(self, data_dir: str = "data"):
        """Initialize dataset loader with data directory."""
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        # Create subdirectories for different dataset types
        (self.data_dir / "raw").mkdir(exist_ok=True)
        (self.data_dir / "processed").mkdir(exist_ok=True)
        (self.data_dir / "canmap_voltage").mkdir(exist_ok=True)
        (self.data_dir / "road_can_ids").mkdir(exist_ok=True)
        
        # Configure logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Label encoders for consistent encoding
        self.label_encoders = {}
        
    def load_canmap_voltage_dataset(self) -> Optional[pd.DataFrame]:
        """Load CANMAP voltage dataset with automatic format detection."""
        voltage_dir = self.data_dir / "raw" / "canmap_voltage"
        
        if not voltage_dir.exists():
            self.logger.warning(f"CANMAP voltage directory not found: {voltage_dir}")
            return None
            
        # Look for common voltage data file formats
        voltage_files = list(voltage_dir.glob("*.csv")) + list(voltage_dir.glob("*.txt"))
        
        if not voltage_files:
            self.logger.warning("No voltage data files found")
            return None
            
        all_data = []
        
        for file_path in voltage_files:
            try:
                self.logger.info(f"Loading voltage data from {file_path}")
                
                # Try different loading methods based on file format
                if file_path.suffix == '.csv':
                    df = pd.read_csv(file_path)
                else:  # txt or other formats
                    try:
                        df = pd.read_csv(file_path, sep=',')
                        if df.shape[1] == 1:
                            df = pd.read_csv(file_path, sep='\t')
                        if df.shape[1] == 1:
                            df = pd.read_csv(file_path, sep=' ')
                    except:
                        df = pd.read_csv(file_path, sep=' ', header=None)
                
                # Add file information
                df['source_file'] = file_path.stem
                all_data.append(df)
                
            except Exception as e:
                self.logger.error(f"Failed to load {file_path}: {e}")
                continue
                
        if not all_data:
            return None
            
        # Combine all data
        combined_df = pd.concat(all_data, ignore_index=True)
        
        # Standardize column names if needed
        if combined_df.columns[0] == 0:  # No headers
            if combined_df.shape[1] >= 2:
                combined_df.columns = ['voltage', 'timestamp'] + [f'col_{i}' for i in range(2, combined_df.shape[1])]
            else:
                combined_df.columns = ['voltage']
                
        self.logger.info(f"Loaded CANMAP voltage data: {combined_df.shape[0]} samples")
        return combined_df
    
    def load_road_dataset(self) -> Optional[pd.DataFrame]:
        """Load ROAD CAN IDS dataset with standardized column mapping."""
        road_dir = self.data_dir / "raw" / "road_can_ids"
        
        if not road_dir.exists():
            self.logger.warning(f"ROAD dataset directory not found: {road_dir}")
            return None
            
        # Look for CAN message files
        can_files = list(road_dir.glob("*.csv")) + list(road_dir.glob("*.txt"))
        
        if not can_files:
            self.logger.warning("No ROAD CAN files found")
            return None
            
        all_data = []
        
        for file_path in can_files:
            try:
                self.logger.info(f"Loading CAN data from {file_path}")
                df = pd.read_csv(file_path)
                
                # Standardize common CAN message columns
                column_mapping = {
                    'can_id': 'CAN_ID', 'id': 'CAN_ID',
                    'timestamp': 'Timestamp', 'time': 'Timestamp',
                    'data': 'Data', 'dlc': 'DLC',
                    'label': 'Label', 'attack': 'Label'
                }
                
                df = df.rename(columns=column_mapping)
                df['source_file'] = file_path.stem
                all_data.append(df)
                
            except Exception as e:
                self.logger.error(f"Failed to load {file_path}: {e}")
                continue
                
        if not all_data:
            return None
            
        combined_df = pd.concat(all_data, ignore_index=True)
        self.logger.info(f"Loaded ROAD CAN data: {combined_df.shape[0]} messages")
        return combined_df
    
    def preprocess_voltage_data(self, df: pd.DataFrame, 
                              window_size: int = 1000,
                              overlap: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        """Preprocess voltage data into analysis windows."""
        if 'voltage' not in df.columns:
            raise ValueError("DataFrame must contain 'voltage' column")
            
        # Group by ECU or source file
        if 'ecu_id' in df.columns:
            group_col = 'ecu_id'
        elif 'source_file' in df.columns:
            group_col = 'source_file'
        else:
            df['group'] = 'default'
            group_col = 'group'
            
        voltage_windows = []
        labels = []
        
        step_size = int(window_size * (1 - overlap))
        
        for group_id, group_data in df.groupby(group_col):
            voltage_signal = group_data['voltage'].values
            
            # Create overlapping windows
            for i in range(0, len(voltage_signal) - window_size + 1, step_size):
                window = voltage_signal[i:i + window_size]
                if len(window) == window_size:
                    voltage_windows.append(window)
                    labels.append(group_id)
                    
        return np.array(voltage_windows), np.array(labels)
    
    def preprocess_can_data(self, df: pd.DataFrame, 
                           sequence_length: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """Preprocess CAN messages into sequences for deep learning."""
        if 'CAN_ID' not in df.columns:
            raise ValueError("DataFrame must contain 'CAN_ID' column")
            
        # Convert CAN ID to numeric if it's hex
        if df['CAN_ID'].dtype == 'object':
            df['CAN_ID'] = df['CAN_ID'].apply(lambda x: int(x, 16) if isinstance(x, str) else x)
            
        # Parse data field if it exists
        if 'Data' in df.columns:
            df['Data_Length'] = df['Data'].apply(lambda x: len(str(x)) if pd.notna(x) else 0)
            df['Data_Hash'] = df['Data'].apply(lambda x: hash(str(x)) % 1000 if pd.notna(x) else 0)
        else:
            df['Data_Length'] = 0
            df['Data_Hash'] = 0
            
        # Select features for sequence modeling
        feature_cols = ['CAN_ID', 'Data_Length', 'Data_Hash']
        if 'DLC' in df.columns:
            feature_cols.append('DLC')
            
        # Create sequences
        sequences = []
        sequence_labels = []
        
        # Sort by timestamp if available
        if 'Timestamp' in df.columns:
            df = df.sort_values('Timestamp')
            
        features = df[feature_cols].values
        
        # Create sequences of CAN messages
        for i in range(len(features) - sequence_length + 1):
            sequence = features[i:i + sequence_length]
            sequences.append(sequence)
            
            # Label based on attack presence in sequence
            if 'Label' in df.columns:
                seq_labels = df['Label'].iloc[i:i + sequence_length]
                is_attack = seq_labels.apply(lambda x: 'attack' in str(x).lower() or '1' in str(x)).any()
                sequence_labels.append(1 if is_attack else 0)
            else:
                sequence_labels.append(0)  # Default to normal
                
        return np.array(sequences), np.array(sequence_labels)
    
    def split_data(self, X: np.ndarray, y: np.ndarray, 
                   test_size: float = 0.2, val_size: float = 0.1, 
                   random_state: int = 42) -> Dict[str, np.ndarray]:
        """Split data into train/validation/test sets."""
        # First split: train+val and test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Second split: train and val
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, 
            random_state=random_state, stratify=y_temp
        )
        
        return {
            'X_train': X_train, 'y_train': y_train,
            'X_val': X_val, 'y_val': y_val,
            'X_test': X_test, 'y_test': y_test
        }
    
    def create_sample_data(self) -> None:
        """Create sample voltage and CAN data for testing."""
        self.logger.info("Creating sample data for testing")
        
        # Sample ECU voltage parameters
        ecu_configs = {
            'ECU_Engine': {'base_voltage': 5.0, 'noise_level': 0.05, 'main_frequency': 60.0},
            'ECU_Transmission': {'base_voltage': 5.2, 'noise_level': 0.08, 'main_frequency': 55.0},
            'ECU_Brake': {'base_voltage': 4.8, 'noise_level': 0.12, 'main_frequency': 65.0}
        }
        
        # Generate sample voltage data
        sample_data = []
        sampling_rate = 1000.0
        duration = 5.0
        
        for ecu_id, config in ecu_configs.items():
            t = np.linspace(0, duration, int(duration * sampling_rate))
            
            # Generate voltage signal
            base_voltage = config['base_voltage']
            signal_data = base_voltage * np.ones_like(t)
            signal_data += 0.5 * np.sin(2 * np.pi * config['main_frequency'] * t)
            signal_data += config['noise_level'] * np.random.normal(0, 1, len(t))
            
            # Create DataFrame records
            for i, voltage in enumerate(signal_data):
                sample_data.append({
                    'voltage': voltage,
                    'timestamp': t[i],
                    'ecu_id': ecu_id,
                    'sampling_rate': sampling_rate
                })
                
        # Save sample data
        df = pd.DataFrame(sample_data)
        output_path = self.data_dir / "raw" / "canmap_voltage" / "sample_voltage_data.csv"
        df.to_csv(output_path, index=False)
        self.logger.info(f"Sample voltage data created: {output_path}")
        
        # Create sample CAN message data
        can_sample_data = []
        for i in range(1000):
            can_sample_data.append({
                'Timestamp': i * 0.01,
                'CAN_ID': np.random.choice([0x123, 0x456, 0x789]),
                'DLC': 8,
                'Data': f"{np.random.randint(0, 255):02X}" * 8,
                'Label': np.random.choice(['normal', 'attack'], p=[0.9, 0.1])
            })
            
        can_df = pd.DataFrame(can_sample_data)
        can_output_path = self.data_dir / "raw" / "road_can_ids" / "sample_can_data.csv"
        can_df.to_csv(can_output_path, index=False)
        self.logger.info(f"Sample CAN data created: {can_output_path}")


if __name__ == "__main__":
    # Example usage
    print("Dataset Loader Test")
    
    loader = CANDatasetLoader("data")
    loader.create_sample_data()
    
    voltage_df = loader.load_canmap_voltage_dataset()
    if voltage_df is not None:
        print(f"Voltage data shape: {voltage_df.shape}")
        X_voltage, y_voltage = loader.preprocess_voltage_data(voltage_df)
        print(f"Voltage windows: {X_voltage.shape}, Labels: {y_voltage.shape}")
