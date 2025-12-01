"""
Generate Raw Voltage Data for ECU Types
======================================

Simple script to generate raw voltage measurements for different ECU types
and save to CSV files for analysis.
"""

import numpy as np
import pandas as pd
import os

def generate_raw_voltage_data():
    """Generate raw voltage data for different ECU types"""
    
    # ECU voltage characteristics - Extended dataset
    ecu_types = {
        'Engine_ECU': {'voltage': 5.0, 'noise': 0.05, 'freq': 60.0},
        'ABS_ECU': {'voltage': 4.8, 'noise': 0.12, 'freq': 65.0},
        'Transmission_ECU': {'voltage': 5.2, 'noise': 0.08, 'freq': 55.0},
        'Airbag_ECU': {'voltage': 5.1, 'noise': 0.06, 'freq': 50.0},
        'Climate_ECU': {'voltage': 4.9, 'noise': 0.09, 'freq': 58.0},
        'BCM_ECU': {'voltage': 4.95, 'noise': 0.07, 'freq': 62.0},
    }
    
    # Generate 5000 voltage samples per ECU (5 seconds at 1kHz) 
    duration = 5.0
    sampling_rate = 1000.0
    samples_per_ecu = 10  # Generate 10 different signal variations per ECU
    
    all_data = []
    
    for ecu_name, params in ecu_types.items():
        print(f"Generating data for {ecu_name}...")
        
        # Generate multiple signal variations per ECU
        for sample_set in range(samples_per_ecu):
            # Create time vector for this sample set
            t = np.linspace(sample_set * duration, (sample_set + 1) * duration, int(duration * sampling_rate))
            
            # Get ECU parameters with slight variations
            base_voltage = params['voltage'] + np.random.uniform(-0.05, 0.05)  # ±50mV variation
            noise_level = params['noise'] + np.random.uniform(-0.01, 0.01)     # Noise variation
            frequency = params['freq'] + np.random.uniform(-2.0, 2.0)         # ±2Hz variation
            
            # Create realistic voltage pattern
            voltage_signal = base_voltage + 0.3 * np.sin(2 * np.pi * frequency * t)
            voltage_signal += noise_level * np.random.normal(0, 1, len(t))
            
            # Create data records
            for i, voltage in enumerate(voltage_signal):
                all_data.append({
                    'sample_id': sample_set * len(t) + i,
                    'time': t[i],
                    'voltage': voltage,
                    'ecu_type': ecu_name,
                    'sample_set': sample_set,
                    'base_voltage': base_voltage,
                    'noise_level': noise_level,
                    'frequency': frequency
                })
    
    # Save to CSV
    df = pd.DataFrame(all_data)
    df.to_csv('../data/raw_voltage_data.csv', index=False)
    
    print(f"Generated {len(all_data)} raw voltage samples")
    print(f"ECU types: {list(ecu_types.keys())}")
    print(f"Saved to: data/raw_voltage_data.csv")
    
    # Create summary file
    summary = {
        'total_samples': len(all_data),
        'ecu_types': len(ecu_types),
        'samples_per_ecu': len(t),
        'sampling_rate': sampling_rate,
        'duration': duration
    }
    
    with open('data/data_summary.txt', 'w') as f:
        f.write("RAW VOLTAGE DATA SUMMARY\n")
        f.write("=" * 24 + "\n")
        for key, value in summary.items():
            f.write(f"{key}: {value}\n")
    
    return df

if __name__ == "__main__":
    generate_raw_voltage_data()
