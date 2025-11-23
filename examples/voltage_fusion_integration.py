
Demonstrates how Keerthi's voltage fingerprinting module integrates 
with the existing deep learning and fusion components.

Author: Keerthi (EEP595 Project Team)
Usage: python voltage_fusion_integration.py
"""
"""
Integration Example: Voltage Fingerprinting with Fusion Layer

Demonstrates how the voltage fingerprinting module integrates 
with deep learning and fusion components.

Usage: python voltage_fusion_integration.py
"""
===========================================================

Demonstrates how Keerthi's voltage fingerprinting module integrates 
with the existing deep learning and fusion components.

Author: Keerthi (EEP595 Project Team)
Usage: python voltage_fusion_integration.py
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
from voltage_fingerprinting import VoltageFingerprinter, voltage_signal_generator
from dataset_loader import CANDatasetLoader


class FusionIntegrationDemo:
    """
    Demonstrates integration between voltage fingerprinting and fusion layer.
    """
    
    def __init__(self):
        self.voltage_fingerprinter = VoltageFingerprinter(threshold=0.7)
        self.dataset_loader = CANDatasetLoader()
        
    def prepare_voltage_data(self):
        """Prepare voltage training data."""
        print("Preparing voltage training data...")
        
        # ECU parameters for different vehicle components
        ecu_params = {
            'ECU_Engine': {
                'base_voltage': 5.0, 'noise_level': 0.05, 
                'main_frequency': 60.0, 'harmonics': [2, 3],
                'pulse_width': 0.3, 'pulse_frequency': 10.0
            },
            'ECU_Transmission': {
                'base_voltage': 5.2, 'noise_level': 0.08,
                'main_frequency': 55.0, 'harmonics': [2, 4],
                'pulse_width': 0.4, 'pulse_frequency': 8.0
            },
            'ECU_Brake': {
                'base_voltage': 4.8, 'noise_level': 0.12,
                'main_frequency': 65.0, 'harmonics': [3, 5],
                'pulse_width': 0.2, 'pulse_frequency': 12.0
            },
            'ECU_Airbag': {
                'base_voltage': 5.1, 'noise_level': 0.06,
                'main_frequency': 50.0, 'harmonics': [2, 3, 4],
                'pulse_width': 0.5, 'pulse_frequency': 15.0
            }
        }
        
        # Generate training signals (multiple samples per ECU)
        all_signals = []
        all_labels = []
        
        for ecu_id, params in ecu_params.items():
            for sample in range(5):  # 5 samples per ECU
                signals = voltage_signal_generator(
                    {ecu_id: params}, 
                    duration=2.0, 
                    sampling_rate=1000.0
                )
                all_signals.append(signals[ecu_id])
                all_labels.append(ecu_id)
                
        return all_signals, all_labels
    
    def train_voltage_model(self):
        """Train the voltage fingerprinting model."""
        print("Training voltage fingerprinting model...")
        
        signals, labels = self.prepare_voltage_data()
        self.voltage_fingerprinter.train(signals, labels)
        
        print(f"Training completed. Model info: {self.voltage_fingerprinter.get_model_info()}")
        
    def simulate_fusion_pipeline(self):
        """
        Simulate the complete fusion pipeline with voltage and deep learning components.
        """
        print("\n=== Fusion Pipeline Simulation ===")
        
        # Simulate incoming CAN bus data
        test_scenarios = [
            {'name': 'Normal Engine ECU', 'ecu_id': 'ECU_Engine', 'attack': False},
            {'name': 'Normal Brake ECU', 'ecu_id': 'ECU_Brake', 'attack': False},
            {'name': 'Spoofed Engine ECU', 'ecu_id': 'ECU_Spoofed', 'attack': True},
            {'name': 'Transmission with Anomaly', 'ecu_id': 'ECU_Transmission', 'attack': True}
        ]
        
        for scenario in test_scenarios:
            print(f"\n--- Testing: {scenario['name']} ---")
            
            # Generate test voltage signal
            if scenario['ecu_id'] == 'ECU_Spoofed':
                # Create spoofed signal (different characteristics)
                ecu_params = {
                    'ECU_Spoofed': {
                        'base_voltage': 4.5, 'noise_level': 0.15,  # Different characteristics
                        'main_frequency': 70.0, 'harmonics': [2, 5]
                    }
                }
            else:
                # Use normal ECU parameters but add some variation
                base_params = {
                    'ECU_Engine': {'base_voltage': 5.0, 'noise_level': 0.05, 'main_frequency': 60.0},
                    'ECU_Transmission': {'base_voltage': 5.2, 'noise_level': 0.08, 'main_frequency': 55.0},
                    'ECU_Brake': {'base_voltage': 4.8, 'noise_level': 0.12, 'main_frequency': 65.0}
                }
                ecu_params = {scenario['ecu_id']: base_params.get(scenario['ecu_id'], base_params['ECU_Engine'])}
                
                # Add anomaly if specified
                if scenario['attack']:
                    ecu_params[scenario['ecu_id']]['noise_level'] *= 3  # Increase noise significantly
                    
            # Generate voltage signal
            signals = voltage_signal_generator(ecu_params, duration=1.0)
            test_signal = signals[scenario['ecu_id']]
            
            # 1. Voltage Fingerprinting Analysis
            claimed_ecu = scenario['ecu_id'].replace('_Spoofed', '')  # Remove spoofed suffix for claim
            predicted_ecu, voltage_confidence = self.voltage_fingerprinter.predict(test_signal)
            is_anomaly, anomaly_confidence = self.voltage_fingerprinter.detect_anomaly(
                test_signal, claimed_ecu if claimed_ecu in self.voltage_fingerprinter.ecu_signatures else 'ECU_Engine'
            )
            
            print(f"Voltage Analysis:")
            print(f"  Predicted ECU: {predicted_ecu}")
            print(f"  Confidence: {voltage_confidence:.3f}")
            print(f"  Anomaly detected: {is_anomaly}")
            print(f"  Anomaly confidence: {anomaly_confidence:.3f}")
            
            # 2. Simulate Deep Learning Component Results
            # (In real implementation, this would come from CNN/LSTM models)
            dl_prediction = 1 if scenario['attack'] else 0  # 1 = attack, 0 = normal
            dl_confidence = np.random.uniform(0.7, 0.95) if scenario['attack'] else np.random.uniform(0.8, 0.98)
            
            print(f"Deep Learning Analysis:")
            print(f"  Attack prediction: {dl_prediction}")
            print(f"  Confidence: {dl_confidence:.3f}")
            
            # 3. Fusion Layer Decision
            # Simple weighted fusion (in real system, this would use trained fusion model)
            voltage_score = 1.0 if (predicted_ecu == "unknown" or is_anomaly) else 0.0
            dl_score = dl_prediction
            
            # Weighted average fusion
            voltage_weight = 0.6  # Voltage fingerprinting weight
            dl_weight = 0.4       # Deep learning weight
            
            fused_score = voltage_weight * voltage_score + dl_weight * dl_score
            fused_confidence = voltage_weight * anomaly_confidence + dl_weight * dl_confidence
            
            final_decision = "ATTACK" if fused_score > 0.5 else "NORMAL"
            
            print(f"Fusion Layer Decision:")
            print(f"  Final decision: {final_decision}")
            print(f"  Fused score: {fused_score:.3f}")
            print(f"  Fused confidence: {fused_confidence:.3f}")
            
            # Evaluation
            ground_truth = "ATTACK" if scenario['attack'] else "NORMAL"
            correct = final_decision == ground_truth
            print(f"  Ground truth: {ground_truth}")
            print(f"  Correct: {correct} ✓" if correct else f"  Correct: {correct} ✗")
    
    def demonstrate_api_integration(self):
        """
        Demonstrate the API that the fusion layer would use.
        """
        print("\n=== API Integration Demo ===")
        
        # This shows the standardized interface for the fusion layer
        print("Voltage Fingerprinting API for Fusion Layer:")
        print("1. predict(voltage_signal) -> (ecu_id, confidence)")
        print("2. detect_anomaly(voltage_signal, claimed_ecu) -> (is_anomaly, confidence)")
        print("3. get_model_info() -> model_metadata")
        
        # Example API usage
        test_signal = np.random.normal(5.0, 0.1, 1000)  # Mock voltage signal
        
        try:
            # API call 1: ECU identification
            ecu_id, conf = self.voltage_fingerprinter.predict(test_signal)
            print(f"\nAPI Response 1 - ECU ID: {ecu_id}, Confidence: {conf:.3f}")
            
            # API call 2: Anomaly detection
            is_anomaly, anomaly_conf = self.voltage_fingerprinter.detect_anomaly(test_signal, 'ECU_Engine')
            print(f"API Response 2 - Anomaly: {is_anomaly}, Confidence: {anomaly_conf:.3f}")
            
            # API call 3: Model information
            model_info = self.voltage_fingerprinter.get_model_info()
            print(f"API Response 3 - Model Info: {model_info}")
            
        except Exception as e:
            print(f"API Error: {e}")
    
    def run_complete_demo(self):
        """Run complete demonstration."""
        print("Voltage Fingerprinting Integration Demo")
        print("=" * 50)
        
        # Train the voltage model
        self.train_voltage_model()
        
        # Simulate fusion pipeline
        self.simulate_fusion_pipeline()
        
        # Demonstrate API integration
        self.demonstrate_api_integration()
        
        print("\n" + "=" * 50)
        print("Demo completed successfully!")
        print("This demonstrates Keerthi's voltage fingerprinting module")
        print("ready for integration with the team's deep learning and fusion components.")


if __name__ == "__main__":
    demo = FusionIntegrationDemo()
    demo.run_complete_demo()
