#!/usr/bin/env python3
"""
Enhanced CAN Traffic Generator with Voltage Fingerprinting Data
==============================================================

Generates CAN traffic and corresponding voltage signatures for ECU fingerprinting.
Combines CAN message generation with voltage characteristic simulation.

Author: Keerthi (EEP595 Project Team)
Usage: python generate_can_traffic.py --duration 60 --attack spoofing --voltage-output
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pandas as pd
import time
import random
import argparse
import logging
from typing import List, Dict, Tuple
from enum import Enum
import json
from voltage_fingerprinting import VoltageFingerprinter, voltage_signal_generator

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class AttackType(Enum):
    """Types of CAN bus attacks"""
    NORMAL = "normal"
    SPOOFING = "spoofing"
    DOS = "dos"
    FUZZING = "fuzzing"
    REPLAY = "replay"
    MASQUERADE = "masquerade"


class EnhancedCANTrafficGenerator:
    """
    Enhanced CAN traffic generator with voltage fingerprinting capabilities.
    Generates both CAN messages and corresponding voltage characteristics.
    """
    
    def __init__(self, interface: str = 'vcan0'):
        """
        Initialize enhanced CAN traffic generator
        
        Args:
            interface: CAN interface name (virtual or real)
        """
        self.interface = interface
        
        # ECU definitions with voltage characteristics
        self.ecu_configs = {
            0x100: {  # Engine Control Unit
                'name': "Engine_ECU",
                'voltage_params': {
                    'base_voltage': 5.0, 'noise_level': 0.05, 
                    'main_frequency': 60.0, 'harmonics': [2, 3],
                    'pulse_width': 0.3, 'pulse_frequency': 10.0
                }
            },
            0x200: {  # Transmission Control
                'name': "Transmission_ECU", 
                'voltage_params': {
                    'base_voltage': 5.2, 'noise_level': 0.08,
                    'main_frequency': 55.0, 'harmonics': [2, 4],
                    'pulse_width': 0.4, 'pulse_frequency': 8.0
                }
            },
            0x300: {  # ABS Control
                'name': "ABS_ECU",
                'voltage_params': {
                    'base_voltage': 4.8, 'noise_level': 0.12,
                    'main_frequency': 65.0, 'harmonics': [3, 5],
                    'pulse_width': 0.2, 'pulse_frequency': 12.0
                }
            },
            0x400: {  # Airbag Control
                'name': "Airbag_ECU",
                'voltage_params': {
                    'base_voltage': 5.1, 'noise_level': 0.06,
                    'main_frequency': 50.0, 'harmonics': [2, 3, 4],
                    'pulse_width': 0.5, 'pulse_frequency': 15.0
                }
            },
            0x500: {  # Climate Control
                'name': "Climate_ECU",
                'voltage_params': {
                    'base_voltage': 4.9, 'noise_level': 0.09,
                    'main_frequency': 58.0, 'harmonics': [2, 3],
                    'pulse_width': 0.35, 'pulse_frequency': 9.0
                }
            }
        }
        
        # Message and voltage history
        self.can_message_history = []
        self.voltage_data_history = []
        self.max_history = 100
        
    def generate_normal_can_message(self, can_id: int, timestamp: float) -> Dict:
        """Generate a normal CAN message with metadata"""
        ecu_config = self.ecu_configs.get(can_id, self.ecu_configs[0x100])
        
        # Generate realistic data based on ECU type
        if can_id == 0x100:  # Engine
            data = [
                random.randint(20, 80),   # RPM (scaled)
                random.randint(70, 95),   # Temperature
                random.randint(0, 100),   # Throttle position
                random.randint(0, 50),    # Load
                0, 0, 0, 0
            ]
        elif can_id == 0x200:  # Transmission
            data = [
                random.randint(1, 6),     # Gear
                random.randint(0, 1),     # P/R/N/D
                random.randint(0, 120),   # Speed
                random.randint(0, 100),   # Torque
                0, 0, 0, 0
            ]
        elif can_id == 0x300:  # ABS
            wheel_speed = random.randint(0, 200)
            data = [
                random.randint(0, 1),     # ABS active
                wheel_speed + random.randint(-5, 5),  # FL wheel
                wheel_speed + random.randint(-5, 5),  # FR wheel  
                wheel_speed + random.randint(-5, 5),  # RL wheel
                wheel_speed + random.randint(-5, 5),  # RR wheel
                0, 0, 0
            ]
        else:
            data = [random.randint(0, 255) for _ in range(8)]
        
        return {
            'timestamp': timestamp,
            'can_id': can_id,
            'ecu_name': ecu_config['name'],
            'data': data,
            'dlc': 8,
            'label': 'normal'
        }
    
    def generate_attack_message(self, attack_type: AttackType, timestamp: float) -> Dict:
        """Generate attack CAN message"""
        if attack_type == AttackType.SPOOFING:
            # Use legitimate ID but with wrong ECU characteristics
            can_id = random.choice(list(self.ecu_configs.keys()))
            data = [0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00]  # Suspicious pattern
            ecu_name = "SPOOFED_" + self.ecu_configs[can_id]['name']
            
        elif attack_type == AttackType.DOS:
            # High priority message flood
            can_id = random.randint(0x000, 0x0FF)
            data = [random.randint(0, 255) for _ in range(8)]
            ecu_name = "DOS_FLOOD"
            
        elif attack_type == AttackType.FUZZING:
            # Random invalid message
            can_id = random.randint(0x000, 0x7FF)
            data = [random.randint(0, 255) for _ in range(random.randint(0, 8))]
            ecu_name = "FUZZING_ATTACK"
            
        elif attack_type == AttackType.REPLAY:
            if self.can_message_history:
                # Replay old message
                old_msg = random.choice(self.can_message_history[-50:])
                return {
                    'timestamp': timestamp,
                    'can_id': old_msg['can_id'],
                    'ecu_name': "REPLAYED_" + old_msg['ecu_name'],
                    'data': old_msg['data'],
                    'dlc': old_msg['dlc'],
                    'label': 'replay'
                }
            else:
                # Fallback to spoofing if no history
                return self.generate_attack_message(AttackType.SPOOFING, timestamp)
                
        elif attack_type == AttackType.MASQUERADE:
            # Valid format but wrong ECU signature
            can_id = random.choice(list(self.ecu_configs.keys()))
            # Use data pattern from different ECU
            different_ecu = random.choice([id for id in self.ecu_configs.keys() if id != can_id])
            temp_msg = self.generate_normal_can_message(different_ecu, timestamp)
            data = temp_msg['data']
            ecu_name = "MASQUERADE_" + self.ecu_configs[can_id]['name']
        else:
            # Default to normal
            return self.generate_normal_can_message(random.choice(list(self.ecu_configs.keys())), timestamp)
        
        return {
            'timestamp': timestamp,
            'can_id': can_id,
            'ecu_name': ecu_name,
            'data': data,
            'dlc': len(data),
            'label': attack_type.value
        }
    
    def generate_voltage_signature(self, can_message: Dict, duration: float = 0.01) -> np.ndarray:
        """
        Generate voltage signature corresponding to CAN message.
        
        Args:
            can_message: CAN message dictionary
            duration: Voltage capture duration in seconds
            
        Returns:
            Voltage signal array
        """
        can_id = can_message['can_id']
        ecu_name = can_message['ecu_name']
        
        # Check if this is an attack (modify voltage characteristics)
        if any(attack_type in ecu_name for attack_type in ['SPOOFED', 'DOS', 'FUZZING', 'REPLAYED', 'MASQUERADE']):
            # Attack scenario - use modified voltage characteristics
            if 'SPOOFED' in ecu_name or 'MASQUERADE' in ecu_name:
                # Spoofed ECU has different voltage signature
                voltage_params = {
                    'base_voltage': 4.5 + random.uniform(-0.2, 0.2),
                    'noise_level': 0.15 + random.uniform(0, 0.05),
                    'main_frequency': 70.0 + random.uniform(-5, 5),
                    'harmonics': [2, 5, 7]  # Different harmonic pattern
                }
            elif 'DOS' in ecu_name:
                # DoS attack creates voltage instability
                base_ecu = self.ecu_configs.get(can_id, list(self.ecu_configs.values())[0])
                voltage_params = base_ecu['voltage_params'].copy()
                voltage_params['noise_level'] *= 2.5  # Much higher noise
                voltage_params['main_frequency'] += random.uniform(-10, 10)
            elif 'FUZZING' in ecu_name:
                # Fuzzing creates erratic voltage
                voltage_params = {
                    'base_voltage': random.uniform(3.0, 6.0),
                    'noise_level': random.uniform(0.2, 0.5),
                    'main_frequency': random.uniform(30, 100),
                    'harmonics': [random.randint(2, 8) for _ in range(random.randint(1, 4))]
                }
            else:
                # Default attack characteristics
                voltage_params = {
                    'base_voltage': 4.5, 'noise_level': 0.2,
                    'main_frequency': 75.0, 'harmonics': [2, 4]
                }
        else:
            # Normal operation - use ECU's characteristic voltage
            ecu_config = self.ecu_configs.get(can_id)
            if ecu_config:
                voltage_params = ecu_config['voltage_params'].copy()
                # Add small random variation to simulate real-world conditions
                voltage_params['base_voltage'] += random.uniform(-0.05, 0.05)
                voltage_params['noise_level'] += random.uniform(-0.01, 0.01)
            else:
                # Unknown ECU - create generic signature
                voltage_params = {
                    'base_voltage': 5.0, 'noise_level': 0.1,
                    'main_frequency': 60.0, 'harmonics': [2, 3]
                }
        
        # Generate voltage signal
        temp_ecu_id = ecu_name.replace('SPOOFED_', '').replace('DOS_', '').replace('FUZZING_', '').replace('REPLAYED_', '').replace('MASQUERADE_', '')
        voltage_signals = voltage_signal_generator(
            {temp_ecu_id: voltage_params}, 
            duration=duration, 
            sampling_rate=1000.0
        )
        
        return voltage_signals[temp_ecu_id]
    
    def generate_traffic_with_voltage(self, duration: int, attack_type: AttackType = AttackType.NORMAL, 
                                    attack_rate: float = 0.1, message_rate: int = 100,
                                    voltage_output: bool = True) -> Tuple[List[Dict], List[Dict]]:
        """
        Generate CAN traffic with corresponding voltage data
        
        Args:
            duration: Duration in seconds
            attack_type: Type of attack to inject
            attack_rate: Proportion of attack messages (0.0 to 1.0)
            message_rate: Messages per second
            voltage_output: Generate voltage data
            
        Returns:
            Tuple of (can_messages, voltage_data)
        """
        logger.info(f"Starting enhanced traffic generation: {attack_type.value} for {duration}s")
        logger.info(f"Message rate: {message_rate}/s, Attack rate: {attack_rate*100}%")
        if voltage_output:
            logger.info("Voltage fingerprinting data generation: ENABLED")
        
        can_messages = []
        voltage_data = []
        
        start_time = time.time()
        message_count = 0
        attack_count = 0
        
        try:
            while time.time() - start_time < duration:
                current_timestamp = time.time() - start_time
                
                # Determine if this should be an attack message
                is_attack = random.random() < attack_rate and attack_type != AttackType.NORMAL
                
                if is_attack:
                    # Generate attack message
                    if attack_type == AttackType.DOS:
                        # DoS generates multiple messages
                        for i in range(random.randint(3, 8)):
                            msg = self.generate_attack_message(attack_type, current_timestamp + i*0.001)
                            can_messages.append(msg)
                            
                            # Generate corresponding voltage signature
                            if voltage_output:
                                voltage_sig = self.generate_voltage_signature(msg)
                                voltage_entry = {
                                    'timestamp': msg['timestamp'],
                                    'can_id': msg['can_id'],
                                    'ecu_name': msg['ecu_name'],
                                    'voltage_signal': voltage_sig,
                                    'label': msg['label']
                                }
                                voltage_data.append(voltage_entry)
                            
                            attack_count += 1
                    else:
                        msg = self.generate_attack_message(attack_type, current_timestamp)
                        can_messages.append(msg)
                        
                        # Generate corresponding voltage signature
                        if voltage_output:
                            voltage_sig = self.generate_voltage_signature(msg)
                            voltage_entry = {
                                'timestamp': msg['timestamp'],
                                'can_id': msg['can_id'],
                                'ecu_name': msg['ecu_name'],
                                'voltage_signal': voltage_sig,
                                'label': msg['label']
                            }
                            voltage_data.append(voltage_entry)
                        
                        attack_count += 1
                else:
                    # Generate normal message
                    can_id = random.choice(list(self.ecu_configs.keys()))
                    msg = self.generate_normal_can_message(can_id, current_timestamp)
                    can_messages.append(msg)
                    
                    # Generate corresponding voltage signature
                    if voltage_output:
                        voltage_sig = self.generate_voltage_signature(msg)
                        voltage_entry = {
                            'timestamp': msg['timestamp'],
                            'can_id': msg['can_id'],
                            'ecu_name': msg['ecu_name'],
                            'voltage_signal': voltage_sig,
                            'label': msg['label']
                        }
                        voltage_data.append(voltage_entry)
                    
                    # Store in history for replay attacks
                    self.can_message_history.append(msg)
                    if len(self.can_message_history) > self.max_history:
                        self.can_message_history.pop(0)
                
                message_count += 1
                
                # Control message rate
                time.sleep(1.0 / message_rate)
                
        except KeyboardInterrupt:
            logger.info("Traffic generation interrupted by user")
        
        elapsed = time.time() - start_time
        logger.info(f"Enhanced traffic generation complete:")
        logger.info(f"  CAN messages: {len(can_messages)}")
        logger.info(f"  Voltage samples: {len(voltage_data)}")
        logger.info(f"  Attack messages: {attack_count}")
        logger.info(f"  Duration: {elapsed:.2f}s")
        
        return can_messages, voltage_data
    
    def generate_normal_can_message(self, can_id: int, timestamp: float) -> Dict:
        """Generate a normal CAN message"""
        ecu_config = self.ecu_configs[can_id]
        
        # Generate realistic data based on ECU type
        if can_id == 0x100:  # Engine
            data = [
                random.randint(20, 80),   # RPM (scaled)
                random.randint(70, 95),   # Temperature
                random.randint(0, 100),   # Throttle position
                random.randint(0, 50),    # Load
                0, 0, 0, 0
            ]
        elif can_id == 0x200:  # Transmission
            data = [
                random.randint(1, 6),     # Gear
                random.randint(0, 1),     # Mode
                random.randint(0, 120),   # Speed
                random.randint(0, 100),   # Torque
                0, 0, 0, 0
            ]
        elif can_id == 0x300:  # ABS
            wheel_speed = random.randint(0, 200)
            data = [
                random.randint(0, 1),     # ABS active
                wheel_speed + random.randint(-5, 5),  # Wheel speeds
                wheel_speed + random.randint(-5, 5),
                wheel_speed + random.randint(-5, 5),
                wheel_speed + random.randint(-5, 5),
                0, 0, 0
            ]
        else:
            data = [random.randint(0, 255) for _ in range(8)]
        
        return {
            'timestamp': timestamp,
            'can_id': can_id,
            'ecu_name': ecu_config['name'],
            'data': data,
            'dlc': 8,
            'label': 'normal'
        }
    
    def generate_attack_message(self, attack_type: AttackType, timestamp: float) -> Dict:
        """Generate attack CAN message"""
        if attack_type == AttackType.SPOOFING:
            can_id = random.choice(list(self.ecu_configs.keys()))
            data = [0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00]
            ecu_name = "SPOOFED_" + self.ecu_configs[can_id]['name']
            
        elif attack_type == AttackType.DOS:
            can_id = random.randint(0x000, 0x0FF)
            data = [random.randint(0, 255) for _ in range(8)]
            ecu_name = "DOS_FLOOD"
            
        elif attack_type == AttackType.FUZZING:
            can_id = random.randint(0x000, 0x7FF)
            data = [random.randint(0, 255) for _ in range(random.randint(1, 8))]
            ecu_name = "FUZZING_ATTACK"
            
        elif attack_type == AttackType.REPLAY:
            if self.can_message_history:
                old_msg = random.choice(self.can_message_history[-20:])
                return {
                    'timestamp': timestamp,
                    'can_id': old_msg['can_id'],
                    'ecu_name': "REPLAYED_" + old_msg['ecu_name'],
                    'data': old_msg['data'],
                    'dlc': old_msg['dlc'],
                    'label': 'replay'
                }
            else:
                return self.generate_attack_message(AttackType.SPOOFING, timestamp)
                
        elif attack_type == AttackType.MASQUERADE:
            can_id = random.choice(list(self.ecu_configs.keys()))
            # Use data from different ECU type
            different_id = random.choice([id for id in self.ecu_configs.keys() if id != can_id])
            temp_msg = self.generate_normal_can_message(different_id, timestamp)
            data = temp_msg['data']
            ecu_name = "MASQUERADE_" + self.ecu_configs[can_id]['name']
        else:
            return self.generate_normal_can_message(random.choice(list(self.ecu_configs.keys())), timestamp)
        
        return {
            'timestamp': timestamp,
            'can_id': can_id,
            'ecu_name': ecu_name,
            'data': data,
            'dlc': len(data) if isinstance(data, list) else 8,
            'label': attack_type.value
        }
    
    def save_data(self, can_messages: List[Dict], voltage_data: List[Dict], 
                  output_dir: str = "../data") -> None:
        """Save generated CAN and voltage data"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save CAN messages
        can_df = pd.DataFrame(can_messages)
        can_output_path = os.path.join(output_dir, "generated_can_messages.csv")
        can_df.to_csv(can_output_path, index=False)
        logger.info(f"CAN messages saved to: {can_output_path}")
        
        # Save voltage data (flatten voltage signals for CSV)
        if voltage_data:
            voltage_records = []
            for entry in voltage_data:
                # Create one record per voltage sample
                voltage_signal = entry['voltage_signal']
                for i, voltage_value in enumerate(voltage_signal):
                    voltage_records.append({
                        'timestamp': entry['timestamp'] + i/1000.0,  # 1kHz sampling
                        'voltage': voltage_value,
                        'can_id': entry['can_id'],
                        'ecu_name': entry['ecu_name'],
                        'label': entry['label'],
                        'sample_index': i
                    })
            
            voltage_df = pd.DataFrame(voltage_records)
            voltage_output_path = os.path.join(output_dir, "generated_voltage_data.csv")
            voltage_df.to_csv(voltage_output_path, index=False)
            logger.info(f"Voltage data saved to: {voltage_output_path}")
            
        # Save metadata
        metadata = {
            'generation_time': time.strftime('%Y-%m-%d %H:%M:%S'),
            'total_can_messages': len(can_messages),
            'total_voltage_samples': len(voltage_data),
            'ecu_configs': {str(k): v for k, v in self.ecu_configs.items()},
            'attack_scenarios': [attack.value for attack in AttackType]
        }
        
        metadata_path = os.path.join(output_dir, "generation_metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"Metadata saved to: {metadata_path}")


def demonstrate_voltage_fingerprinting(can_messages: List[Dict], voltage_data: List[Dict]) -> None:
    """
    Demonstrate voltage fingerprinting on generated data
    """
    logger.info("=== Voltage Fingerprinting Demonstration ===")
    
    if not voltage_data:
        logger.warning("No voltage data available for fingerprinting demo")
        return
    
    # Initialize voltage fingerprinter
    fingerprinter = VoltageFingerprinter(threshold=0.6)
    
    # Prepare training data (normal ECUs only)
    normal_voltage_data = [entry for entry in voltage_data if entry['label'] == 'normal']
    
    if len(normal_voltage_data) < 3:
        logger.warning("Insufficient normal voltage data for training")
        return
    
    # Group by ECU for training
    ecu_groups = {}
    for entry in normal_voltage_data[:50]:  # Use first 50 normal samples
        ecu_name = entry['ecu_name']
        if ecu_name not in ecu_groups:
            ecu_groups[ecu_name] = []
        ecu_groups[ecu_name].append(entry['voltage_signal'])
    
    # Train the fingerprinter
    training_signals = []
    training_labels = []
    for ecu_name, signals in ecu_groups.items():
        if len(signals) >= 2:  # Need at least 2 samples per ECU
            for signal in signals[:5]:  # Use up to 5 samples per ECU
                training_signals.append(signal)
                training_labels.append(ecu_name)
    
    if len(training_signals) < 3:
        logger.warning("Insufficient training data for voltage fingerprinting")
        return
    
    logger.info(f"Training voltage fingerprinter with {len(training_signals)} samples")
    fingerprinter.train(training_signals, training_labels)
    
    # Test on various scenarios
    test_scenarios = normal_voltage_data[50:60] + [entry for entry in voltage_data if entry['label'] != 'normal'][:10]
    
    results = {
        'correct_identifications': 0,
        'total_tests': 0,
        'anomaly_detections': 0,
        'attack_detections': 0
    }
    
    logger.info("\n--- Voltage Fingerprinting Results ---")
    for entry in test_scenarios[:10]:  # Test first 10
        voltage_signal = entry['voltage_signal']
        true_ecu = entry['ecu_name']
        is_attack = entry['label'] != 'normal'
        
        # ECU identification
        predicted_ecu, confidence = fingerprinter.predict(voltage_signal)
        
        # Anomaly detection
        claimed_ecu = true_ecu.replace('SPOOFED_', '').replace('DOS_', '').replace('FUZZING_', '').replace('REPLAYED_', '').replace('MASQUERADE_', '')
        is_anomaly, anomaly_conf = fingerprinter.detect_anomaly(voltage_signal, claimed_ecu)
        
        # Evaluation
        correct_id = (predicted_ecu.replace('_ECU', '') in true_ecu) if predicted_ecu != "unknown" else not is_attack
        if correct_id:
            results['correct_identifications'] += 1
        if is_anomaly:
            results['anomaly_detections'] += 1
        if is_attack and (predicted_ecu == "unknown" or is_anomaly):
            results['attack_detections'] += 1
            
        results['total_tests'] += 1
        
        logger.info(f"True: {true_ecu:<20} | Predicted: {predicted_ecu:<15} | Conf: {confidence:.3f} | Anomaly: {is_anomaly} ({anomaly_conf:.3f})")
    
    # Summary
    accuracy = results['correct_identifications'] / results['total_tests'] * 100
    attack_detection_rate = results['attack_detections'] / max(1, len([e for e in test_scenarios[:10] if e['label'] != 'normal'])) * 100
    
    logger.info(f"\n--- Performance Summary ---")
    logger.info(f"Identification Accuracy: {accuracy:.1f}%")
    logger.info(f"Attack Detection Rate: {attack_detection_rate:.1f}%")
    logger.info(f"Anomalies Detected: {results['anomaly_detections']}/{results['total_tests']}")


def main():
    parser = argparse.ArgumentParser(description='Enhanced CAN traffic generator with voltage fingerprinting')
    parser.add_argument('--interface', default='vcan0', help='CAN interface (default: vcan0)')
    parser.add_argument('--duration', type=int, default=30, help='Duration in seconds (default: 30)')
    parser.add_argument('--attack', choices=[a.value for a in AttackType], default='normal',
                        help='Attack type (default: normal)')
    parser.add_argument('--attack-rate', type=float, default=0.1,
                        help='Attack message rate 0.0-1.0 (default: 0.1)')
    parser.add_argument('--message-rate', type=int, default=50,
                        help='Messages per second (default: 50)')
    parser.add_argument('--voltage-output', action='store_true',
                        help='Generate voltage fingerprinting data')
    parser.add_argument('--demo', action='store_true',
                        help='Run voltage fingerprinting demonstration')
    
    args = parser.parse_args()
    
    # Create generator
    generator = EnhancedCANTrafficGenerator(interface=args.interface)
    
    try:
        # Generate traffic with voltage data
        attack_type = AttackType(args.attack)
        can_messages, voltage_data = generator.generate_traffic_with_voltage(
            duration=args.duration,
            attack_type=attack_type,
            attack_rate=args.attack_rate,
            message_rate=args.message_rate,
            voltage_output=args.voltage_output
        )
        
        # Save data
        generator.save_data(can_messages, voltage_data)
        
        # Run voltage fingerprinting demonstration if requested
        if args.demo and voltage_data:
            demonstrate_voltage_fingerprinting(can_messages, voltage_data)
            
    except Exception as e:
        logger.error(f"Error during traffic generation: {e}")
        raise


if __name__ == "__main__":
    main()
