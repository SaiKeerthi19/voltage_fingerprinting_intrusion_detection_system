#!/usr/bin/env python3
"""
Generate Fresh Results for Voltage-based Intrusion Detection System
=================================================================

Creates updated visualizations and results for the professional 20-feature
voltage fingerprinting system with comprehensive explanations.
"""

import sys
sys.path.append('src')

import numpy as np
import matplotlib.pyplot as plt
from voltage_fingerprinting import VoltageFingerprinter, generate_realistic_ecu_signals, create_attack_signal
import os

def generate_updated_results():
    """Generate fresh results with the new professional system."""
    print("Generating Fresh Results for Voltage-based Intrusion Detection System")
    print("=" * 70)
    
    # Create results directory
    os.makedirs('updated_results', exist_ok=True)
    
    # Generate ECU signals
    print("🔧 Generating ECU voltage signals...")
    ecu_signals = generate_realistic_ecu_signals(duration=3.0)  # Longer signals for better analysis
    
    # Train the professional system
    print("\n⚡ Training Voltage-based Intrusion Detection System...")
    detector = VoltageFingerprinter(threshold=0.75)
    
    signals = list(ecu_signals.values())
    ecu_ids = list(ecu_signals.keys())
    detector.train(signals, ecu_ids)
    
    # Generate comprehensive results
    results = []
    
    print("\n📊 SYSTEM PERFORMANCE ANALYSIS:")
    print("=" * 50)
    
    # Test each ECU
    for ecu_id, signal in ecu_signals.items():
        print(f"\n--- {ecu_id} Analysis ---")
        
        # Add realistic noise
        test_signal = signal + 0.02 * np.random.normal(0, 1, len(signal))
        
        # Get identification results
        identified_ecu, confidence = detector.identify_ecu(test_signal)
        is_intrusion, explanation = detector.detect_intrusion(test_signal, ecu_id)
        
        # Store results
        result = {
            'ecu_type': ecu_id,
            'identified_as': identified_ecu,
            'confidence': confidence,
            'intrusion_detected': is_intrusion,
            'explanation': explanation
        }
        results.append(result)
        
        print(f"✅ {ecu_id}: Identified as {identified_ecu} ({confidence:.1%} confidence)")
        print(f"   Security: {'INTRUSION' if is_intrusion else 'SECURE'}")
    
    # Test spoofing attack
    print(f"\n🚨 SPOOFING ATTACK TEST:")
    print("=" * 30)
    
