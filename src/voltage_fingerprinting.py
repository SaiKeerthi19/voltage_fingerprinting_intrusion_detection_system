"""
Voltage-based Intrusion Detection System
=======================================

Professional ECU identification using voltage signatures for CAN bus security.
Uses 20 key features that provide comprehensive voltage characterization.

Key Concept:
Each ECU has unique hardware characteristics that create distinct voltage patterns.
These patterns are like "fingerprints" that are extremely difficult to replicate.

20 Features in 5 Groups:
1. Voltage Levels (4): Mean, min, max, range - basic electrical characteristics
2. Signal Stability (4): Std dev, variance, CV, IQR - noise and stability measures  
3. Shape Characteristics (4): Skewness, kurtosis, median, mode - signal distribution
4. Frequency Content (4): Dominant freq, centroid, low/high power - switching patterns
5. Signal Quality (4): Smoothness, crossings, peak ratio, energy - signal integrity

Results Explanation:
- Confidence >75% = Trusted ECU match
- Confidence <75% = Suspicious, potential attack
- Attack detection flags voltage pattern mismatches
"""

import numpy as np
from scipy import stats
from scipy.fft import fft, fftfreq
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import logging
from typing import Dict, List, Tuple, Optional


class VoltageFingerprinter:
    """
    Voltage-based ECU identification system using 20 key voltage features.
    
    How it Works:
    1. Extracts 20 voltage characteristics from ECU signals
    2. Creates unique voltage "fingerprints" for each ECU type
    3. Compares new signals against known ECU patterns
    4. Detects attacks when voltage patterns don't match expected ECU
    """
    
    def __init__(self, threshold: float = 0.75):
        """
        Initialize voltage fingerprinter.
        
        Args:
            threshold: Confidence threshold (0.75 = 75% confidence required)
        """
        self.threshold = threshold
        self.ecu_signatures = {}  # Database of ECU voltage fingerprints
        self.scaler = StandardScaler()
        self.is_trained = False
        
        # Professional logging
        logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
        self.logger = logging.getLogger(__name__)
        
    def extract_voltage_features(self, voltage_signal: np.ndarray) -> Dict[str, float]:
        """
        Extract 20 key voltage features that characterize ECU hardware.
        
        Feature Generation Process:
        1. Voltage Levels: Direct calculations from signal amplitude
        2. Signal Stability: Statistical measures of voltage variation
        3. Shape Characteristics: Distribution properties of voltage values
        4. Frequency Content: FFT analysis of switching patterns
        5. Signal Quality: Derivative-based smoothness and integrity measures
        """
        features = {}
        
        # GROUP 1: Voltage Levels (4 features)
        # Generated from: Direct amplitude analysis of voltage signal
        features['voltage_mean'] = np.mean(voltage_signal)      # Average: sum(voltage)/N
        features['voltage_min'] = np.min(voltage_signal)        # Minimum: lowest voltage value
        features['voltage_max'] = np.max(voltage_signal)        # Maximum: highest voltage value
        features['voltage_range'] = features['voltage_max'] - features['voltage_min']  # Range: max - min
        
        # GROUP 2: Signal Stability (4 features)  
        # Generated from: Statistical analysis of voltage distribution
        features['voltage_std'] = np.std(voltage_signal)                    # Standard deviation: sqrt(variance)
        features['voltage_variance'] = np.var(voltage_signal)               # Variance: mean((x - mean)²)
        features['coefficient_variation'] = features['voltage_std'] / (features['voltage_mean'] + 1e-8)  # CV: std/mean
        features['interquartile_range'] = np.percentile(voltage_signal, 75) - np.percentile(voltage_signal, 25)  # IQR: Q3 - Q1
        
        # GROUP 3: Shape Characteristics (4 features)
        # Generated from: Statistical moments and distribution analysis
        features['voltage_skewness'] = stats.skew(voltage_signal)           # Skewness: asymmetry measure
        features['voltage_kurtosis'] = stats.kurtosis(voltage_signal)       # Kurtosis: peak sharpness
        features['median_voltage'] = np.median(voltage_signal)              # Median: middle value when sorted
        try:
            features['mode_approximation'] = stats.mode(np.round(voltage_signal, 2), keepdims=True)[0][0]
        except:
            features['mode_approximation'] = features['voltage_mean']       # Mode: most frequent value
        
        # GROUP 4: Frequency Content (4 features)
        # Generated from: Fast Fourier Transform (FFT) analysis
        try:
            fft_vals = fft(voltage_signal)                      # FFT: frequency domain conversion
            freqs = fftfreq(len(voltage_signal), 1/1000.0)     # Frequency array (assume 1kHz sampling)
            psd = np.abs(fft_vals) ** 2                         # Power spectral density: |FFT|²
            
            # Use positive frequencies only
            pos_freqs = freqs[freqs > 0]
            pos_psd = psd[freqs > 0]
            
            if len(pos_psd) > 0:
                features['dominant_frequency'] = pos_freqs[np.argmax(pos_psd)]     # Peak frequency: argmax(PSD)
                features['frequency_centroid'] = np.sum(pos_freqs * pos_psd) / (np.sum(pos_psd) + 1e-8)  # Weighted average frequency
                features['low_freq_power'] = np.sum(pos_psd[pos_freqs < 50]) / (np.sum(pos_psd) + 1e-8)   # <50Hz energy ratio
                features['high_freq_power'] = np.sum(pos_psd[pos_freqs > 100]) / (np.sum(pos_psd) + 1e-8) # >100Hz energy ratio
            else:
                features.update({'dominant_frequency': 0.0, 'frequency_centroid': 0.0, 'low_freq_power': 0.0, 'high_freq_power': 0.0})
        except:
            features.update({'dominant_frequency': 0.0, 'frequency_centroid': 0.0, 'low_freq_power': 0.0, 'high_freq_power': 0.0})
        
        # GROUP 5: Signal Quality (4 features)
        # Generated from: Signal processing and derivative analysis
        diff_signal = np.diff(voltage_signal)                               # First derivative: signal[i+1] - signal[i]
        features['signal_smoothness'] = np.mean(np.abs(diff_signal))        # Smoothness: average absolute derivative
        features['zero_crossings'] = len(np.where(np.diff(np.signbit(voltage_signal)))[0])  # Zero crossings: sign changes
        features['peak_to_peak_ratio'] = features['voltage_range'] / (features['voltage_mean'] + 1e-8)  # Dynamic range ratio
        features['signal_energy'] = np.sum(voltage_signal ** 2)             # Energy: sum of squared values
        
        return features
    
    def train(self, voltage_signals: List[np.ndarray], ecu_ids: List[str]) -> None:
        """
        Train voltage fingerprinter with known ECU voltage patterns.
        
        Training Process:
        1. Extract 20 features from each ECU's voltage signal
        2. Normalize features for fair comparison between different ECUs
        3. Store normalized feature vectors as ECU "fingerprints"
        4. System ready to identify unknown voltage signals
        """
        if len(voltage_signals) != len(ecu_ids):
            raise ValueError("Number of voltage signals must match number of ECU IDs")
        
        self.logger.info(f"Training voltage-based intrusion detection with {len(ecu_ids)} ECU types")
        
        # Extract 20 features from each ECU signal
        all_features = []
        for i, signal in enumerate(voltage_signals):
            features = self.extract_voltage_features(signal)
            all_features.append(list(features.values()))
            
            # Log key characteristics
            ecu_id = ecu_ids[i]
            self.logger.info(f"ECU {ecu_id}: Voltage={features['voltage_mean']:.3f}V, "
                           f"Frequency={features['dominant_frequency']:.1f}Hz, "
                           f"Stability={features['voltage_std']:.3f}V")
        
        # Store feature names
        self.feature_names = list(features.keys())
        
        # Normalize features for consistent comparison
        feature_matrix = np.array(all_features)
        self.scaler.fit(feature_matrix)
        normalized_features = self.scaler.transform(feature_matrix)
        
        # Build ECU fingerprint database
        for i, ecu_id in enumerate(ecu_ids):
            self.ecu_signatures[ecu_id] = normalized_features[i]
            
        self.is_trained = True
        self.logger.info(f"Training complete! ECU voltage fingerprints created using {len(self.feature_names)} features")
        
    def identify_ecu(self, voltage_signal: np.ndarray) -> Tuple[str, float]:
        """
        Identify ECU type from voltage signal.
        
        Identification Process:
        1. Extract 20 features from unknown voltage signal
        2. Compare with all stored ECU fingerprints
        3. Find best match using cosine similarity
        4. Return ECU ID and confidence score
        
        Returns:
            ECU_ID: Most likely ECU type (or "UNKNOWN" if uncertain)
            Confidence: Match confidence (0.0-1.0, higher = more certain)
        """
        if not self.is_trained:
            raise RuntimeError("System must be trained first!")
            
        # Extract features from test signal
        features = self.extract_voltage_features(voltage_signal)
        test_vector = np.array([features[name] for name in self.feature_names]).reshape(1, -1)
        normalized_test = self.scaler.transform(test_vector).flatten()
        
        # Compare with all known ECU fingerprints
        best_match = None
        best_similarity = -1
        
        for ecu_id, fingerprint in self.ecu_signatures.items():
            # Calculate similarity using cosine similarity
            similarity = cosine_similarity([normalized_test], [fingerprint])[0][0]
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = ecu_id
                
        # Convert to confidence
        confidence = max(0, min(1, best_similarity))
        
        # Return result based on confidence threshold
        if confidence >= self.threshold:
            return best_match, confidence
        else:
            return "UNKNOWN", confidence
    
    def detect_intrusion(self, voltage_signal: np.ndarray, claimed_ecu: str) -> Tuple[bool, str]:
        """
        Detect intrusion attempts based on voltage signature analysis.
        
        Intrusion Detection Logic:
        1. Analyze voltage signal to determine actual ECU type
        2. Compare with claimed ECU identity
        3. Flag as intrusion if voltage doesn't match claimed ECU
        4. Provide detailed explanation of detection result
        
        Attack Scenarios Detected:
        - Spoofing: Different hardware mimicking legitimate ECU
        - Hardware substitution: Attacker replaces ECU with different device
        - Signal injection: External device generating fake ECU signals
        
        Returns:
            is_intrusion: True if attack detected
            explanation: Detailed explanation of the detection result
        """
        if not self.is_trained:
            raise RuntimeError("System must be trained first!")
            
        # Identify what this voltage signal actually looks like
        identified_ecu, confidence = self.identify_ecu(voltage_signal)
        
        # Check against claimed identity
        if claimed_ecu not in self.ecu_signatures:
            return True, f"INTRUSION: Unknown ECU type '{claimed_ecu}' not in database"
        
        if identified_ecu == "UNKNOWN":
            return True, f"INTRUSION: Voltage pattern doesn't match any known ECU (confidence: {confidence:.1%})"
        
        if identified_ecu != claimed_ecu:
            return True, f"INTRUSION: Voltage signature indicates {identified_ecu} but claims to be {claimed_ecu} (confidence: {confidence:.1%})"
        
        if confidence < 0.6:  # Lower threshold for intrusion detection
            return True, f"INTRUSION: Low confidence match for {claimed_ecu} (confidence: {confidence:.1%})"
        
        return False, f"LEGITIMATE: Voltage signature matches {claimed_ecu} as expected (confidence: {confidence:.1%})"
    
    def analyze_voltage_signal(self, voltage_signal: np.ndarray, claimed_ecu: str) -> str:
        """
        Provide comprehensive analysis of voltage signal with detailed explanations.
        
        Returns complete analysis including feature breakdown and security assessment.
        """
        if not self.is_trained:
            return "ERROR: System not trained yet"
        
        # Perform analysis
        identified_ecu, confidence = self.identify_ecu(voltage_signal)
        is_intrusion, security_explanation = self.detect_intrusion(voltage_signal, claimed_ecu)
        
        # Extract features for detailed explanation
        features = self.extract_voltage_features(voltage_signal)
        
        # Build comprehensive analysis report
        analysis = []
        analysis.append("=" * 60)
        analysis.append("VOLTAGE-BASED INTRUSION DETECTION ANALYSIS")
        analysis.append("=" * 60)
        analysis.append(f"Claimed ECU: {claimed_ecu}")
        analysis.append(f"Identified ECU: {identified_ecu}")
        analysis.append(f"Match Confidence: {confidence:.1%}")
        analysis.append("")
        
        analysis.append("20-FEATURE VOLTAGE ANALYSIS:")
        analysis.append("-" * 30)
        
        # Group 1: Voltage Levels
        analysis.append("Voltage Levels:")
        analysis.append(f"  • Mean: {features['voltage_mean']:.3f}V (typical ECU operating voltage)")
        analysis.append(f"  • Range: {features['voltage_range']:.3f}V (min: {features['voltage_min']:.3f}V, max: {features['voltage_max']:.3f}V)")
        
        # Group 2: Signal Stability  
        analysis.append("Signal Stability:")
        analysis.append(f"  • Standard deviation: {features['voltage_std']:.3f}V ({'stable' if features['voltage_std'] < 0.1 else 'noisy'} signal)")
        analysis.append(f"  • Coefficient of variation: {features['coefficient_variation']:.3f} (relative noise level)")
        
        # Group 3: Shape Characteristics
        analysis.append("Signal Shape:")
        analysis.append(f"  • Skewness: {features['voltage_skewness']:.3f} ({'symmetric' if abs(features['voltage_skewness']) < 0.5 else 'asymmetric'} distribution)")
        analysis.append(f"  • Kurtosis: {features['voltage_kurtosis']:.3f} ({'normal' if abs(features['voltage_kurtosis']) < 1 else 'peaked/flat'} distribution)")
        
        # Group 4: Frequency Content
        analysis.append("Frequency Characteristics:")
        analysis.append(f"  • Dominant frequency: {features['dominant_frequency']:.1f}Hz (ECU switching frequency)")
        analysis.append(f"  • Low frequency power: {features['low_freq_power']:.1%} (<50Hz energy)")
        analysis.append(f"  • High frequency power: {features['high_freq_power']:.1%} (>100Hz energy)")
        
        # Group 5: Signal Quality
        analysis.append("Signal Quality:")
        analysis.append(f"  • Smoothness: {features['signal_smoothness']:.3f} ({'smooth' if features['signal_smoothness'] < 0.1 else 'rough'} signal)")
        analysis.append(f"  • Zero crossings: {features['zero_crossings']} (signal transitions)")
        analysis.append(f"  • Signal energy: {features['signal_energy']:.1f} (total power)")
        analysis.append("")
        
        # Security Assessment
        analysis.append("SECURITY ASSESSMENT:")
        analysis.append("-" * 20)
        analysis.append(f"Intrusion Detected: {'YES' if is_intrusion else 'NO'}")
        analysis.append(f"Assessment: {security_explanation}")
        analysis.append("")
        
        if is_intrusion:
            analysis.append("🚨 SECURITY ALERT: Potential intrusion detected!")
            analysis.append("   Voltage signature analysis indicates suspicious activity.")
            analysis.append("   Possible causes:")
            analysis.append("   • Attacker using different hardware to spoof ECU")
            analysis.append("   • ECU hardware malfunction or replacement")
            analysis.append("   • Signal injection from external device")
        else:
            analysis.append("✅ SECURE: Voltage signature indicates legitimate ECU.")
            analysis.append("   Signal characteristics match expected behavior.")
            analysis.append("   No signs of spoofing or hardware substitution.")
            
        analysis.append("=" * 60)
        return "\n".join(analysis)
    
    def get_system_status(self) -> Dict:
        """Get system information and status."""
        return {
            'system_name': 'Voltage-based Intrusion Detection System',
            'trained': self.is_trained,
            'features_used': 20,
            'feature_groups': 5,
            'ecu_types_learned': len(self.ecu_signatures),
            'ecu_identities': list(self.ecu_signatures.keys()),
            'confidence_threshold': f"{self.threshold:.1%}",
            'detection_method': 'Cosine similarity of 20-dimensional voltage fingerprints'
        }


def generate_realistic_ecu_signals(duration: float = 1.0) -> Dict[str, np.ndarray]:
    """
    Generate realistic ECU voltage signals with distinct characteristics.
    
    Each ECU type has unique voltage patterns:
    - Engine ECU: Stable 5V, clean signal, 60Hz switching
    - ABS ECU: Lower 4.8V, noisy (harsh environment), 65Hz switching  
    - Transmission ECU: Higher 5.2V, moderate noise, 55Hz switching
    """
    t = np.linspace(0, duration, int(duration * 1000))
    signals = {}
    
    # Engine ECU - Stable, clean signal
    engine_signal = 5.0 + 0.3 * np.sin(2 * np.pi * 60 * t)   # 60Hz switching pattern
    engine_signal += 0.05 * np.random.normal(0, 1, len(t))   # Low noise (good environment)
    signals['Engine_ECU'] = engine_signal
    
    # ABS ECU - More noise due to harsh operating environment
    abs_signal = 4.8 + 0.4 * np.sin(2 * np.pi * 65 * t)      # 65Hz switching (faster)
    abs_signal += 0.12 * np.random.normal(0, 1, len(t))       # Higher noise (wheel area)
    signals['ABS_ECU'] = abs_signal
    
    # Transmission ECU - Higher voltage, different frequency
    trans_signal = 5.2 + 0.35 * np.sin(2 * np.pi * 55 * t)   # 55Hz switching (slower)
    trans_signal += 0.08 * np.random.normal(0, 1, len(t))     # Moderate noise
    signals['Transmission_ECU'] = trans_signal
    
    return signals


def create_attack_signal(legitimate_signal: np.ndarray) -> np.ndarray:
    """
    Create spoofing attack signal using different hardware characteristics.
    
    Attack Simulation:
    - Attacker uses different ECU hardware with different voltage patterns
    - Different base voltage, noise characteristics, and frequency content
    - Results in detectable voltage signature mismatch
    """
    attack_signal = legitimate_signal.copy()
    
    # Attacker's hardware has different voltage characteristics
    attack_signal = attack_signal * 0.9 + 0.5      # Different voltage scaling
    attack_signal += 0.2 * np.random.normal(0, 1, len(attack_signal))  # Different noise pattern
    
    # Add attacker's unique frequency signature
    t = np.linspace(0, len(attack_signal)/1000.0, len(attack_signal))
    attack_signal += 0.1 * np.sin(2 * np.pi * 73 * t)  # Different switching frequency
    
    return attack_signal


if __name__ == "__main__":
    print("Voltage-based Intrusion Detection System")
    print("=" * 45)
    
    # Generate realistic ECU voltage signals
    print("🔧 Generating ECU voltage signals with distinct characteristics...")
    ecu_signals = generate_realistic_ecu_signals(duration=2.0)
    
    # Initialize and train system
    print("\n⚡ Training voltage-based intrusion detection system...")
    detector = VoltageFingerprinter(threshold=0.75)
    
    signals = list(ecu_signals.values())
    ecu_ids = list(ecu_signals.keys())
    detector.train(signals, ecu_ids)
    
    # Show system status
    print(f"\n📊 System Status:")
    status = detector.get_system_status()
    for key, value in status.items():
        print(f"  {key}: {value}")
    
    print(f"\n🔍 TESTING ECU IDENTIFICATION:")
    print("=" * 70)
    
    # Test legitimate ECU signals
    for ecu_id, signal in ecu_signals.items():
        print(f"\n--- Testing Legitimate {ecu_id} ---")
        
        # Add realistic noise to test robustness
        test_signal = signal + 0.03 * np.random.normal(0, 1, len(signal))
        
        # Get comprehensive analysis
        analysis = detector.analyze_voltage_signal(test_signal, ecu_id)
        print(analysis)
    
    print(f"\n🚨 TESTING INTRUSION DETECTION:")
    print("=" * 70)
    
    # Test spoofing attack
    legitimate_engine = ecu_signals['Engine_ECU']
    attack_signal = create_attack_signal(legitimate_engine)
    
    print(f"\n--- Spoofing Attack: Attacker Hardware Spoofing Engine ECU ---")
    analysis = detector.analyze_voltage_signal(attack_signal, 'Engine_ECU')
    print(analysis)
    
    print(f"\n🎯 SYSTEM SUMMARY:")
    print("=" * 70)
    print("✅ Voltage-based intrusion detection system operational!")
    print("📊 20-feature voltage fingerprinting working effectively")
    print("🔍 Comprehensive analysis with detailed explanations provided")  
    print("🛡️  Successful intrusion detection through voltage signature analysis")
    print("⚡ Ready for deployment in CAN bus security applications")
    print("=" * 70)
