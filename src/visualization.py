
Creates comprehensive visualizations for voltage-based ECU identification including:
- Voltage signal plots
- Feature distribution analysis
- ECU signature comparisons
- Performance metrics visualization
- Attack detection results

Author: Keerthi (EEP595 Project Team)
"""
"""
Voltage Fingerprinting Visualization Module

Creates comprehensive visualizations for voltage-based ECU identification including:
- Voltage signal plots with detailed explanations
- Feature distribution analysis with interpretations
- ECU signature comparisons showing uniqueness
- Performance metrics with result explanations
- Attack detection results with clear indicators

Plot Explanations:
- Voltage signatures show unique hardware characteristics per ECU
- Frequency analysis reveals ECU switching patterns
- Similarity matrix demonstrates ECU distinctiveness
- Feature importance shows most discriminative voltage characteristics
"""
==========================================

Creates comprehensive visualizations for voltage-based ECU identification including:
- Voltage signal plots
- Feature distribution analysis
- ECU signature comparisons
- Performance metrics visualization
- Attack detection results

Author: Keerthi (EEP595 Project Team)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.fft import fft, fftfreq
import pywt
from typing import Dict, List, Optional
import os
from voltage_fingerprinting import VoltageFingerprinter, voltage_signal_generator
from advanced_voltage_analysis import AdvancedVoltageFingerprinter


class VoltageVisualization:
    """
    Comprehensive visualization suite for voltage fingerprinting analysis
    """
    
    def __init__(self, figsize: tuple = (12, 8), style: str = 'seaborn-v0_8'):
        """Initialize visualization settings"""
        self.figsize = figsize
        plt.style.use('default')  # Use default style
        sns.set_palette("husl")
        
    def plot_voltage_signatures(self, ecu_signals: Dict[str, np.ndarray], 
                               save_path: str = None) -> None:
        """
        Plot voltage signatures for different ECUs
        
        Args:
            ecu_signals: Dictionary mapping ECU IDs to voltage signals
            save_path: Optional path to save the plot
        """
        fig, axes = plt.subplots(len(ecu_signals), 1, figsize=(14, 3*len(ecu_signals)), 
                                sharex=True)
        
        if len(ecu_signals) == 1:
            axes = [axes]
            
        for i, (ecu_id, signal) in enumerate(ecu_signals.items()):
            t = np.linspace(0, len(signal)/1000.0, len(signal))
            
            axes[i].plot(t, signal, linewidth=1.2, alpha=0.8, label=ecu_id)
            axes[i].set_ylabel('Voltage (V)', fontsize=11)
            axes[i].set_title(f'{ecu_id} Voltage Signature', fontsize=12, fontweight='bold')
            axes[i].grid(True, alpha=0.3)
            axes[i].legend()
            
            # Add voltage statistics
            mean_v = np.mean(signal)
            std_v = np.std(signal)
            axes[i].axhline(y=mean_v, color='red', linestyle='--', alpha=0.7, 
                           label=f'Mean: {mean_v:.3f}V')
            axes[i].fill_between(t, mean_v-std_v, mean_v+std_v, alpha=0.2, color='red',
                               label=f'±1σ: {std_v:.3f}V')
        
        axes[-1].set_xlabel('Time (s)', fontsize=11)
        plt.suptitle('ECU Voltage Signatures Comparison', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Voltage signatures plot saved to: {save_path}")
        plt.show()
    
    def plot_frequency_analysis(self, ecu_signals: Dict[str, np.ndarray],
                               sampling_rate: float = 1000.0,
                               save_path: str = None) -> None:
        """
        Plot frequency domain analysis for ECU signals
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        colors = plt.cm.Set1(np.linspace(0, 1, len(ecu_signals)))
        
        for i, (ecu_id, signal) in enumerate(ecu_signals.items()):
            # FFT analysis
            fft_vals = fft(signal)
            freqs = fftfreq(len(signal), 1/sampling_rate)
            psd = np.abs(fft_vals) ** 2
            
            # Only positive frequencies
            pos_mask = freqs > 0
            freqs_pos = freqs[pos_mask]
            psd_pos = psd[pos_mask]
            
            # Power spectral density
            ax1.semilogy(freqs_pos, psd_pos, color=colors[i], alpha=0.8, 
                        linewidth=1.5, label=ecu_id)
            
            # Spectral features
            spectral_centroid = np.sum(freqs_pos * psd_pos) / np.sum(psd_pos)
            ax1.axvline(x=spectral_centroid, color=colors[i], linestyle='--', alpha=0.7)
            
            # Cumulative energy (for spectral rolloff)
            cumsum_psd = np.cumsum(psd_pos)
            normalized_cumsum = cumsum_psd / cumsum_psd[-1]
            ax2.plot(freqs_pos, normalized_cumsum, color=colors[i], 
                    linewidth=1.5, label=f'{ecu_id} (Centroid: {spectral_centroid:.1f} Hz)')
        
        ax1.set_xlabel('Frequency (Hz)')
        ax1.set_ylabel('Power Spectral Density')
        ax1.set_title('ECU Voltage Power Spectral Density', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2.set_xlabel('Frequency (Hz)')
        ax2.set_ylabel('Cumulative Energy (Normalized)')
        ax2.set_title('Spectral Energy Distribution', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.axhline(y=0.85, color='black', linestyle=':', alpha=0.5, label='85% Rolloff')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Frequency analysis plot saved to: {save_path}")
        plt.show()
    
    def plot_feature_importance(self, fingerprinter: VoltageFingerprinter,
                               feature_subset: Optional[List[str]] = None,
                               save_path: str = None) -> None:
        """
        Plot feature importance analysis
        """
        if not hasattr(fingerprinter, 'feature_names'):
            print("Fingerprinter must be trained first to show feature importance")
            return
            
        features = fingerprinter.feature_names
        if feature_subset:
            features = [f for f in features if any(sub in f for sub in feature_subset)]
        
        # Calculate feature variability across ECU signatures
        feature_vars = []
        for feature_name in features:
            try:
                feature_idx = fingerprinter.feature_names.index(feature_name)
                signature_values = [sig[feature_idx] for sig in fingerprinter.ecu_signatures.values()]
                feature_vars.append(np.var(signature_values))
            except:
                feature_vars.append(0.0)
        
        # Sort by importance
        sorted_indices = np.argsort(feature_vars)[-20:]  # Top 20 features
        top_features = [features[i] for i in sorted_indices]
        top_variances = [feature_vars[i] for i in sorted_indices]
        
        fig, ax = plt.subplots(figsize=(12, 8))
        bars = ax.barh(range(len(top_features)), top_variances, alpha=0.7)
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features, fontsize=10)
        ax.set_xlabel('Feature Variance Across ECUs', fontsize=12)
        ax.set_title('Top 20 Most Discriminative Voltage Features', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        # Color bars by feature type
        for i, (bar, feature) in enumerate(zip(bars, top_features)):
            if 'statistical' in feature or any(stat in feature for stat in ['mean', 'std', 'skew', 'kurt', 'percentile']):
                bar.set_color('skyblue')
            elif any(freq in feature for freq in ['spectral', 'frequency', 'fft']):
                bar.set_color('lightcoral')  
            elif any(wav in feature for wav in ['wavelet', 'detail', 'approximation']):
                bar.set_color('lightgreen')
            elif any(adv in feature for adv in ['stft', 'cwt', 'entropy', 'fractal']):
                bar.set_color('gold')
            else:
                bar.set_color('plum')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Feature importance plot saved to: {save_path}")
        plt.show()
    
    def plot_ecu_similarity_matrix(self, fingerprinter: VoltageFingerprinter,
                                  save_path: str = None) -> None:
        """
        Plot ECU signature similarity matrix
        """
        if not fingerprinter.is_fitted:
            print("Fingerprinter must be trained first")
            return
            
        ecu_ids = list(fingerprinter.ecu_signatures.keys())
        n_ecus = len(ecu_ids)
        
        # Calculate similarity matrix
        similarity_matrix = np.zeros((n_ecus, n_ecus))
        
        for i in range(n_ecus):
            for j in range(n_ecus):
                if i == j:
                    similarity_matrix[i, j] = 1.0
                else:
                    try:
                        similarity_matrix[i, j] = fingerprinter.get_signature_similarity(
                            ecu_ids[i], ecu_ids[j])
                    except:
                        # Calculate manually if method fails
                        sig1 = fingerprinter.ecu_signatures[ecu_ids[i]]
                        sig2 = fingerprinter.ecu_signatures[ecu_ids[j]]
                        from sklearn.metrics.pairwise import cosine_similarity
                        similarity_matrix[i, j] = cosine_similarity([sig1], [sig2])[0][0]
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Use a diverging colormap
        im = ax.imshow(similarity_matrix, cmap='RdYlBu_r', vmin=0, vmax=1)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('Cosine Similarity', fontsize=12)
        
        # Set ticks and labels
        ax.set_xticks(range(n_ecus))
        ax.set_yticks(range(n_ecus))
        ax.set_xticklabels(ecu_ids, rotation=45, ha='right')
        ax.set_yticklabels(ecu_ids)
        
        # Add similarity values as text
        for i in range(n_ecus):
            for j in range(n_ecus):
                text = ax.text(j, i, f'{similarity_matrix[i, j]:.3f}',
                             ha="center", va="center", color="black", fontweight='bold')
        
        ax.set_title('ECU Voltage Signature Similarity Matrix', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Similarity matrix plot saved to: {save_path}")
        plt.show()
    
    def plot_attack_detection_results(self, test_results: List[Dict],
                                    save_path: str = None) -> None:
        """
        Plot attack detection performance results
        """
        # Extract data from results
        ecu_names = [result['true_ecu'] for result in test_results]
        predictions = [result['predicted_ecu'] for result in test_results]
        confidences = [result['confidence'] for result in test_results]
        is_attacks = [result['is_attack'] for result in test_results]
        anomaly_flags = [result['is_anomaly'] for result in test_results]
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Confidence distribution
        normal_confs = [conf for conf, attack in zip(confidences, is_attacks) if not attack]
        attack_confs = [conf for conf, attack in zip(confidences, is_attacks) if attack]
        
        ax1.hist(normal_confs, bins=20, alpha=0.7, color='green', label='Normal ECUs', density=True)
        ax1.hist(attack_confs, bins=20, alpha=0.7, color='red', label='Attack Scenarios', density=True)
        ax1.set_xlabel('Confidence Score')
        ax1.set_ylabel('Density')
        ax1.set_title('Confidence Score Distribution: Normal vs Attack', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Detection accuracy by ECU
        unique_ecus = list(set(ecu_names))
        accuracies = []
        for ecu in unique_ecus:
            ecu_results = [(pred, true, attack) for pred, true, attack in 
                          zip(predictions, ecu_names, is_attacks) if true == ecu]
            if ecu_results:
                correct = sum(1 for pred, true, attack in ecu_results 
                             if (pred == true and not attack) or (pred == "unknown" and attack))
                accuracy = correct / len(ecu_results) * 100
                accuracies.append(accuracy)
            else:
                accuracies.append(0)
        
        bars = ax2.bar(range(len(unique_ecus)), accuracies, alpha=0.8)
        ax2.set_xticks(range(len(unique_ecus)))
        ax2.set_xticklabels(unique_ecus, rotation=45, ha='right')
        ax2.set_ylabel('Accuracy (%)')
        ax2.set_title('ECU Identification Accuracy by ECU Type', fontweight='bold')
        ax2.set_ylim(0, 105)
        ax2.grid(True, alpha=0.3)
        
        # Add accuracy values on bars
        for bar, acc in zip(bars, accuracies):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        # 3. Attack detection performance
        attack_detection_data = pd.DataFrame({
            'Attack_Type': ['Normal'] * len([a for a in is_attacks if not a]) +
                          ['Attack'] * len([a for a in is_attacks if a]),
            'Detected_as_Anomaly': [anomaly for anomaly, attack in zip(anomaly_flags, is_attacks) if not attack] +
                                  [anomaly for anomaly, attack in zip(anomaly_flags, is_attacks) if attack]
        })
        
        detection_summary = attack_detection_data.groupby(['Attack_Type', 'Detected_as_Anomaly']).size().unstack(fill_value=0)
        detection_summary.plot(kind='bar', ax=ax3, stacked=True, color=['lightblue', 'orange'])
        ax3.set_title('Attack Detection Performance', fontweight='bold')
        ax3.set_xlabel('Ground Truth')
        ax3.set_ylabel('Count')
        ax3.legend(['Normal', 'Anomaly Detected'], title='Classification')
        ax3.grid(True, alpha=0.3)
        
        # 4. Feature space visualization (PCA of first few features)
        if len(test_results) > 5:
            from sklearn.decomposition import PCA
            
            # Extract feature vectors (use confidence and other available metrics)
            feature_vectors = []
            labels = []
            for result in test_results:
                # Create simple feature vector from available data
                feature_vec = [
                    result['confidence'],
                    1.0 if result['is_anomaly'] else 0.0,
                    hash(result['true_ecu']) % 1000 / 1000.0,  # ECU type encoding
                    1.0 if result['is_attack'] else 0.0
                ]
                feature_vectors.append(feature_vec)
                labels.append('Attack' if result['is_attack'] else 'Normal')
            
            if len(feature_vectors) > 2:
                pca = PCA(n_components=2)
                feature_2d = pca.fit_transform(feature_vectors)
                
                normal_points = feature_2d[[i for i, label in enumerate(labels) if label == 'Normal']]
                attack_points = feature_2d[[i for i, label in enumerate(labels) if label == 'Attack']]
                
                if len(normal_points) > 0:
                    ax4.scatter(normal_points[:, 0], normal_points[:, 1], 
                               c='green', alpha=0.7, s=60, label='Normal ECUs', marker='o')
                if len(attack_points) > 0:
                    ax4.scatter(attack_points[:, 0], attack_points[:, 1], 
                               c='red', alpha=0.7, s=60, label='Attack Scenarios', marker='^')
                
                ax4.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
                ax4.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
                ax4.set_title('Feature Space Visualization (PCA)', fontweight='bold')
                ax4.legend()
                ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Attack detection results plot saved to: {save_path}")
        plt.show()
    
    def plot_wavelet_analysis(self, voltage_signal: np.ndarray, ecu_name: str,
                             wavelet: str = 'db4', levels: int = 5,
                             save_path: str = None) -> None:
        """
        Plot wavelet decomposition analysis
        """
        fig, axes = plt.subplots(levels + 2, 1, figsize=(14, 2*(levels + 2)))
        
        # Original signal
        t = np.linspace(0, len(voltage_signal)/1000.0, len(voltage_signal))
        axes[0].plot(t, voltage_signal, 'b-', linewidth=1)
        axes[0].set_title(f'{ecu_name} - Original Voltage Signal', fontweight='bold')
        axes[0].set_ylabel('Voltage (V)')
        axes[0].grid(True, alpha=0.3)
        
        try:
            # Wavelet decomposition
            coeffs = pywt.wavedec(voltage_signal, wavelet, level=levels)
            
            # Plot approximation and details
            for i, coeff in enumerate(coeffs):
                t_coeff = np.linspace(0, len(voltage_signal)/1000.0, len(coeff))
                
                if i == 0:
                    axes[i+1].plot(t_coeff, coeff, 'g-', linewidth=1)
                    axes[i+1].set_title(f'Approximation (A{levels})', fontweight='bold')
                    axes[i+1].set_ylabel('Amplitude')
                else:
                    axes[i+1].plot(t_coeff, coeff, 'r-', linewidth=1)
                    axes[i+1].set_title(f'Detail D{levels-i+1}', fontweight='bold')
                    axes[i+1].set_ylabel('Amplitude')
                
                axes[i+1].grid(True, alpha=0.3)
                
                # Add energy information
                energy = np.sum(coeff ** 2)
                axes[i+1].text(0.02, 0.95, f'Energy: {energy:.2f}', 
                              transform=axes[i+1].transAxes, 
                              bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        
        except Exception as e:
            axes[1].text(0.5, 0.5, f'Wavelet analysis failed: {e}', 
                        transform=axes[1].transAxes, ha='center', va='center')
        
        axes[-1].set_xlabel('Time (s)')
        plt.suptitle(f'Wavelet Decomposition Analysis - {ecu_name}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Wavelet analysis plot saved to: {save_path}")
        plt.show()
    
    def generate_comprehensive_report(self, output_dir: str = "results") -> None:
        """
        Generate complete visualization report
        """
        os.makedirs(output_dir, exist_ok=True)
        print("Generating comprehensive voltage fingerprinting visualization report...")
        
        # 1. Generate sample ECU data
        ecu_params = {
            'Engine_ECU': {
                'base_voltage': 5.0, 'noise_level': 0.05, 
                'main_frequency': 60.0, 'harmonics': [2, 3],
                'pulse_width': 0.3, 'pulse_frequency': 10.0
            },
            'ABS_ECU': {
                'base_voltage': 4.8, 'noise_level': 0.12,
                'main_frequency': 65.0, 'harmonics': [3, 5],
                'pulse_width': 0.2, 'pulse_frequency': 12.0
            },
            'Transmission_ECU': {
                'base_voltage': 5.2, 'noise_level': 0.08,
                'main_frequency': 55.0, 'harmonics': [2, 4],
                'pulse_width': 0.4, 'pulse_frequency': 8.0
            }
        }
        
        ecu_signals = voltage_signal_generator(ecu_params, duration=2.0)
        
        # 2. Generate voltage signature plots
        self.plot_voltage_signatures(ecu_signals, 
                                   save_path=os.path.join(output_dir, "voltage_signatures.png"))
        
        # 3. Generate frequency analysis
        self.plot_frequency_analysis(ecu_signals,
                                   save_path=os.path.join(output_dir, "frequency_analysis.png"))
        
        # 4. Train fingerprinter and show similarity
        fingerprinter = VoltageFingerprinter(threshold=0.7)
        signals = list(ecu_signals.values())
        ecu_ids = list(ecu_signals.keys())
        fingerprinter.train(signals, ecu_ids)
        
        self.plot_ecu_similarity_matrix(fingerprinter,
                                      save_path=os.path.join(output_dir, "similarity_matrix.png"))
        
        # 5. Feature importance analysis
        self.plot_feature_importance(fingerprinter,
                                   save_path=os.path.join(output_dir, "feature_importance.png"))
        
        # 6. Wavelet analysis for each ECU
        for ecu_id, signal in ecu_signals.items():
            self.plot_wavelet_analysis(signal, ecu_id,
                                     save_path=os.path.join(output_dir, f"wavelet_{ecu_id}.png"))
        
        # 7. Generate attack simulation results
        test_results = []
        
        # Test normal signals
        for ecu_id, signal in ecu_signals.items():
            noisy_signal = signal + 0.05 * np.random.normal(0, 1, len(signal))
            predicted_ecu, confidence = fingerprinter.predict(noisy_signal)
            is_anomaly, anomaly_conf = fingerprinter.detect_anomaly(noisy_signal, ecu_id)
            
            test_results.append({
                'true_ecu': ecu_id,
                'predicted_ecu': predicted_ecu,
                'confidence': confidence,
                'is_attack': False,
                'is_anomaly': is_anomaly
            })
        
        # Test attack scenarios
        attack_params = {
            'Spoofed_Engine': {
                'base_voltage': 4.5, 'noise_level': 0.2,
                'main_frequency': 70.0, 'harmonics': [2, 5]
            }
        }
        attack_signals = voltage_signal_generator(attack_params, duration=2.0)
        
        for ecu_id, signal in attack_signals.items():
            predicted_ecu, confidence = fingerprinter.predict(signal)
            is_anomaly, anomaly_conf = fingerprinter.detect_anomaly(signal, 'Engine_ECU')
            
            test_results.append({
                'true_ecu': ecu_id,
                'predicted_ecu': predicted_ecu,
                'confidence': confidence,
                'is_attack': True,
                'is_anomaly': is_anomaly
            })
        
        self.plot_attack_detection_results(test_results,
                                         save_path=os.path.join(output_dir, "attack_detection_performance.png"))
        
        print(f"Complete visualization report generated in: {output_dir}/")
        print("Generated plots:")
        print("  - voltage_signatures.png")
        print("  - frequency_analysis.png") 
        print("  - similarity_matrix.png")
        print("  - feature_importance.png")
        print("  - wavelet_[ECU_NAME].png")
        print("  - attack_detection_performance.png")


if __name__ == "__main__":
    print("Voltage Fingerprinting Visualization Generator")
    
    # Create visualizer
    visualizer = VoltageVisualization()
    
    # Generate comprehensive report
    visualizer.generate_comprehensive_report(output_dir="results")
    
    print("\nVisualization generation complete!")
