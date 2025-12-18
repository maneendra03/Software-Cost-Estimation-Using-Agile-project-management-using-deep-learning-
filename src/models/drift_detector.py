"""
Cost Drift Detection Module for UA-CLF Framework

This module implements algorithms for detecting concept drift and anomalies
in software cost estimation. Drift detection is crucial for identifying
when the model's predictions become unreliable due to changes in the
underlying data distribution.

Implemented Methods:
1. ADWIN (Adaptive Windowing) - Bifet & Gavalda, 2007
2. Page-Hinkley Test - Sequential change detection
3. Statistical Process Control - Control charts for monitoring

Use Cases:
- Detecting budget overruns early
- Identifying when model needs retraining
- Flagging unusual sprint patterns
- Risk alerting for project managers

Mathematical Foundation:
-----------------------
ADWIN maintains a sliding window W and detects change when:
|μ_W0 - μ_W1| ≥ ε_cut

Where W is split into W0 and W1, and ε_cut is determined by:
ε_cut = √(1/2m × ln(4/δ))

With m = 1/(1/n0 + 1/n1) being the harmonic mean of window sizes.
"""

import logging
from typing import Dict, List, Optional, Tuple, Any, Callable
from collections import deque
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import Tensor

logger = logging.getLogger(__name__)


@dataclass
class DriftAlert:
    """Container for drift detection alerts."""
    timestamp: int
    drift_type: str  # 'warning', 'drift', 'anomaly'
    metric: str
    value: float
    threshold: float
    severity: str  # 'low', 'medium', 'high', 'critical'
    message: str


class ADWIN:
    """
    ADaptive WINdowing algorithm for drift detection.
    
    ADWIN automatically adjusts its window size to detect distributional
    changes in the data stream. It maintains a window of recent observations
    and tests for significant differences between sub-windows.
    
    Algorithm:
    1. Add new element to window
    2. Remove oldest elements while "too old" (significant difference exists)
    3. Return whether a change was detected
    
    The key insight is that ADWIN shrinks the window when drift is detected,
    naturally forgetting old, no-longer-relevant data.
    
    Attributes:
        delta: Confidence parameter (lower = more sensitive)
        max_buckets: Maximum number of buckets per row
        min_window_length: Minimum window size before checking for drift
    """
    
    def __init__(
        self,
        delta: float = 0.05,
        max_buckets: int = 5,
        min_window_length: int = 10,
        min_clock: int = 32
    ):
        """
        Initialize ADWIN detector.
        
        Args:
            delta: Confidence parameter (probability of false alarm)
            max_buckets: Max buckets per row in exponential histogram
            min_window_length: Minimum observations before detecting drift
            min_clock: Minimum time between bucket operations
        """
        self.delta = delta
        self.max_buckets = max_buckets
        self.min_window_length = min_window_length
        self.min_clock = min_clock
        
        # Initialize buckets
        self._reset()
    
    def _reset(self):
        """Reset internal state."""
        self.n_buckets = 0
        self.bucket_sizes: List[List[int]] = []
        self.bucket_totals: List[List[float]] = []
        self.bucket_variances: List[List[float]] = []
        
        self.total = 0.0
        self.variance = 0.0
        self.width = 0
        self.n_detections = 0
    
    def add(self, value: float) -> bool:
        """
        Add a new observation and check for drift.
        
        Args:
            value: New observation to add
            
        Returns:
            True if drift was detected, False otherwise
        """
        # Update statistics
        self.width += 1
        self._insert_element(value)
        
        # Check for drift
        drift_detected = self._detect_change()
        
        if drift_detected:
            self.n_detections += 1
        
        return drift_detected
    
    def _insert_element(self, value: float):
        """Insert element into bucket structure."""
        # Add to first row
        if not self.bucket_sizes:
            self.bucket_sizes.append([])
            self.bucket_totals.append([])
            self.bucket_variances.append([])
        
        self.bucket_sizes[0].append(1)
        self.bucket_totals[0].append(value)
        self.bucket_variances[0].append(0.0)
        
        # Update total statistics
        old_mean = self.total / max(1, self.width - 1)
        self.total += value
        new_mean = self.total / self.width
        self.variance += (value - old_mean) * (value - new_mean)
        
        # Compress buckets if needed
        self._compress_buckets()
    
    def _compress_buckets(self):
        """Compress buckets using exponential histogram."""
        for i in range(len(self.bucket_sizes)):
            if len(self.bucket_sizes[i]) > self.max_buckets + 1:
                # Merge two oldest buckets
                if i + 1 >= len(self.bucket_sizes):
                    self.bucket_sizes.append([])
                    self.bucket_totals.append([])
                    self.bucket_variances.append([])
                
                # Pop two oldest
                n1, n2 = self.bucket_sizes[i][:2]
                t1, t2 = self.bucket_totals[i][:2]
                v1, v2 = self.bucket_variances[i][:2]
                
                # Remove from current level
                self.bucket_sizes[i] = self.bucket_sizes[i][2:]
                self.bucket_totals[i] = self.bucket_totals[i][2:]
                self.bucket_variances[i] = self.bucket_variances[i][2:]
                
                # Create merged bucket at next level
                merged_n = n1 + n2
                merged_t = t1 + t2
                # Combined variance: Var(X ∪ Y) ≈ Var(X) + Var(Y) + correction
                merged_v = v1 + v2 + (n1 * n2 / merged_n) * ((t1/n1 - t2/n2) ** 2)
                
                self.bucket_sizes[i + 1].insert(0, merged_n)
                self.bucket_totals[i + 1].insert(0, merged_t)
                self.bucket_variances[i + 1].insert(0, merged_v)
    
    def _detect_change(self) -> bool:
        """
        Check if a significant change has occurred.
        
        Returns:
            True if change detected
        """
        if self.width < self.min_window_length:
            return False
        
        drift_detected = False
        
        # Try different split points
        n0 = 0
        total0 = 0.0
        
        for i in range(len(self.bucket_sizes) - 1, -1, -1):
            for j in range(len(self.bucket_sizes[i])):
                n0 += self.bucket_sizes[i][j]
                total0 += self.bucket_totals[i][j]
                
                n1 = self.width - n0
                if n1 < 1:
                    continue
                
                total1 = self.total - total0
                
                # Compute means
                mean0 = total0 / n0
                mean1 = total1 / n1
                
                # Compute cut threshold
                m = 1.0 / (1.0/n0 + 1.0/n1)
                delta_prime = self.delta / math.log(self.width)
                epsilon = math.sqrt(1.0 / (2.0 * m) * math.log(4.0 / delta_prime))
                
                if abs(mean0 - mean1) > epsilon:
                    drift_detected = True
                    # Remove old portion
                    self._remove_old_buckets(n0)
                    break
            
            if drift_detected:
                break
        
        return drift_detected
    
    def _remove_old_buckets(self, elements_to_remove: int):
        """Remove oldest elements from window."""
        removed = 0
        
        for i in range(len(self.bucket_sizes) - 1, -1, -1):
            while self.bucket_sizes[i] and removed < elements_to_remove:
                bucket_size = self.bucket_sizes[i][-1]
                
                if removed + bucket_size <= elements_to_remove:
                    # Remove entire bucket
                    self.width -= bucket_size
                    self.total -= self.bucket_totals[i][-1]
                    
                    self.bucket_sizes[i].pop()
                    self.bucket_totals[i].pop()
                    self.bucket_variances[i].pop()
                    
                    removed += bucket_size
                else:
                    break
    
    @property
    def mean(self) -> float:
        """Current mean of the window."""
        return self.total / max(1, self.width)
    
    @property
    def estimation(self) -> float:
        """Estimation of current value (alias for mean)."""
        return self.mean


class PageHinkley:
    """
    Page-Hinkley test for sequential change detection.
    
    Monitors cumulative deviation from the mean and signals drift
    when the deviation exceeds a threshold.
    
    Test statistic:
    m_T = Σ_{t=1}^{T} (x_t - x̄_T - δ)
    M_T = min_{t} m_t
    
    Drift detected when: m_T - M_T > λ
    
    Where:
    - δ: Magnitude of acceptable changes
    - λ: Detection threshold
    
    Attributes:
        delta: Magnitude of change to detect
        threshold: Detection threshold (lambda)
        alpha: Forgetting factor for mean estimation
    """
    
    def __init__(
        self,
        delta: float = 0.005,
        threshold: float = 50,
        alpha: float = 0.9999
    ):
        """
        Initialize Page-Hinkley test.
        
        Args:
            delta: Minimum magnitude of change to detect
            threshold: Detection threshold
            alpha: Forgetting factor for mean (higher = slower adaptation)
        """
        self.delta = delta
        self.threshold = threshold
        self.alpha = alpha
        
        self._reset()
    
    def _reset(self):
        """Reset detector state."""
        self.mean = 0.0
        self.sum = 0.0
        self.min_sum = float('inf')
        self.n = 0
        self.n_detections = 0
    
    def add(self, value: float) -> bool:
        """
        Add observation and check for drift.
        
        Args:
            value: New observation
            
        Returns:
            True if drift detected
        """
        self.n += 1
        
        # Update mean with forgetting
        self.mean = self.alpha * self.mean + (1 - self.alpha) * value
        
        # Update cumulative sum
        self.sum += value - self.mean - self.delta
        self.min_sum = min(self.min_sum, self.sum)
        
        # Check for drift
        if self.sum - self.min_sum > self.threshold:
            self._reset()
            self.n_detections += 1
            return True
        
        return False
    
    @property
    def detection_score(self) -> float:
        """Current detection score (how close to threshold)."""
        return self.sum - self.min_sum


class CostDriftDetector:
    """
    Comprehensive drift detection for software cost estimation.
    
    Combines multiple detection methods and provides high-level
    drift monitoring for cost estimation models.
    
    Monitors:
    - Prediction errors (residuals)
    - Cost variance over time
    - Velocity stability
    - Budget burn rate
    
    Provides:
    - Real-time drift alerts
    - Risk scoring
    - Anomaly detection
    - Trend analysis
    
    Attributes:
        detectors: Dictionary of drift detectors for different metrics
        history: History of observations and alerts
        thresholds: Configurable alert thresholds
    """
    
    def __init__(
        self,
        delta: float = 0.05,
        window_size: int = 20,
        sensitivity: float = 0.1,
        metrics: Optional[List[str]] = None
    ):
        """
        Initialize cost drift detector.
        
        Args:
            delta: Confidence parameter for ADWIN
            window_size: Window size for statistical tests
            sensitivity: Sensitivity factor for thresholds
            metrics: List of metrics to monitor
        """
        self.delta = delta
        self.window_size = window_size
        self.sensitivity = sensitivity
        
        # Default metrics to monitor
        self.metrics = metrics or [
            'prediction_error',
            'effort_variance',
            'velocity',
            'burn_rate'
        ]
        
        # Create detectors for each metric
        self.detectors: Dict[str, ADWIN] = {
            metric: ADWIN(delta=delta) for metric in self.metrics
        }
        
        # Additional statistical monitoring
        self.ph_detectors: Dict[str, PageHinkley] = {
            metric: PageHinkley() for metric in self.metrics
        }
        
        # History tracking
        self.history: Dict[str, List[float]] = {metric: [] for metric in self.metrics}
        self.alerts: List[DriftAlert] = []
        
        # Control chart parameters
        self.control_limits: Dict[str, Tuple[float, float]] = {}
        
        self.timestamp = 0
    
    def add_observation(
        self,
        metric: str,
        value: float
    ) -> Optional[DriftAlert]:
        """
        Add observation for a specific metric.
        
        Args:
            metric: Name of the metric
            value: Observed value
            
        Returns:
            DriftAlert if drift detected, None otherwise
        """
        if metric not in self.metrics:
            logger.warning(f"Unknown metric: {metric}")
            return None
        
        self.timestamp += 1
        self.history[metric].append(value)
        
        # Check ADWIN
        adwin_drift = self.detectors[metric].add(value)
        
        # Check Page-Hinkley
        ph_drift = self.ph_detectors[metric].add(value)
        
        # Check control limits
        control_violation = self._check_control_limits(metric, value)
        
        # Determine alert
        alert = None
        
        if adwin_drift and ph_drift:
            # Both detectors agree - high confidence drift
            alert = DriftAlert(
                timestamp=self.timestamp,
                drift_type='drift',
                metric=metric,
                value=value,
                threshold=self.detectors[metric].mean,
                severity='high',
                message=f"Significant drift detected in {metric}. "
                       f"Both ADWIN and Page-Hinkley tests triggered."
            )
        elif adwin_drift or ph_drift:
            # Single detector triggered - warning
            alert = DriftAlert(
                timestamp=self.timestamp,
                drift_type='warning',
                metric=metric,
                value=value,
                threshold=self.detectors[metric].mean,
                severity='medium',
                message=f"Potential drift in {metric}. "
                       f"{'ADWIN' if adwin_drift else 'Page-Hinkley'} test triggered."
            )
        elif control_violation:
            # Control limit violation
            alert = DriftAlert(
                timestamp=self.timestamp,
                drift_type='anomaly',
                metric=metric,
                value=value,
                threshold=self.control_limits.get(metric, (0, 0))[1],
                severity='low',
                message=f"Control limit violation in {metric}."
            )
        
        if alert:
            self.alerts.append(alert)
            logger.warning(f"Drift Alert: {alert.message}")
        
        return alert
    
    def add_prediction_error(
        self,
        predicted: float,
        actual: float
    ) -> Optional[DriftAlert]:
        """
        Add a prediction error observation.
        
        Args:
            predicted: Predicted value
            actual: Actual value
            
        Returns:
            DriftAlert if drift detected
        """
        error = actual - predicted
        relative_error = abs(error) / max(abs(actual), 1e-6)
        
        return self.add_observation('prediction_error', relative_error)
    
    def add_sprint_data(
        self,
        sprint_data: Dict[str, float]
    ) -> List[DriftAlert]:
        """
        Add complete sprint observation.
        
        Args:
            sprint_data: Dictionary with sprint metrics
            
        Returns:
            List of any drift alerts generated
        """
        alerts = []
        
        # Map sprint data to monitored metrics
        metric_mapping = {
            'effort_variance': sprint_data.get('effort_variance', 0),
            'velocity': sprint_data.get('velocity', 0),
            'burn_rate': sprint_data.get('burn_rate', 0),
        }
        
        for metric, value in metric_mapping.items():
            if metric in self.metrics and value is not None:
                alert = self.add_observation(metric, value)
                if alert:
                    alerts.append(alert)
        
        return alerts
    
    def _check_control_limits(self, metric: str, value: float) -> bool:
        """Check if value violates control limits."""
        if metric not in self.control_limits:
            self._update_control_limits(metric)
        
        if metric in self.control_limits:
            lower, upper = self.control_limits[metric]
            return value < lower or value > upper
        
        return False
    
    def _update_control_limits(self, metric: str):
        """Update control limits based on historical data."""
        if metric not in self.history or len(self.history[metric]) < 10:
            return
        
        data = np.array(self.history[metric])
        mean = np.mean(data)
        std = np.std(data)
        
        # 3-sigma control limits
        self.control_limits[metric] = (
            mean - 3 * std * self.sensitivity,
            mean + 3 * std * self.sensitivity
        )
    
    def compute_risk_score(self) -> float:
        """
        Compute overall risk score based on recent alerts.
        
        Returns:
            Risk score between 0 and 1
        """
        if not self.alerts:
            return 0.0
        
        # Weight recent alerts more heavily
        recent_window = 10
        recent_alerts = self.alerts[-recent_window:]
        
        # Severity weights
        severity_weights = {
            'low': 0.2,
            'medium': 0.5,
            'high': 0.8,
            'critical': 1.0
        }
        
        # Compute weighted score
        score = sum(severity_weights.get(a.severity, 0.5) for a in recent_alerts)
        
        # Normalize to [0, 1]
        max_score = len(recent_alerts) * 1.0  # Max if all critical
        risk_score = min(1.0, score / max(max_score, 1))
        
        return risk_score
    
    def get_drift_summary(self) -> Dict[str, Any]:
        """
        Get summary of drift detection status.
        
        Returns:
            Dictionary with drift summary information
        """
        summary = {
            'total_observations': self.timestamp,
            'total_alerts': len(self.alerts),
            'risk_score': self.compute_risk_score(),
            'metrics_status': {},
            'recent_alerts': self.alerts[-5:] if self.alerts else []
        }
        
        for metric in self.metrics:
            detector = self.detectors[metric]
            summary['metrics_status'][metric] = {
                'current_mean': detector.mean,
                'window_size': detector.width,
                'n_drifts_detected': detector.n_detections,
                'control_limits': self.control_limits.get(metric, None)
            }
        
        return summary
    
    def reset(self, metric: Optional[str] = None):
        """
        Reset detector(s) to initial state.
        
        Args:
            metric: Specific metric to reset, or None for all
        """
        if metric:
            if metric in self.detectors:
                self.detectors[metric] = ADWIN(delta=self.delta)
                self.ph_detectors[metric] = PageHinkley()
                self.history[metric] = []
        else:
            # Reset all
            for m in self.metrics:
                self.detectors[m] = ADWIN(delta=self.delta)
                self.ph_detectors[m] = PageHinkley()
                self.history[m] = []
            
            self.alerts = []
            self.control_limits = {}
            self.timestamp = 0


class AnomalyDetector:
    """
    Anomaly detection for individual sprint observations.
    
    Uses Isolation Forest-inspired approach for detecting
    unusual sprints that may indicate problems.
    """
    
    def __init__(self, contamination: float = 0.1, window_size: int = 50):
        """
        Initialize anomaly detector.
        
        Args:
            contamination: Expected proportion of anomalies
            window_size: Window for computing statistics
        """
        self.contamination = contamination
        self.window_size = window_size
        self.observations: deque = deque(maxlen=window_size)
    
    def add(self, features: np.ndarray) -> Tuple[bool, float]:
        """
        Check if observation is anomalous.
        
        Args:
            features: Feature vector for the observation
            
        Returns:
            Tuple of (is_anomaly, anomaly_score)
        """
        self.observations.append(features)
        
        if len(self.observations) < 10:
            return False, 0.0
        
        # Compute Mahalanobis-like distance
        obs_array = np.array(self.observations)
        mean = np.mean(obs_array, axis=0)
        std = np.std(obs_array, axis=0) + 1e-6
        
        z_score = np.abs((features - mean) / std)
        anomaly_score = np.mean(z_score)
        
        # Determine threshold based on contamination
        all_scores = []
        for obs in self.observations:
            z = np.abs((obs - mean) / std)
            all_scores.append(np.mean(z))
        
        threshold = np.percentile(all_scores, (1 - self.contamination) * 100)
        
        is_anomaly = anomaly_score > threshold
        
        return is_anomaly, anomaly_score


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test ADWIN
    print("Testing ADWIN...")
    adwin = ADWIN(delta=0.01)
    
    # Generate data with drift
    np.random.seed(42)
    normal_data = np.random.normal(10, 1, 100)
    drifted_data = np.random.normal(15, 1, 100)  # Mean shift
    
    drift_points = []
    for i, value in enumerate(np.concatenate([normal_data, drifted_data])):
        if adwin.add(value):
            drift_points.append(i)
            print(f"  ADWIN detected drift at index {i}")
    
    print(f"  Total drift points detected: {len(drift_points)}")
    
    # Test Page-Hinkley
    print("\nTesting Page-Hinkley...")
    ph = PageHinkley(threshold=30)
    
    for i, value in enumerate(np.concatenate([normal_data, drifted_data])):
        if ph.add(value):
            print(f"  Page-Hinkley detected drift at index {i}")
    
    # Test CostDriftDetector
    print("\nTesting CostDriftDetector...")
    detector = CostDriftDetector(delta=0.05)
    
    # Simulate sprint data
    for i in range(50):
        # Normal sprints
        error = np.random.uniform(0.05, 0.15)
        detector.add_observation('prediction_error', error)
    
    for i in range(20):
        # Sprints with increasing errors (simulating drift)
        error = 0.15 + i * 0.02 + np.random.uniform(-0.02, 0.02)
        detector.add_observation('prediction_error', error)
    
    summary = detector.get_drift_summary()
    print(f"  Total observations: {summary['total_observations']}")
    print(f"  Total alerts: {summary['total_alerts']}")
    print(f"  Risk score: {summary['risk_score']:.3f}")
    
    if summary['recent_alerts']:
        print(f"  Most recent alert: {summary['recent_alerts'][-1].message}")
