"""
Roofline analysis module.
Determines if workload is memory-bound or compute-bound.
"""

import math
from typing import Dict, Any


class RooflineAnalyzer:
    """Performs roofline model analysis."""
    
    def __init__(self, device_props):
        """
        Args:
            device_props: torch.cuda.device_properties object
        """
        self.device_props = device_props
        
    def analyze(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        """
        Perform roofline analysis.
        
        Returns:
            Dictionary with roofline analysis results
        """
        peak_tflops = metrics['peak_tflops']
        peak_bandwidth_gb_s = metrics['peak_bandwidth_gb_s']
        arithmetic_intensity = metrics['arithmetic_intensity']
        achieved_tflops = metrics['achieved_tflops']
        achieved_bandwidth_gb_s = metrics['achieved_bandwidth_gb_s']
        
        # Calculate ridge point (where compute and memory bound intersect)
        # Ridge point = Peak FLOPS / Peak Bandwidth
        # Units: (TFLOPS) / (GB/s) = (10^12 FLOP/s) / (10^9 B/s) = 1000 FLOP/B
        ridge_point = (peak_tflops * 1e12) / (peak_bandwidth_gb_s * 1e9)  # FLOP/Byte
        
        # Determine if memory-bound or compute-bound
        is_memory_bound = arithmetic_intensity < ridge_point
        is_compute_bound = arithmetic_intensity >= ridge_point
        
        # Calculate performance relative to roofline
        if is_memory_bound:
            # Performance limited by memory bandwidth
            # Attainable FLOPS = Arithmetic Intensity × Bandwidth
            attainable_tflops = (arithmetic_intensity * peak_bandwidth_gb_s * 1e9) / 1e12
            performance_vs_roofline_pct = (achieved_tflops / attainable_tflops * 100) if attainable_tflops > 0 else 0
        else:
            # Performance limited by compute
            attainable_tflops = peak_tflops
            performance_vs_roofline_pct = (achieved_tflops / peak_tflops * 100) if peak_tflops > 0 else 0
        
        # Distance from roofline (how far below optimal)
        distance_from_roof_pct = 100 - performance_vs_roofline_pct
        
        # Analyze bandwidth efficiency
        bandwidth_efficiency = (achieved_bandwidth_gb_s / peak_bandwidth_gb_s * 100) if peak_bandwidth_gb_s > 0 else 0
        
        # Analyze compute efficiency
        compute_efficiency = (achieved_tflops / peak_tflops * 100) if peak_tflops > 0 else 0
        
        # Determine limiting factor
        if is_memory_bound:
            limiting_factor = "Memory Bandwidth"
            bottleneck_severity = self._classify_severity(bandwidth_efficiency)
        else:
            limiting_factor = "Compute Throughput"
            bottleneck_severity = self._classify_severity(compute_efficiency)
        
        # Calculate how much headroom exists
        if is_memory_bound:
            headroom_pct = 100 - bandwidth_efficiency
        else:
            headroom_pct = 100 - compute_efficiency
        
        return {
            'ridge_point': ridge_point,
            'arithmetic_intensity': arithmetic_intensity,
            'is_memory_bound': is_memory_bound,
            'is_compute_bound': is_compute_bound,
            'limiting_factor': limiting_factor,
            'attainable_tflops': attainable_tflops,
            'achieved_tflops': achieved_tflops,
            'performance_vs_roofline_pct': performance_vs_roofline_pct,
            'distance_from_roof_pct': distance_from_roof_pct,
            'bandwidth_efficiency_pct': bandwidth_efficiency,
            'compute_efficiency_pct': compute_efficiency,
            'bottleneck_severity': bottleneck_severity,
            'headroom_pct': headroom_pct,
            'peak_tflops': peak_tflops,
            'peak_bandwidth_gb_s': peak_bandwidth_gb_s
        }
    
    def _classify_severity(self, efficiency_pct: float) -> str:
        """Classify bottleneck severity based on efficiency."""
        if efficiency_pct >= 80:
            return "OPTIMAL"
        elif efficiency_pct >= 60:
            return "MINOR"
        elif efficiency_pct >= 40:
            return "MODERATE"
        elif efficiency_pct >= 20:
            return "SEVERE"
        else:
            return "CRITICAL"