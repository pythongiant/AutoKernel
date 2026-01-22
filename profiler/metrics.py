"""
Metrics calculation module.
Computes derived metrics from profiling data.
"""

import torch
from typing import Dict, Any


class MetricsCalculator:
    """Calculates derived performance metrics."""
    
    def __init__(self, device_props):
        """
        Args:
            device_props: torch.cuda.device_properties object
        """
        self.device_props = device_props
        self.peak_flops = self._estimate_peak_flops()
        self.peak_bandwidth_gb_s = self._estimate_peak_bandwidth()
        
    def _estimate_peak_flops(self) -> float:
        """Estimate peak FLOPS (FP32) for the device."""
        # Get device name to lookup specs
        device_name = self.device_props.name
        sm_count = self.device_props.multi_processor_count
        
        # Hardware-specific TFLOPS (FP32) - common GPUs
        known_specs = {
            'Tesla T4': 8.1,
            'Tesla V100': 15.7,
            'A100': 19.5,
            'A10': 31.2,
            'RTX 3090': 35.6,
            'RTX 4090': 82.6,
            'H100': 51.0,
        }
        
        # Try to match device name
        for key, tflops in known_specs.items():
            if key in device_name:
                return tflops
        
        # Fallback: rough estimate based on SM count
        # Conservative estimate: 64 cores/SM, 1.5 GHz, FMA (2 ops/cycle)
        estimated_tflops = (sm_count * 64 * 1.5 * 2) / 1000
        
        return max(estimated_tflops, 5.0)  # At least 5 TFLOPS for modern GPUs
    
    def _estimate_peak_bandwidth(self) -> float:
        """Estimate peak memory bandwidth in GB/s."""
        device_name = self.device_props.name
        
        # Hardware-specific bandwidth - common GPUs
        known_specs = {
            'Tesla T4': 320,
            'Tesla V100': 900,
            'A100': 1555,
            'A10': 600,
            'RTX 3090': 936,
            'RTX 4090': 1008,
            'H100': 2000,
        }
        
        # Try to match device name
        for key, bandwidth in known_specs.items():
            if key in device_name:
                return bandwidth
        
        # Fallback: estimate from total memory
        total_memory_gb = self.device_props.total_memory / (1024**3)
        if total_memory_gb > 40:  # A100/H100 class
            bw_gb_s = 1500
        elif total_memory_gb > 20:  # A10/V100 class
            bw_gb_s = 700
        elif total_memory_gb > 10:  # T4/RTX class
            bw_gb_s = 400
        else:  # Consumer/older
            bw_gb_s = 300
        
        return bw_gb_s
    
    def calculate(self, profile_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calculate derived metrics from profiling data.
        
        Returns:
            Dictionary of computed metrics
        """
        kernel_stats = profile_data['kernel_stats']
        memory_stats = profile_data['memory_stats']
        timing_stats = profile_data['timing_stats']
        events = profile_data['events']
        
        # Total FLOPs across all operations
        total_flops = sum(e['flops'] for e in events if e['flops'] > 0)
        
        # Estimate bytes transferred (best effort from memory operations)
        # This is approximate as PyTorch profiler doesn't directly expose this
        total_bytes = self._estimate_bytes_transferred(events)
        
        # Compute arithmetic intensity
        arithmetic_intensity = total_flops / total_bytes if total_bytes > 0 else 0
        
        # Achieved FLOPS
        total_compute_time_s = kernel_stats['total_kernel_time_ms'] / 1000
        achieved_tflops = (total_flops / total_compute_time_s) / 1e12 if total_compute_time_s > 0 else 0
        
        # Achieved bandwidth
        achieved_bandwidth_gb_s = (total_bytes / total_compute_time_s) / 1e9 if total_compute_time_s > 0 else 0
        
        # GPU utilization
        step_time_ms = timing_stats['avg_step_time_ms']
        gpu_compute_time_ms = kernel_stats['total_kernel_time_ms'] / profile_data['num_steps']
        gpu_utilization = (gpu_compute_time_ms / step_time_ms * 100) if step_time_ms > 0 else 0
        
        # Kernel launch amortization
        avg_kernel_time_us = kernel_stats['avg_kernel_time_us']
        kernel_launch_overhead_estimate_us = 5  # Typical CUDA kernel launch overhead
        amortization_ratio = avg_kernel_time_us / kernel_launch_overhead_estimate_us if avg_kernel_time_us > 0 else 0
        
        # Compute-copy overlap (ratio of memcpy time to total time)
        memcpy_time_ms = memory_stats['total_memcpy_time_ms'] / profile_data['num_steps']
        copy_overhead_pct = (memcpy_time_ms / step_time_ms * 100) if step_time_ms > 0 else 0
        
        # GPU idle time estimate
        total_active_time_ms = gpu_compute_time_ms + memcpy_time_ms
        idle_time_ms = max(0, step_time_ms - total_active_time_ms)
        idle_pct = (idle_time_ms / step_time_ms * 100) if step_time_ms > 0 else 0
        
        # Tensor core utilization (best effort)
        tensor_core_util_pct = self._estimate_tensor_core_utilization(events)
        
        # Precision analysis
        precision_info = self._analyze_precision(events)
        
        return {
            # Raw hardware specs
            'peak_tflops': self.peak_flops,
            'peak_bandwidth_gb_s': self.peak_bandwidth_gb_s,
            
            # Achieved performance
            'achieved_tflops': achieved_tflops,
            'achieved_bandwidth_gb_s': achieved_bandwidth_gb_s,
            'flops_efficiency_pct': (achieved_tflops / self.peak_flops * 100) if self.peak_flops > 0 else 0,
            'bandwidth_efficiency_pct': (achieved_bandwidth_gb_s / self.peak_bandwidth_gb_s * 100) if self.peak_bandwidth_gb_s > 0 else 0,
            
            # Arithmetic intensity
            'total_flops': total_flops,
            'total_bytes': total_bytes,
            'arithmetic_intensity': arithmetic_intensity,
            
            # Utilization
            'gpu_utilization_pct': gpu_utilization,
            'gpu_idle_pct': idle_pct,
            'tensor_core_utilization_pct': tensor_core_util_pct,
            
            # Kernel characteristics
            'avg_kernel_time_us': avg_kernel_time_us,
            'kernel_launch_amortization': amortization_ratio,
            'short_kernel_ratio': kernel_stats['short_kernel_ratio'],
            
            # Memory characteristics
            'copy_overhead_pct': copy_overhead_pct,
            'htod_time_ms': memory_stats['htod_time_ms'] / profile_data['num_steps'],
            
            # Precision
            'precision_info': precision_info,
            
            # Step timing
            'avg_step_time_ms': step_time_ms,
            'gpu_compute_time_ms': gpu_compute_time_ms
        }
    
    def _estimate_bytes_transferred(self, events: list) -> int:
        """Estimate total bytes transferred. Best effort."""
        # This is approximate - PyTorch profiler doesn't directly give us this
        # We estimate from memory operations and tensor shapes
        total_bytes = 0
        
        for event in events:
            # Rough heuristic: use CUDA memory usage as proxy
            if event['cuda_memory'] != 0:
                total_bytes += abs(event['cuda_memory'])
        
        # If we have no memory info, estimate from FLOPs
        # Assume typical 4:1 ratio for conv/matmul operations
        if total_bytes == 0:
            total_flops = sum(e['flops'] for e in events if e['flops'] > 0)
            total_bytes = total_flops / 4  # Rough estimate
        
        return max(total_bytes, 1)  # Avoid division by zero
    
    def _estimate_tensor_core_utilization(self, events: list) -> float:
        """Estimate tensor core utilization. Best effort."""
        # Look for matmul/conv operations that could use tensor cores
        tc_candidates = [
            e for e in events 
            if any(kw in e['name'].lower() for kw in ['matmul', 'conv', 'mm', 'gemm', 'bmm'])
        ]
        
        if not tc_candidates:
            return 0.0
        
        # Heuristic: if we see many matmul ops with good FLOPS, assume TCs are used
        total_tc_flops = sum(e['flops'] for e in tc_candidates if e['flops'] > 0)
        total_flops = sum(e['flops'] for e in events if e['flops'] > 0)
        
        if total_flops == 0:
            return 0.0
        
        # Best effort estimate
        tc_ratio = total_tc_flops / total_flops
        return tc_ratio * 100  # Convert to percentage
    
    def _analyze_precision(self, events: list) -> Dict[str, Any]:
        """Analyze precision usage in operations."""
        # Look for precision indicators in kernel names
        fp16_ops = sum(1 for e in events if 'half' in e['name'].lower() or 'fp16' in e['name'].lower())
        fp32_ops = sum(1 for e in events if 'float' in e['name'].lower() or e['cuda_time'] > 0)
        
        total_ops = len([e for e in events if e['cuda_time'] > 0])
        
        return {
            'fp16_ops': fp16_ops,
            'fp32_ops': fp32_ops,
            'total_cuda_ops': total_ops,
            'mixed_precision': fp16_ops > 0 and fp32_ops > 0
        }