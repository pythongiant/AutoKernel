"""
Data collection module using torch.profiler.
Captures GPU execution data for bottleneck diagnosis.
"""

import torch
import torch.nn as nn
from torch.profiler import profile, ProfilerActivity, record_function
from typing import Callable, Dict, List, Any
import time


class ProfileCollector:
    """Collects GPU profiling data using torch.profiler."""
    
    def __init__(self):
        self.profile_data = None
        
    def profile(
        self,
        model: nn.Module,
        input_generator: Callable,
        steps: int
    ) -> Dict[str, Any]:
        """
        Profile model execution and collect GPU metrics.
        
        Returns dict with:
            - events: List of profiler events
            - kernel_stats: Aggregated kernel statistics
            - memory_stats: Memory transfer statistics
            - timing_stats: Overall timing information
            - sync_events: CPU-GPU synchronization events
        """
        events_list = []
        step_times = []
        
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
            with_flops=True
        ) as prof:
            with torch.no_grad():
                for step in range(steps):
                    step_start = time.perf_counter()
                    
                    with record_function(f"step_{step}"):
                        input_data = input_generator()
                        output = model(input_data)
                        torch.cuda.synchronize()
                    
                    step_end = time.perf_counter()
                    step_times.append((step_end - step_start) * 1000)  # ms
        
        # Extract events
        events = prof.key_averages()
        for evt in events:
            # Use device_time instead of deprecated cuda_time
            cpu_time_us = evt.cpu_time  # average in microseconds
            device_time_us = getattr(evt, 'device_time', getattr(evt, 'cuda_time', 0))  # average in microseconds
            count = evt.count
            
            cpu_total_us = cpu_time_us * count
            device_total_us = device_time_us * count
            
            events_list.append({
                'name': evt.key,

                # ---- TOTAL TIMES (ms) ----
                'cpu_time': cpu_total_us / 1000.0,
                'cuda_time': device_total_us / 1000.0,  # Keep name for backwards compatibility

                # ---- AVERAGE TIMES (ms) ----
                'cpu_time_avg': cpu_time_us / 1000.0,
                'cuda_time_avg': device_time_us / 1000.0,

                'count': count,

                # ---- FLOPs ----
                'flops': getattr(evt, "flops", 0),

                # ---- MEMORY ----
                'cpu_memory': evt.cpu_memory_usage,
                'cuda_memory': evt.device_memory_usage,
                'self_cuda_memory': evt.self_device_memory_usage,

                # ---- SELF TIME (ms) ----
                'self_cpu_time': evt.self_cpu_time_total / 1000.0,
                'self_cuda_time': getattr(evt, 'self_device_time_total', getattr(evt, 'self_cuda_time_total', device_total_us)) / 1000.0,
            })
        
        # Aggregate kernel statistics
        kernel_stats = self._aggregate_kernel_stats(events_list)
        
        # Extract memory transfer statistics
        memory_stats = self._extract_memory_stats(events_list)
        
        # Detect synchronization events
        sync_events = self._detect_sync_events(events_list)
        
        # Timing statistics
        timing_stats = {
            'avg_step_time_ms': sum(step_times) / len(step_times) if step_times else 0,
            'min_step_time_ms': min(step_times) if step_times else 0,
            'max_step_time_ms': max(step_times) if step_times else 0,
            'total_time_ms': sum(step_times),
            'step_times': step_times
        }
        
        return {
            'events': events_list,
            'kernel_stats': kernel_stats,
            'memory_stats': memory_stats,
            'timing_stats': timing_stats,
            'sync_events': sync_events,
            'num_steps': steps,
            'cpu_bottlenecks': self._detect_cpu_bottlenecks(events_list, steps)
        }
    
    def _aggregate_kernel_stats(self, events: List[Dict]) -> Dict[str, Any]:
        """Aggregate statistics about kernel launches."""
        cuda_kernels = [e for e in events if e['cuda_time'] > 0 and 'Memcpy' not in e['name']]
        
        if not cuda_kernels:
            return {
                'total_kernels': 0,
                'unique_kernels': 0,
                'avg_kernel_time_us': 0,
                'min_kernel_time_us': 0,
                'max_kernel_time_us': 0,
                'total_kernel_time_ms': 0,
                'kernels_under_20us': 0,
                'short_kernel_ratio': 0,
                'kernel_details': []
            }
        
        kernel_times_us = [k['cuda_time_avg'] * 1000 for k in cuda_kernels if k['count'] > 0]
        total_kernel_count = sum(k['count'] for k in cuda_kernels)
        
        kernels_under_20us = sum(
            k['count'] for k in cuda_kernels 
            if k['cuda_time_avg'] * 1000 < 20 and k['count'] > 0
        )
        
        return {
            'total_kernels': total_kernel_count,
            'unique_kernels': len(cuda_kernels),
            'avg_kernel_time_us': sum(kernel_times_us) / len(kernel_times_us) if kernel_times_us else 0,
            'min_kernel_time_us': min(kernel_times_us) if kernel_times_us else 0,
            'max_kernel_time_us': max(kernel_times_us) if kernel_times_us else 0,
            'total_kernel_time_ms': sum(k['cuda_time'] for k in cuda_kernels),
            'kernels_under_20us': kernels_under_20us,
            'short_kernel_ratio': kernels_under_20us / total_kernel_count if total_kernel_count > 0 else 0,
            'kernel_details': cuda_kernels[:20]  # Top 20 kernels for inspection
        }
    
    def _extract_memory_stats(self, events: List[Dict]) -> Dict[str, Any]:
        """Extract memory transfer statistics."""
        memcpy_events = [
            e for e in events 
            if 'Memcpy' in e['name'] or 'memcpy' in e['name'].lower()
        ]
        
        htod_events = [e for e in memcpy_events if 'HtoD' in e['name'] or 'host' in e['name'].lower()]
        dtoh_events = [e for e in memcpy_events if 'DtoH' in e['name'] or 'device' in e['name'].lower()]
        
        htod_time = sum(e['cuda_time'] for e in htod_events)
        dtoh_time = sum(e['cuda_time'] for e in dtoh_events)
        total_memcpy_time = sum(e['cuda_time'] for e in memcpy_events)
        
        return {
            'htod_time_ms': htod_time,
            'dtoh_time_ms': dtoh_time,
            'total_memcpy_time_ms': total_memcpy_time,
            'htod_count': sum(e['count'] for e in htod_events),
            'dtoh_count': sum(e['count'] for e in dtoh_events),
            'memcpy_events': memcpy_events
        }
    
    def _detect_sync_events(self, events: List[Dict]) -> Dict[str, Any]:
        """Detect CPU-GPU synchronization events."""
        sync_keywords = ['synchronize', 'cudaDeviceSynchronize', 'item()', '.cpu()']
        
        sync_events = []
        total_sync_time = 0
        
        for event in events:
            name_lower = event['name'].lower()
            if any(kw.lower() in name_lower for kw in sync_keywords):
                sync_events.append(event)
                total_sync_time += event['cpu_time']
        
        return {
            'sync_count': len(sync_events),
            'total_sync_time_ms': total_sync_time,
            'sync_events': sync_events
        }
    
    def _detect_cpu_bottlenecks(self, events: List[Dict], num_steps: int) -> Dict[str, Any]:
        """Detect CPU-side bottlenecks including data residency issues."""
        
        # Look for operations with high CPU time but low CUDA time (CPU-bound ops)
        cpu_heavy_ops = []
        for event in events:
            cpu_time = event['cpu_time']
            cuda_time = event['cuda_time']
            
            # If CPU time >> CUDA time, likely CPU-bound
            if cpu_time > 1.0 and (cuda_time == 0 or cpu_time > cuda_time * 2):
                cpu_heavy_ops.append(event)
        
        total_cpu_heavy_time = sum(e['cpu_time'] for e in cpu_heavy_ops)
        
        # Detect CPU<->GPU transfers
        transfer_keywords = ['to(', '.cuda()', '.cpu()', 'copy_']
        cpu_to_cuda = [e for e in events if any(kw in e['name'] for kw in transfer_keywords)]
        
        # Detect preprocessing operations
        preprocess_keywords = ['transform', 'resize', 'normalize', 'augment']
        preprocess_ops = [e for e in events if any(kw in e['name'].lower() for kw in preprocess_keywords)]
        
        return {
            'cpu_heavy_ops': cpu_heavy_ops,
            'total_cpu_heavy_time_ms': total_cpu_heavy_time,
            'cpu_to_cuda_transfers': sum(e['count'] for e in cpu_to_cuda if '.cuda()' in e['name'] or 'HtoD' in e['name']),
            'cuda_to_cpu_transfers': sum(e['count'] for e in cpu_to_cuda if '.cpu()' in e['name'] or 'DtoH' in e['name']),
            'cpu_to_cuda_time_ms': sum(e['cpu_time'] for e in cpu_to_cuda),
            'preprocess_ops': preprocess_ops,
            'preprocess_time_ms': sum(e['cpu_time'] for e in preprocess_ops)
        }