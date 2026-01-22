"""
Diagnosis engine module.
Rule-based system for detecting and explaining performance bottlenecks.
"""

from typing import Dict, Any, List, Tuple
from dataclasses import dataclass


@dataclass
class Bottleneck:
    """Represents a detected performance bottleneck."""
    category: str
    severity: str  # CRITICAL, SEVERE, MODERATE, MINOR, OPTIMAL
    label: str
    evidence: List[str]
    explanation: str
    suggestions: List[str]
    priority: int  # 1=highest, 5=lowest


class DiagnosisEngine:
    """Rule-based diagnosis engine for performance bottlenecks."""
    
    def __init__(self, device_props):
        self.device_props = device_props
        
    def diagnose(
        self,
        profile_data: Dict[str, Any],
        metrics: Dict[str, Any],
        roofline_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Diagnose performance bottlenecks using rule-based analysis.
        
        Returns:
            Dictionary containing:
                - bottlenecks: List of detected bottlenecks
                - primary_bottleneck: Most severe bottleneck
                - summary: Overall diagnosis summary
        """
        bottlenecks = []
        
        # 1. Roofline bottlenecks
        bottlenecks.extend(self._diagnose_roofline(metrics, roofline_results))
        
        # 2. Kernel launch bottlenecks
        bottlenecks.extend(self._diagnose_kernel_launch(profile_data, metrics))
        
        # 3. CPU-GPU synchronization
        bottlenecks.extend(self._diagnose_synchronization(profile_data, metrics))
        
        # 3b. CPU-side bottlenecks (data residency, preprocessing)
        bottlenecks.extend(self._diagnose_cpu_bottlenecks(profile_data, metrics))
        
        # 4. Data pipeline bottlenecks
        bottlenecks.extend(self._diagnose_data_pipeline(profile_data, metrics))
        
        # 5. Occupancy & parallelism
        bottlenecks.extend(self._diagnose_occupancy(metrics))
        
        # 6. Memory hierarchy bottlenecks
        bottlenecks.extend(self._diagnose_memory_hierarchy(metrics))
        
        # 7. Precision / Tensor core bottlenecks
        bottlenecks.extend(self._diagnose_precision(metrics, roofline_results))
        
        # 8. Compiler / Graph bottlenecks
        bottlenecks.extend(self._diagnose_compiler(profile_data))
        
        # Sort by priority
        bottlenecks.sort(key=lambda x: (x.priority, -self._severity_score(x.severity)))
        
        # Identify primary bottleneck
        primary = bottlenecks[0] if bottlenecks else None
        
        # Generate summary
        summary = self._generate_summary(bottlenecks, primary)
        
        return {
            'bottlenecks': bottlenecks,
            'primary_bottleneck': primary,
            'summary': summary
        }
    
    def _severity_score(self, severity: str) -> int:
        """Convert severity to numeric score for sorting."""
        scores = {'CRITICAL': 5, 'SEVERE': 4, 'MODERATE': 3, 'MINOR': 2, 'OPTIMAL': 1}
        return scores.get(severity, 0)
    
    def _diagnose_roofline(self, metrics: Dict, roofline: Dict) -> List[Bottleneck]:
        """Diagnose roofline-related bottlenecks."""
        bottlenecks = []
        
        if roofline['is_memory_bound']:
            # Memory-bound workload
            bw_eff = roofline['bandwidth_efficiency_pct']
            
            if bw_eff < 80:
                severity = 'CRITICAL' if bw_eff < 40 else 'SEVERE' if bw_eff < 60 else 'MODERATE'
                
                bottlenecks.append(Bottleneck(
                    category='ROOFLINE',
                    severity=severity,
                    label='Memory-Bound Workload',
                    evidence=[
                        f"Arithmetic Intensity: {roofline['arithmetic_intensity']:.2f} FLOPs/Byte",
                        f"Ridge Point: {roofline['ridge_point']:.2f} FLOPs/Byte",
                        f"Bandwidth Efficiency: {bw_eff:.1f}% of peak",
                        f"Achieved: {metrics['achieved_bandwidth_gb_s']:.1f} GB/s",
                        f"Peak: {metrics['peak_bandwidth_gb_s']:.1f} GB/s"
                    ],
                    explanation=(
                        "Your workload is limited by memory bandwidth, not compute. "
                        "The GPU is spending most of its time waiting for data from memory. "
                        f"You're achieving only {bw_eff:.1f}% of peak memory bandwidth."
                    ),
                    suggestions=[
                        "Increase arithmetic intensity by fusing operations",
                        "Use operator fusion (torch.compile, TorchScript)",
                        "Reduce memory traffic with gradient checkpointing",
                        "Consider mixed precision training (FP16/BF16)",
                        "Optimize tensor layouts for better coalescing"
                    ],
                    priority=1
                ))
        else:
            # Compute-bound workload
            compute_eff = roofline['compute_efficiency_pct']
            
            if compute_eff < 70:
                severity = 'SEVERE' if compute_eff < 40 else 'MODERATE'
                
                bottlenecks.append(Bottleneck(
                    category='ROOFLINE',
                    severity=severity,
                    label='Compute-Bound with Low Efficiency',
                    evidence=[
                        f"Arithmetic Intensity: {roofline['arithmetic_intensity']:.2f} FLOPs/Byte",
                        f"Compute Efficiency: {compute_eff:.1f}% of peak",
                        f"Achieved: {metrics['achieved_tflops']:.2f} TFLOPS",
                        f"Peak: {metrics['peak_tflops']:.2f} TFLOPS"
                    ],
                    explanation=(
                        "Your workload is compute-bound but not efficiently using compute resources. "
                        f"You're achieving only {compute_eff:.1f}% of peak compute throughput."
                    ),
                    suggestions=[
                        "Enable tensor cores with appropriate precision (FP16/BF16)",
                        "Check for tensor shape misalignment (prefer multiples of 8/16)",
                        "Increase batch size to improve parallelism",
                        "Use torch.compile for kernel fusion"
                    ],
                    priority=1
                ))
        
        return bottlenecks
    
    def _diagnose_kernel_launch(self, profile_data: Dict, metrics: Dict) -> List[Bottleneck]:
        """Diagnose kernel launch overhead bottlenecks."""
        bottlenecks = []
        
        kernel_stats = profile_data['kernel_stats']
        avg_kernel_time_us = metrics['avg_kernel_time_us']
        short_ratio = metrics['short_kernel_ratio']
        total_kernels = kernel_stats['total_kernels']
        
        # Rule: Too many short kernels
        if short_ratio > 0.4 and avg_kernel_time_us < 30:
            severity = 'CRITICAL' if short_ratio > 0.7 else 'SEVERE'
            
            bottlenecks.append(Bottleneck(
                category='KERNEL_LAUNCH',
                severity=severity,
                label='Excessive Kernel Launch Overhead',
                evidence=[
                    f"Average kernel time: {avg_kernel_time_us:.1f} µs",
                    f"Kernels under 20µs: {short_ratio*100:.1f}%",
                    f"Total kernel launches: {total_kernels:,}",
                    f"Launch amortization ratio: {metrics['kernel_launch_amortization']:.1f}×"
                ],
                explanation=(
                    "Your workload is dominated by kernel launch overhead. "
                    f"With an average kernel time of {avg_kernel_time_us:.1f}µs and "
                    f"{short_ratio*100:.1f}% of kernels under 20µs, the ~5µs CUDA launch "
                    "overhead is consuming a significant fraction of execution time."
                ),
                suggestions=[
                    "Use torch.compile to fuse operations into larger kernels",
                    "Enable CUDA graphs to amortize launch overhead",
                    "Batch operations where possible",
                    "Consider using TorchScript or AOTInductor",
                    "Profile with CUDA_LAUNCH_BLOCKING=0 if not already"
                ],
                priority=1
            ))
        
        return bottlenecks
    
    def _diagnose_synchronization(self, profile_data: Dict, metrics: Dict) -> List[Bottleneck]:
        """Diagnose CPU-GPU synchronization bottlenecks."""
        bottlenecks = []
        
        sync_events = profile_data['sync_events']
        sync_count = sync_events['sync_count']
        sync_time_ms = sync_events['total_sync_time_ms']
        step_time_ms = metrics['avg_step_time_ms']
        
        if sync_time_ms > step_time_ms * 0.05:  # More than 5% of step time
            severity = 'CRITICAL' if sync_time_ms > step_time_ms * 0.2 else 'SEVERE'
            
            bottlenecks.append(Bottleneck(
                category='SYNCHRONIZATION',
                severity=severity,
                label='CPU-GPU Synchronization Stalls',
                evidence=[
                    f"Synchronization events: {sync_count}",
                    f"Total sync time: {sync_time_ms:.2f} ms",
                    f"Sync overhead: {sync_time_ms/step_time_ms*100:.1f}% of step time"
                ],
                explanation=(
                    "Excessive CPU-GPU synchronization is causing GPU idle time. "
                    "This typically happens with .item(), .cpu(), or explicit synchronize() calls. "
                    f"Sync operations are consuming {sync_time_ms/step_time_ms*100:.1f}% of step time."
                ),
                suggestions=[
                    "Avoid .item() and .cpu() in training loops",
                    "Remove explicit torch.cuda.synchronize() calls",
                    "Defer host-side operations to between steps",
                    "Use asynchronous operations where possible",
                    "Profile with CUDA_LAUNCH_BLOCKING=0"
                ],
                priority=1
            ))
        
        return bottlenecks
    
    def _diagnose_cpu_bottlenecks(self, profile_data: Dict, metrics: Dict) -> List[Bottleneck]:
        """Diagnose CPU-side bottlenecks including data kept on CPU too long."""
        bottlenecks = []
        
        cpu_bottlenecks = profile_data.get('cpu_bottlenecks', {})
        if not cpu_bottlenecks:
            return bottlenecks
        
        cpu_heavy_time = cpu_bottlenecks.get('total_cpu_heavy_time_ms', 0)
        step_time_ms = metrics['avg_step_time_ms']
        num_steps = profile_data['num_steps']
        
        # Rule 1: CPU-heavy operations consuming significant time
        if cpu_heavy_time / num_steps > step_time_ms * 0.15:  # >15% of step time
            severity = 'CRITICAL' if cpu_heavy_time / num_steps > step_time_ms * 0.3 else 'SEVERE'
            
            cpu_heavy_ops = cpu_bottlenecks.get('cpu_heavy_ops', [])
            # FIX: Use 'cpu_time' instead of 'cpu_time_ms'
            top_ops = sorted(cpu_heavy_ops, key=lambda x: x['cpu_time'], reverse=True)[:5]
            
            bottlenecks.append(Bottleneck(
                category='CPU_RESIDENCY',
                severity=severity,
                label='CPU-Bound Operations Blocking GPU',
                evidence=[
                    f"CPU-heavy ops time: {cpu_heavy_time/num_steps:.2f} ms/step",
                    f"CPU overhead: {(cpu_heavy_time/num_steps)/step_time_ms*100:.1f}% of step time",
                    f"Number of CPU-heavy ops: {len(cpu_heavy_ops)}",
                    f"Top offender: {top_ops[0]['name'] if top_ops else 'N/A'} ({top_ops[0]['cpu_time']/num_steps:.2f} ms/step)" if top_ops else ""
                ],
                explanation=(
                    "Your training loop is CPU-bound. Operations are being executed on CPU "
                    f"instead of GPU, consuming {(cpu_heavy_time/num_steps)/step_time_ms*100:.1f}% "
                    "of step time. This often happens when tensors stay on CPU too long or "
                    "preprocessing happens on CPU instead of GPU."
                ),
                suggestions=[
                    "Move tensor operations to GPU immediately: data = data.cuda() at data loading",
                    "Use GPU-based augmentation (kornia, DALI) instead of CPU (torchvision.transforms)",
                    "Check for tensor.numpy() calls forcing CPU execution",
                    "Profile with 'with_stack=True' to see exact callsites",
                    "Consider pin_memory=True and non_blocking=True for async transfers",
                    "Use torch.utils.data.DataLoader with num_workers > 0"
                ],
                priority=1
            ))
        
        # Rule 2: Excessive CPU<->GPU transfers
        cpu_to_cuda_count = cpu_bottlenecks.get('cpu_to_cuda_transfers', 0)
        cuda_to_cpu_count = cpu_bottlenecks.get('cuda_to_cpu_transfers', 0)
        total_transfers = cpu_to_cuda_count + cuda_to_cpu_count
        
        if total_transfers > 100 * num_steps:  # >100 transfers per step
            severity = 'SEVERE' if total_transfers > 500 * num_steps else 'MODERATE'
            
            bottlenecks.append(Bottleneck(
                category='CPU_RESIDENCY',
                severity=severity,
                label='Excessive CPU-GPU Data Movement',
                evidence=[
                    f"CPU→GPU transfers per step: {cpu_to_cuda_count/num_steps:.0f}",
                    f"GPU→CPU transfers per step: {cuda_to_cpu_count/num_steps:.0f}",
                    f"Total transfer time: {cpu_bottlenecks.get('cpu_to_cuda_time_ms', 0)/num_steps:.2f} ms/step",
                    f"Transfer overhead: {(cpu_bottlenecks.get('cpu_to_cuda_time_ms', 0)/num_steps)/step_time_ms*100:.1f}%"
                ],
                explanation=(
                    f"Detected {total_transfers/num_steps:.0f} CPU-GPU data transfers per step. "
                    "This suggests data is being moved back and forth between devices repeatedly, "
                    "often due to operations forcing CPU execution (.item(), .numpy()) or "
                    "tensors not being moved to GPU early enough in the pipeline."
                ),
                suggestions=[
                    "Move all tensors to GPU once at the start: model = model.cuda(), data = data.cuda()",
                    "Avoid .item(), .numpy(), .cpu() in training loop",
                    "Batch all CPU operations and execute once outside the loop",
                    "Use persistent_workers=True in DataLoader to avoid worker respawn overhead",
                    "Check for conditional logic that moves tensors to CPU",
                    "Use torch.cuda.stream() to overlap transfers with compute"
                ],
                priority=1
            ))
        
        # Rule 3: CPU preprocessing bottleneck
        preprocess_time = cpu_bottlenecks.get('preprocess_time_ms', 0)
        if preprocess_time / num_steps > step_time_ms * 0.1:  # >10% of step time
            severity = 'MODERATE'
            
            preprocess_ops = cpu_bottlenecks.get('preprocess_ops', [])
            
            bottlenecks.append(Bottleneck(
                category='CPU_RESIDENCY',
                severity=severity,
                label='CPU-Based Preprocessing Bottleneck',
                evidence=[
                    f"Preprocessing time: {preprocess_time/num_steps:.2f} ms/step",
                    f"Preprocessing overhead: {(preprocess_time/num_steps)/step_time_ms*100:.1f}%",
                    f"Number of preprocess ops: {len(preprocess_ops)}"
                ],
                explanation=(
                    "Data preprocessing/augmentation is happening on CPU, creating a bottleneck. "
                    f"Preprocessing consumes {(preprocess_time/num_steps)/step_time_ms*100:.1f}% "
                    "of step time, during which the GPU may be idle."
                ),
                suggestions=[
                    "Use GPU-based augmentation libraries (kornia, NVIDIA DALI)",
                    "Move transforms to GPU: kornia.augmentation instead of torchvision.transforms",
                    "Use prefetch_factor in DataLoader to overlap CPU preprocessing with GPU compute",
                    "Increase num_workers to parallelize CPU preprocessing",
                    "Consider caching preprocessed data if augmentation is deterministic",
                    "Profile DataLoader separately: add profiler scope around next(dataloader_iter)"
                ],
                priority=2
            ))
        
        # Rule 4: Late GPU migration
        # Detect if tensors are being created on CPU then moved (instead of created on GPU)
        cpu_to_cuda_time = cpu_bottlenecks.get('cpu_to_cuda_time_ms', 0)
        if cpu_to_cuda_time / num_steps > 2.0:  # >2ms per step
            bottlenecks.append(Bottleneck(
                category='CPU_RESIDENCY',
                severity='MODERATE',
                label='Late GPU Migration Pattern',
                evidence=[
                    f"CPU→GPU transfer time: {cpu_to_cuda_time/num_steps:.2f} ms/step",
                    f"Suggests tensors created on CPU then moved to GPU"
                ],
                explanation=(
                    "Tensors appear to be created on CPU and then moved to GPU, rather than "
                    "being created on GPU directly. This wastes time allocating on CPU, "
                    "transferring, and deallocating."
                ),
                suggestions=[
                    "Create tensors directly on GPU: torch.randn(size, device='cuda')",
                    "In DataLoader, move batch to GPU immediately after loading",
                    "Use pin_memory=True + non_blocking=True for async transfer",
                    "Set default device at start: torch.set_default_device('cuda')",
                    "Check for tensor creation in model forward pass - use device parameter",
                    "Profile tensor creation: look for torch.zeros, torch.randn without device="
                ],
                priority=2
            ))
        
        return bottlenecks
    
    def _diagnose_data_pipeline(self, profile_data: Dict, metrics: Dict) -> List[Bottleneck]:
        """Diagnose data pipeline bottlenecks."""
        bottlenecks = []
        
        copy_overhead_pct = metrics['copy_overhead_pct']
        htod_time_ms = metrics['htod_time_ms']
        
        if copy_overhead_pct > 10:
            severity = 'SEVERE' if copy_overhead_pct > 25 else 'MODERATE'
            
            bottlenecks.append(Bottleneck(
                category='DATA_PIPELINE',
                severity=severity,
                label='Host-to-Device Copy Overhead',
                evidence=[
                    f"HtoD copy time: {htod_time_ms:.2f} ms per step",
                    f"Copy overhead: {copy_overhead_pct:.1f}% of step time",
                    f"GPU idle during copy: {metrics['gpu_idle_pct']:.1f}%"
                ],
                explanation=(
                    "Data transfer from CPU to GPU is consuming a significant fraction of step time. "
                    f"HtoD copies account for {copy_overhead_pct:.1f}% of execution time, "
                    "indicating a data pipeline bottleneck."
                ),
                suggestions=[
                    "Use pinned memory (pin_memory=True in DataLoader)",
                    "Increase DataLoader num_workers for parallel data loading",
                    "Use prefetch_factor to overlap data loading and compute",
                    "Consider caching data on GPU if it fits",
                    "Use non_blocking=True for tensor transfers"
                ],
                priority=2
            ))
        
        return bottlenecks
    
    def _diagnose_occupancy(self, metrics: Dict) -> List[Bottleneck]:
        """Diagnose GPU occupancy and parallelism issues."""
        bottlenecks = []
        
        gpu_util = metrics['gpu_utilization_pct']
        gpu_idle = metrics['gpu_idle_pct']
        
        if gpu_idle > 20:
            severity = 'SEVERE' if gpu_idle > 40 else 'MODERATE'
            
            bottlenecks.append(Bottleneck(
                category='OCCUPANCY',
                severity=severity,
                label='Low GPU Utilization',
                evidence=[
                    f"GPU utilization: {gpu_util:.1f}%",
                    f"GPU idle time: {gpu_idle:.1f}%"
                ],
                explanation=(
                    f"The GPU is idle for {gpu_idle:.1f}% of step time, indicating "
                    "insufficient parallelism or work submission gaps."
                ),
                suggestions=[
                    "Increase batch size to improve GPU occupancy",
                    "Overlap compute with data transfers",
                    "Check for CPU bottlenecks in data loading",
                    "Use CUDA streams for concurrent execution",
                    "Profile CPU side with py-spy or cProfile"
                ],
                priority=2
            ))
        
        return bottlenecks
    
    def _diagnose_memory_hierarchy(self, metrics: Dict) -> List[Bottleneck]:
        """Diagnose memory hierarchy bottlenecks (best effort)."""
        bottlenecks = []
        
        # Best effort: if bandwidth efficiency is low but we're memory-bound,
        # this could indicate cache inefficiency
        bw_eff = metrics['bandwidth_efficiency_pct']
        
        if bw_eff < 50:
            bottlenecks.append(Bottleneck(
                category='MEMORY_HIERARCHY',
                severity='MODERATE',
                label='Potential Cache Inefficiency (Best Effort)',
                evidence=[
                    f"Bandwidth efficiency: {bw_eff:.1f}%",
                    "Low memory throughput despite memory-bound workload"
                ],
                explanation=(
                    "Low bandwidth efficiency in a memory-bound workload may indicate "
                    "poor cache utilization or uncoalesced memory accesses. "
                    "Note: This is a best-effort diagnosis without hardware counters."
                ),
                suggestions=[
                    "Optimize tensor memory layouts (use contiguous tensors)",
                    "Ensure coalesced memory access patterns",
                    "Use channels_last format for CNNs where appropriate",
                    "Profile with Nsight Compute for L2 cache metrics",
                    "Consider using CUDA graphs for better locality"
                ],
                priority=3
            ))
        
        return bottlenecks
    
    def _diagnose_precision(self, metrics: Dict, roofline: Dict) -> List[Bottleneck]:
        """Diagnose precision and tensor core utilization."""
        bottlenecks = []
        
        tc_util = metrics['tensor_core_utilization_pct']
        precision_info = metrics['precision_info']
        
        # Rule: Low tensor core utilization
        if tc_util < 30 and roofline['is_compute_bound']:
            severity = 'SEVERE' if tc_util < 10 else 'MODERATE'
            
            bottlenecks.append(Bottleneck(
                category='TENSOR_CORES',
                severity=severity,
                label='Underutilized Tensor Cores',
                evidence=[
                    f"Tensor core utilization: {tc_util:.1f}% (estimated)",
                    f"FP16 operations: {precision_info['fp16_ops']}",
                    f"FP32 operations: {precision_info['fp32_ops']}",
                    f"Mixed precision: {precision_info['mixed_precision']}"
                ],
                explanation=(
                    "Tensor cores are severely underutilized in a compute-bound workload. "
                    f"With only {tc_util:.1f}% estimated utilization, you're leaving "
                    "significant performance on the table."
                ),
                suggestions=[
                    "Enable automatic mixed precision (torch.cuda.amp)",
                    "Use FP16 or BF16 for matrix operations",
                    "Ensure tensor shapes are multiples of 8 (FP16) or 16 (INT8)",
                    "Use torch.nn.Linear instead of manual matmuls for better optimization",
                    "Check if your GPU supports tensor cores (Volta+)"
                ],
                priority=1
            ))
        
        return bottlenecks
    
    def _diagnose_compiler(self, profile_data: Dict) -> List[Bottleneck]:
        """Diagnose compiler and graph-level bottlenecks."""
        bottlenecks = []
        
        kernel_stats = profile_data['kernel_stats']
        unique_kernels = kernel_stats['unique_kernels']
        total_kernels = kernel_stats['total_kernels']
        
        # High unique kernel count suggests lack of fusion
        if unique_kernels > 100 and total_kernels > 1000:
            bottlenecks.append(Bottleneck(
                category='COMPILER',
                severity='MODERATE',
                label='Potential Graph Fragmentation',
                evidence=[
                    f"Unique kernel types: {unique_kernels}",
                    f"Total kernel launches: {total_kernels:,}",
                    f"Launches per unique kernel: {total_kernels/unique_kernels:.1f}"
                ],
                explanation=(
                    "High kernel diversity suggests lack of operator fusion. "
                    "This leads to more kernel launches and less optimization."
                ),
                suggestions=[
                    "Use torch.compile for automatic operator fusion",
                    "Enable TorchScript with optimization passes",
                    "Check for dynamic shapes causing recompilation",
                    "Use torch.jit.trace if model structure is static",
                    "Consider using AOTInductor for production"
                ],
                priority=3
            ))
        
        return bottlenecks
    
    def _generate_summary(self, bottlenecks: List[Bottleneck], primary: Bottleneck) -> str:
        """Generate overall diagnosis summary."""
        if not bottlenecks:
            return "No significant bottlenecks detected. Performance appears optimal."
        
        critical = [b for b in bottlenecks if b.severity == 'CRITICAL']
        severe = [b for b in bottlenecks if b.severity == 'SEVERE']
        
        summary_parts = []
        
        if primary:
            summary_parts.append(f"Primary Bottleneck: {primary.label} ({primary.severity})")
        
        if critical:
            summary_parts.append(f"Critical Issues: {len(critical)}")
        if severe:
            summary_parts.append(f"Severe Issues: {len(severe)}")
        
        return " | ".join(summary_parts)