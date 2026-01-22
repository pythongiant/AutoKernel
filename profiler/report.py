"""
Report generation module.
Formats diagnosis results for terminal output.
"""

from typing import Dict, Any, List
from .diagnose import Bottleneck


class ReportGenerator:
    """Generates human-readable terminal reports."""
    
    def __init__(self):
        self.width = 80
        
    def generate(
        self,
        diagnosis: Dict[str, Any],
        metrics: Dict[str, Any],
        roofline: Dict[str, Any]
    ) -> str:
        """Generate complete diagnosis report."""
        sections = []
        
        # Header
        sections.append(self._header())
        
        # Executive Summary
        sections.append(self._executive_summary(diagnosis, metrics))
        
        # Roofline Analysis
        sections.append(self._roofline_section(roofline, metrics))
        
        # Bottleneck Details
        sections.append(self._bottlenecks_section(diagnosis['bottlenecks']))
        
        # Performance Metrics
        sections.append(self._metrics_section(metrics))
        
        # Recommendations
        sections.append(self._recommendations_section(diagnosis['bottlenecks']))
        
        return "\n\n".join(sections)
    
    def _header(self) -> str:
        """Generate report header."""
        return """
╔════════════════════════════════════════════════════════════════════════════╗
║                   GPU PERFORMANCE DIAGNOSIS REPORT                         ║
╚════════════════════════════════════════════════════════════════════════════╝
"""
    
    def _executive_summary(self, diagnosis: Dict, metrics: Dict) -> str:
        """Generate executive summary."""
        primary = diagnosis['primary_bottleneck']
        summary = diagnosis['summary']
        
        lines = ["📊 EXECUTIVE SUMMARY", "─" * self.width]
        
        if primary:
            lines.append(f"Primary Bottleneck: {primary.label}")
            lines.append(f"Severity: {primary.severity}")
            lines.append(f"Category: {primary.category}")
        else:
            lines.append("No significant bottlenecks detected.")
        
        lines.append("")
        lines.append(f"GPU Utilization: {metrics['gpu_utilization_pct']:.1f}%")
        lines.append(f"Step Time: {metrics['avg_step_time_ms']:.2f} ms")
        lines.append(f"Compute Time: {metrics['gpu_compute_time_ms']:.2f} ms")
        
        return "\n".join(lines)
    
    def _roofline_section(self, roofline: Dict, metrics: Dict) -> str:
        """Generate roofline analysis section."""
        lines = ["🏔️  ROOFLINE ANALYSIS", "─" * self.width]
        
        # Bottleneck type
        if roofline['is_memory_bound']:
            lines.append("Bottleneck Type: MEMORY-BOUND ⚠️")
            lines.append(f"  └─ Arithmetic Intensity: {roofline['arithmetic_intensity']:.3f} FLOPs/Byte")
            lines.append(f"  └─ Ridge Point: {roofline['ridge_point']:.3f} FLOPs/Byte")
            lines.append(f"  └─ Status: Below ridge point → memory bandwidth limited")
        else:
            lines.append("Bottleneck Type: COMPUTE-BOUND")
            lines.append(f"  └─ Arithmetic Intensity: {roofline['arithmetic_intensity']:.3f} FLOPs/Byte")
            lines.append(f"  └─ Ridge Point: {roofline['ridge_point']:.3f} FLOPs/Byte")
            lines.append(f"  └─ Status: Above ridge point → compute limited")
        
        lines.append("")
        
        # Performance metrics
        lines.append("Performance vs. Roofline:")
        lines.append(f"  • Achieved: {roofline['performance_vs_roofline_pct']:.1f}% of attainable")
        lines.append(f"  • Distance from roof: {roofline['distance_from_roof_pct']:.1f}%")
        lines.append(f"  • Severity: {roofline['bottleneck_severity']}")
        
        lines.append("")
        
        # Hardware utilization
        lines.append("Hardware Utilization:")
        lines.append(f"  • Memory Bandwidth: {roofline['bandwidth_efficiency_pct']:.1f}% of {roofline['peak_bandwidth_gb_s']:.0f} GB/s")
        lines.append(f"  • Compute Throughput: {roofline['compute_efficiency_pct']:.1f}% of {roofline['peak_tflops']:.1f} TFLOPS")
        lines.append(f"  • Headroom Available: {roofline['headroom_pct']:.1f}%")
        
        return "\n".join(lines)
    
    def _bottlenecks_section(self, bottlenecks: List[Bottleneck]) -> str:
        """Generate bottlenecks section."""
        if not bottlenecks:
            return "✅ BOTTLENECKS\n" + "─" * self.width + "\nNo significant bottlenecks detected."
        
        lines = ["🔍 DETECTED BOTTLENECKS", "─" * self.width]
        
        for i, bottleneck in enumerate(bottlenecks[:5], 1):  # Top 5
            severity_emoji = {
                'CRITICAL': '🔴',
                'SEVERE': '🟠',
                'MODERATE': '🟡',
                'MINOR': '🟢',
                'OPTIMAL': '✅'
            }.get(bottleneck.severity, '⚪')
            
            lines.append(f"\n{i}. {severity_emoji} {bottleneck.label} [{bottleneck.severity}]")
            lines.append(f"   Category: {bottleneck.category}")
            lines.append("")
            lines.append("   Evidence:")
            for evidence in bottleneck.evidence[:3]:  # Top 3 evidence points
                lines.append(f"     • {evidence}")
            lines.append("")
            lines.append(f"   Explanation:")
            lines.append(f"     {bottleneck.explanation}")
        
        if len(bottlenecks) > 5:
            lines.append(f"\n   ... and {len(bottlenecks) - 5} more issues")
        
        return "\n".join(lines)
    
    def _metrics_section(self, metrics: Dict) -> str:
        """Generate detailed metrics section."""
        lines = ["📈 PERFORMANCE METRICS", "─" * self.width]
        
        # Timing
        lines.append("Timing:")
        lines.append(f"  • Step Time: {metrics['avg_step_time_ms']:.2f} ms")
        lines.append(f"  • GPU Compute: {metrics['gpu_compute_time_ms']:.2f} ms ({metrics['gpu_utilization_pct']:.1f}%)")
        lines.append(f"  • GPU Idle: {metrics['gpu_idle_pct']:.1f}%")
        lines.append(f"  • Data Copy Overhead: {metrics['copy_overhead_pct']:.1f}%")
        
        lines.append("")
        
        # Kernel characteristics
        lines.append("Kernel Characteristics:")
        lines.append(f"  • Avg Kernel Time: {metrics['avg_kernel_time_us']:.1f} µs")
        lines.append(f"  • Short Kernels (<20µs): {metrics['short_kernel_ratio']*100:.1f}%")
        lines.append(f"  • Launch Amortization: {metrics['kernel_launch_amortization']:.1f}×")
        
        lines.append("")
        
        # Throughput
        lines.append("Achieved Throughput:")
        lines.append(f"  • Compute: {metrics['achieved_tflops']:.2f} TFLOPS ({metrics['flops_efficiency_pct']:.1f}% of peak)")
        lines.append(f"  • Bandwidth: {metrics['achieved_bandwidth_gb_s']:.1f} GB/s ({metrics['bandwidth_efficiency_pct']:.1f}% of peak)")
        lines.append(f"  • Arithmetic Intensity: {metrics['arithmetic_intensity']:.3f} FLOPs/Byte")
        
        lines.append("")
        
        # Tensor cores
        lines.append("Tensor Core Utilization:")
        lines.append(f"  • Estimated Usage: {metrics['tensor_core_utilization_pct']:.1f}%")
        precision_info = metrics['precision_info']
        lines.append(f"  • FP16 Operations: {precision_info['fp16_ops']}")
        lines.append(f"  • Mixed Precision: {'Yes' if precision_info['mixed_precision'] else 'No'}")
        
        return "\n".join(lines)
    
    def _recommendations_section(self, bottlenecks: List[Bottleneck]) -> str:
        """Generate recommendations section."""
        if not bottlenecks:
            return "✅ RECOMMENDATIONS\n" + "─" * self.width + "\nPerformance is optimal. No recommendations."
        
        lines = ["💡 TOP RECOMMENDATIONS", "─" * self.width]
        
        # Collect all unique suggestions from critical and severe bottlenecks
        critical_severe = [b for b in bottlenecks if b.severity in ['CRITICAL', 'SEVERE']]
        
        if critical_severe:
            lines.append("\nImmediate Actions (Critical/Severe Issues):")
            seen_suggestions = set()
            count = 0
            
            for bottleneck in critical_severe[:3]:  # Top 3 bottlenecks
                lines.append(f"\n  For {bottleneck.label}:")
                for suggestion in bottleneck.suggestions[:3]:  # Top 3 suggestions
                    if suggestion not in seen_suggestions:
                        lines.append(f"    • {suggestion}")
                        seen_suggestions.add(suggestion)
                        count += 1
                        if count >= 10:  # Max 10 total recommendations
                            break
                if count >= 10:
                    break
        else:
            lines.append("\nSuggested Optimizations:")
            for bottleneck in bottlenecks[:3]:
                lines.append(f"\n  For {bottleneck.label}:")
                for suggestion in bottleneck.suggestions[:2]:
                    lines.append(f"    • {suggestion}")
        
        lines.append("")
        lines.append("\n📚 For more detailed profiling, consider:")
        lines.append("  • NVIDIA Nsight Systems for timeline visualization")
        lines.append("  • NVIDIA Nsight Compute for kernel-level analysis")
        lines.append("  • torch.profiler with tensorboard for detailed traces")
        
        return "\n".join(lines)