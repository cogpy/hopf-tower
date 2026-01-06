#!/usr/bin/env python3
"""
vNPU Architecture Visualization
Illustrating relationships between Membranes, Isolates, Ports, and Packets
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon
import numpy as np

# Create figure with high DPI for quality
fig, ax = plt.subplots(1, 1, figsize=(16, 12), dpi=150)
ax.set_xlim(0, 16)
ax.set_ylim(0, 12)
ax.set_aspect('equal')
ax.axis('off')

# Title
ax.text(8, 11.5, 'vNPU Architecture', fontsize=24, fontweight='bold', 
        ha='center', va='center', color='#2c3e50')
ax.text(8, 10.9, 'Membranes, Isolates, Ports, and Packets', fontsize=14, 
        ha='center', va='center', color='#7f8c8d', style='italic')

# ============ MEMBRANES (Nested Rounded Rectangles) ============

# Outer Membrane (outermost layer)
outer_membrane = FancyBboxPatch((0.5, 1), 12, 9, 
                                 boxstyle="round,pad=0.05,rounding_size=0.5",
                                 facecolor='#e8f4f8', edgecolor='#2980b9', 
                                 linewidth=4, alpha=0.9)
ax.add_patch(outer_membrane)
ax.text(6.5, 9.7, 'OUTER MEMBRANE', fontsize=12, fontweight='bold', 
        color='#2980b9', ha='center')

# Trans Membrane (middle layer)
trans_membrane = FancyBboxPatch((1.2, 1.5), 10.5, 7.8,
                                 boxstyle="round,pad=0.05,rounding_size=0.4",
                                 facecolor='#fef9e7', edgecolor='#f39c12',
                                 linewidth=3.5, alpha=0.9)
ax.add_patch(trans_membrane)
ax.text(6.5, 9.0, 'TRANS MEMBRANE', fontsize=11, fontweight='bold',
        color='#f39c12', ha='center')

# Inner Membrane (innermost layer)
inner_membrane = FancyBboxPatch((1.9, 2), 9.2, 6.5,
                                 boxstyle="round,pad=0.05,rounding_size=0.3",
                                 facecolor='#fdebd0', edgecolor='#e74c3c',
                                 linewidth=3, alpha=0.9)
ax.add_patch(inner_membrane)
ax.text(6.5, 8.2, 'INNER MEMBRANE', fontsize=10, fontweight='bold',
        color='#e74c3c', ha='center')

# ============ ISOLATE (Inside Inner Membrane) ============

# Isolate box
isolate_box = FancyBboxPatch((2.5, 2.5), 5.5, 5.2,
                              boxstyle="round,pad=0.03,rounding_size=0.2",
                              facecolor='#d5f5e3', edgecolor='#27ae60',
                              linewidth=2.5, alpha=0.95)
ax.add_patch(isolate_box)
ax.text(5.25, 7.4, 'ISOLATE', fontsize=11, fontweight='bold',
        color='#27ae60', ha='center')
ax.text(5.25, 7.0, '(private heap/state)', fontsize=9,
        color='#27ae60', ha='center', style='italic')

# Entry point inside isolate
entry_box = FancyBboxPatch((3, 3), 4.5, 1.2,
                            boxstyle="round,pad=0.02,rounding_size=0.15",
                            facecolor='#f5eef8', edgecolor='#8e44ad',
                            linewidth=2, alpha=0.9)
ax.add_patch(entry_box)
ax.text(5.25, 3.6, 'entry: g_main', fontsize=10, fontweight='bold',
        color='#8e44ad', ha='center')

# ============ PORTS (Inside Isolate) ============

# Ports container
ports_box = FancyBboxPatch((3, 4.5), 4.5, 2.2,
                            boxstyle="round,pad=0.02,rounding_size=0.15",
                            facecolor='#d6eaf8', edgecolor='#3498db',
                            linewidth=2, alpha=0.9)
ax.add_patch(ports_box)
ax.text(5.25, 6.4, 'PORTS', fontsize=10, fontweight='bold',
        color='#3498db', ha='center')

# Individual ports as circles
port_names = ['in', 'out', 'ctl', 'stat']
port_colors = ['#58d68d', '#f1948a', '#85c1e9', '#f7dc6f']
port_x_positions = [3.5, 4.5, 5.5, 6.5]

for i, (name, color, x) in enumerate(zip(port_names, port_colors, port_x_positions)):
    port_circle = Circle((x, 5.3), 0.35, facecolor=color, 
                          edgecolor='#2c3e50', linewidth=1.5)
    ax.add_patch(port_circle)
    ax.text(x, 5.3, name, fontsize=8, fontweight='bold',
            ha='center', va='center', color='#2c3e50')

# ============ POLICY (In Trans Membrane) ============

policy_box = FancyBboxPatch((8.5, 3.5), 2.3, 3,
                             boxstyle="round,pad=0.02,rounding_size=0.15",
                             facecolor='#fcf3cf', edgecolor='#d4ac0d',
                             linewidth=2, alpha=0.9)
ax.add_patch(policy_box)
ax.text(9.65, 6.2, 'POLICY', fontsize=10, fontweight='bold',
        color='#d4ac0d', ha='center')
ax.text(9.65, 5.6, 'Enforcement', fontsize=9, color='#d4ac0d', ha='center')
ax.text(9.65, 5.0, '• provenance ≥ 0.7', fontsize=8, color='#7d6608', ha='center')
ax.text(9.65, 4.5, '• budget ≤ 4096', fontsize=8, color='#7d6608', ha='center')
ax.text(9.65, 4.0, '• denies toolcall', fontsize=8, color='#7d6608', ha='center')

# ============ PACKETS (Outside Membranes) ============

# Packets container
packets_box = FancyBboxPatch((13, 3.5), 2.5, 4,
                              boxstyle="round,pad=0.02,rounding_size=0.2",
                              facecolor='#fadbd8', edgecolor='#c0392b',
                              linewidth=2.5, alpha=0.9)
ax.add_patch(packets_box)
ax.text(14.25, 7.2, 'PACKETS', fontsize=11, fontweight='bold',
        color='#c0392b', ha='center')

# IntentPacket (hexagon-like)
intent_points = np.array([[13.5, 6.2], [13.8, 6.5], [14.7, 6.5], 
                          [15, 6.2], [14.7, 5.9], [13.8, 5.9]])
intent_hex = Polygon(intent_points, facecolor='#f1948a', 
                     edgecolor='#922b21', linewidth=2)
ax.add_patch(intent_hex)
ax.text(14.25, 6.2, 'Intent', fontsize=9, fontweight='bold',
        ha='center', va='center', color='#922b21')

# EvidencePacket (hexagon-like)
evidence_points = np.array([[13.5, 4.7], [13.8, 5.0], [14.7, 5.0], 
                            [15, 4.7], [14.7, 4.4], [13.8, 4.4]])
evidence_hex = Polygon(evidence_points, facecolor='#abebc6', 
                       edgecolor='#1e8449', linewidth=2)
ax.add_patch(evidence_hex)
ax.text(14.25, 4.7, 'Evidence', fontsize=9, fontweight='bold',
        ha='center', va='center', color='#1e8449')

# ============ ARROWS AND CONNECTIONS ============

# Arrow style
arrow_style = "Simple, tail_width=0.5, head_width=4, head_length=6"

# Intent flow: Packets -> in port
intent_arrow = FancyArrowPatch((13.4, 6.2), (3.85, 5.3),
                                connectionstyle="arc3,rad=0.2",
                                arrowstyle=arrow_style,
                                color='#e74c3c', linewidth=2,
                                mutation_scale=1)
ax.add_patch(intent_arrow)
ax.text(8.5, 7.5, 'Intent flow', fontsize=9, color='#e74c3c',
        ha='center', style='italic', rotation=10)

# Evidence flow: out port -> Packets
evidence_arrow = FancyArrowPatch((4.85, 5.3), (13.4, 4.7),
                                  connectionstyle="arc3,rad=-0.2",
                                  arrowstyle=arrow_style,
                                  color='#27ae60', linewidth=2,
                                  mutation_scale=1)
ax.add_patch(evidence_arrow)
ax.text(8.5, 3.0, 'Evidence flow', fontsize=9, color='#27ae60',
        ha='center', style='italic', rotation=-10)

# Policy filters arrow (dashed)
ax.annotate('', xy=(8.0, 5.0), xytext=(8.5, 5.0),
            arrowprops=dict(arrowstyle='->', color='#d4ac0d', 
                           lw=2, ls='--'))
ax.text(8.25, 5.3, 'filters', fontsize=8, color='#d4ac0d',
        ha='center', style='italic')

# ============ LEGEND ============

legend_box = FancyBboxPatch((0.5, 0.1), 15, 0.8,
                             boxstyle="round,pad=0.02,rounding_size=0.1",
                             facecolor='#f8f9fa', edgecolor='#6c757d',
                             linewidth=1.5, alpha=0.9)
ax.add_patch(legend_box)

# Legend items
legend_items = [
    ('●', '#e74c3c', 'Inner: denies toolcall'),
    ('●', '#f39c12', 'Trans: conditional allow'),
    ('●', '#2980b9', 'Outer: external interface'),
    ('●', '#27ae60', 'Isolate: actor/process'),
    ('⬡', '#c0392b', 'Packets: Intent/Evidence'),
    ('○', '#3498db', 'Ports: in/out/ctl/stat'),
]

x_start = 1
for symbol, color, text in legend_items:
    ax.text(x_start, 0.5, symbol, fontsize=12, color=color,
            ha='center', va='center', fontweight='bold')
    ax.text(x_start + 0.3, 0.5, text, fontsize=9, color='#2c3e50',
            ha='left', va='center')
    x_start += 2.5

# Save the figure
plt.tight_layout()
plt.savefig('/home/ubuntu/vnpu_architecture.png', dpi=150, 
            bbox_inches='tight', facecolor='white', edgecolor='none')
plt.savefig('/home/ubuntu/vnpu_architecture.svg', format='svg',
            bbox_inches='tight', facecolor='white', edgecolor='none')
print("Visualization saved to vnpu_architecture.png and vnpu_architecture.svg")
