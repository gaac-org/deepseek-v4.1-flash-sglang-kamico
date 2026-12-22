import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

for p in [
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',
    '/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc',
]:
    if os.path.exists(p):
        fm.fontManager.addfont(p)

plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 240

OUT_DIR = '../charts

C_TP8 = '#64748B'
C_2X4 = '#D97706'
C_DP8 = '#0F766E'
C_BAD = '#DC2626'
C_SLA = '#DCFCE7'
C_GRID = '#E2E8F0'

# ==========================================
# FIGURE 1: Topology Scaling & SLA Tradeoff
# ==========================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.35), gridspec_kw={'width_ratios': [1.12, 1.0]})
fig.patch.set_facecolor('white')

concs_labels = ['C=32', 'C=64', 'C=128', 'C=256', 'C=512']
x = np.arange(len(concs_labels))

tp8_y = [1799.3, 2367.7, 2729.1, np.nan, np.nan]
tp4_y = [2308.3, 3154.6, 3647.1, 5358.0, 310.1]
dp8_y = [1926.6, 3009.0, 3533.5, 4808.2, 6038.6]

ax1.grid(True, linestyle='--', alpha=0.65, color=C_GRID, zorder=0)
ax1.set_axisbelow(True)

ax1.plot(x[:3], tp8_y[:3], marker='s', linewidth=2.1, markersize=6.2, color=C_TP8, linestyle='--', label='TP8 + DSpark 基线', zorder=3)
ax1.plot(x[:4], tp4_y[:4], marker='^', linewidth=2.1, markersize=6.8, color=C_2X4, label='2×(TP4+EP4) NUMA 隔离双副本', zorder=4)
ax1.plot(x[3:], tp4_y[3:], marker='x', linewidth=1.6, markersize=7, color=C_BAD, linestyle=':', zorder=4)
ax1.plot(x, dp8_y, marker='o', linewidth=2.8, markersize=7.2, color=C_DP8, label='DP8+EP8 + sgl-router（交付方案）', zorder=5)

# Clean non-overlapping annotations for DP8
dp8_offsets = [(14, -15), (0, -14), (16, -13), (4, -17), (0, 12)]
for i, (v, (ox, oy)) in enumerate(zip(dp8_y, dp8_offsets)):
    ax1.annotate(f'{v:,.0f}', (x[i], v), textcoords='offset points', xytext=(ox, oy),
                 ha='center', va='center', fontsize=8.4, fontweight='bold', color=C_DP8)

ax1.annotate('2,729\n(KV/队列受限)', (x[2], tp8_y[2]), textcoords='offset points', xytext=(0, -25),
             ha='center', fontsize=7.6, color=C_TP8)
ax1.annotate('5,358', (x[3], tp4_y[3]), textcoords='offset points', xytext=(-6, 10),
             ha='center', fontsize=8.2, fontweight='bold', color=C_2X4)
ax1.annotate('310 (KV 挤爆崩塌)', (x[4], tp4_y[4]), textcoords='offset points', xytext=(-52, 8),
             ha='center', fontsize=7.6, fontweight='bold', color=C_BAD)
ax1.annotate('2.21× vs TP8 基线', xy=(x[4], dp8_y[4]), xytext=(3.15, 6450),
             ha='center', va='center', fontsize=8.1, fontweight='bold', color='white',
             bbox=dict(boxstyle='round,pad=0.32', facecolor=C_DP8, edgecolor='none'),
             arrowprops=dict(arrowstyle='->', color=C_DP8, lw=1.3, connectionstyle='arc3,rad=-0.12'))

ax1.set_xticks(x)
ax1.set_xticklabels(concs_labels, fontsize=9)
ax1.set_ylabel('聚合输出吞吐 (tok/s)', fontsize=9.5, fontweight='bold', color='#1E293B')
ax1.set_title('A. 严格冷启动 (1K→1K) 聚合吞吐扩展曲线', fontsize=10.2, fontweight='bold', color='#0F172A', pad=10)
ax1.set_ylim(0, 7000)
ax1.set_xlim(-0.3, 4.35)
ax1.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='#CBD5E1', fontsize=8.1)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

# Right: Per-user decode speed vs Median TTFT
ax2.axvspan(0, 5.0, ymin=50/115, ymax=1.0, color=C_SLA, alpha=0.55, zorder=0)
ax2.axvline(5.0, color='#15803D', linestyle=':', linewidth=1.2, alpha=0.8, zorder=1)
ax2.axhline(50.0, color='#15803D', linestyle=':', linewidth=1.2, alpha=0.8, zorder=1)
ax2.text(0.35, 109, '交互 SLA 甜蜜区\n(TTFT ≤ 5s & ≥ 50 tok/s/u)', fontsize=7.8, color='#166534', fontweight='bold', va='top')

ax2.grid(True, linestyle='--', alpha=0.65, color=C_GRID, zorder=0)
ax2.set_axisbelow(True)

tp8_pts = [(2.41, 72.3, '32', (7, 3)), (2.89, 45.5, '64', (-24, -6)), (4.64, 26.2, '128', (-14, -14))]
tp4_pts = [(1.26, 89.7, '32', (6, 3)), (1.69, 60.7, '64', (-28, -2)), (3.20, 39.3, '128', (-27, -7)), (4.90, 26.8, '256', (2, -14))]
dp8_pts = [(1.87, 79.6, '32', (6, 4)), (2.57, 62.8, '64', (7, 2)), (3.71, 35.2, '128', (7, 5)), (5.78, 27.4, '256', (6, 6)), (11.26, 15.8, '512', (-14, 8))]

for pts, col, mk, ls, lbl in [
    (tp8_pts, C_TP8, 's', '--', 'TP8 + DSpark'),
    (tp4_pts, C_2X4, '^', '-', '2×(TP4+EP4)'),
    (dp8_pts, C_DP8, 'o', '-', 'DP8+EP8（交付）'),
]:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax2.plot(xs, ys, marker=mk, linewidth=2.1, markersize=6.2, color=col, linestyle=ls, label=lbl, zorder=4)
    for px, py, tag, (ox, oy) in pts:
        ax2.annotate(f'C={tag}', (px, py), textcoords='offset points', xytext=(ox, oy),
                     fontsize=7.3, color=col, fontweight='bold')

ax2.set_xlabel('中位首字延迟 TTFT (s)', fontsize=9.5, fontweight='bold', color='#1E293B')
ax2.set_ylabel('单用户解码速度 (tok/s/user)', fontsize=9.5, fontweight='bold', color='#1E293B')
ax2.set_title('B. 交互 SLA 帕累托权衡（单用户速度 vs 首字延迟）', fontsize=10.2, fontweight='bold', color='#0F172A', pad=10)
ax2.set_xlim(0, 12.5)
ax2.set_ylim(0, 115)
ax2.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#CBD5E1', fontsize=8.0)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

plt.tight_layout(pad=1.6)
plt.savefig(os.path.join(OUT_DIR, 'fig1_topology_throughput.png'), dpi=240, bbox_inches='tight')
plt.close()

# ==========================================
# FIGURE 2: 18K Multi-Turn Cached & Ablations
# ==========================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.35), gridspec_kw={'width_ratios': [1.15, 1.0]})
fig.patch.set_facecolor('white')

c_lbls = ['C=1', 'C=8', 'C=32', 'C=64', 'C=128', 'C=256']
cx = np.arange(len(c_lbls))
c_agg = [249.1, 1035.4, 1932.3, 2540.8, 3450.9, 4278.6]
c_usr = [272.1, 195.6, 114.5, 72.1, 56.3, 33.4]

ax1.grid(True, axis='y', linestyle='--', alpha=0.65, color=C_GRID, zorder=0)
ax1.set_axisbelow(True)
bars = ax1.bar(cx, c_agg, width=0.55, color='#0D9488', alpha=0.88, edgecolor='#0F766E', linewidth=1.0, label='聚合输出吞吐 (tok/s)', zorder=3)
for b, v in zip(bars, c_agg):
    ax1.text(b.get_x() + b.get_width()/2, v + 100, f'{v:,.0f}', ha='center', va='bottom', fontsize=8.1, fontweight='bold', color='#0F766E')

ax1.set_xticks(cx)
ax1.set_xticklabels(c_lbls, fontsize=8.8)
ax1.set_ylabel('聚合输出吞吐 (tok/s)', fontsize=9.2, fontweight='bold', color='#0F766E')
ax1.set_ylim(0, 5200)
ax1.set_title('A. 18K 多轮热缓存 (~88.9% 命中) 吞吐与单路速率', fontsize=10.0, fontweight='bold', color='#0F172A', pad=10)
ax1.spines['top'].set_visible(False)

ax1_r = ax1.twinx()
ax1_r.plot(cx, c_usr, marker='D', linewidth=2.2, markersize=5.8, color='#EA580C', label='单用户解码速率 (tok/s/u)', zorder=5)
usr_dy = [9, 9, -15, -14, -14, -14]
for i, (v, dy) in enumerate(zip(c_usr, usr_dy)):
    ax1_r.annotate(f'{v:.0f}/u', (cx[i], v), textcoords='offset points', xytext=(0, dy),
                   ha='center', fontsize=7.8, fontweight='bold', color='#C2410C',
                   bbox=dict(boxstyle='round,pad=0.14', facecolor='white', edgecolor='none', alpha=0.75) if i >= 2 else None)
ax1_r.set_ylabel('单用户解码速度 (tok/s/u)', fontsize=9.2, fontweight='bold', color='#C2410C')
ax1_r.set_ylim(0, 365)
ax1_r.spines['top'].set_visible(False)

h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax1_r.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc='upper center', bbox_to_anchor=(0.48, 0.99), ncol=1,
           frameon=True, facecolor='white', edgecolor='#CBD5E1', fontsize=7.8)

# Right: 32K Cold Prefill TTFT + Callout
ax2_sub_labels = ['TP8 基线\n(32K×1 首字)', '2×(TP4+EP4)\n(32K×1 首字)', 'DP8+EP8\n(32K×1 首字)']
ttft_32k = [6.61, 5.60, 2.15]
y_pos = np.arange(len(ax2_sub_labels))
colors_32k = [C_TP8, C_2X4, C_DP8]

ax2.grid(True, axis='x', linestyle='--', alpha=0.65, color=C_GRID, zorder=0)
ax2.set_axisbelow(True)
hbars = ax2.barh(y_pos, ttft_32k, height=0.50, color=colors_32k, alpha=0.9, zorder=3)
for b, v in zip(hbars, ttft_32k):
    tag = f' {v:.2f} s  (3.07× 加速!)' if v < 3 else f' {v:.2f} s'
    ax2.text(v + 0.14, b.get_y() + b.get_height()/2, tag, va='center', ha='left',
             fontsize=8.5, fontweight='bold',
             color=C_DP8 if v < 3 else '#334155')

ax2.set_yticks(y_pos)
ax2.set_yticklabels(ax2_sub_labels, fontsize=8.6)
ax2.invert_yaxis()
ax2.set_xlabel('32K 冷启动单并发首字延迟 TTFT (s，越低越好)', fontsize=9.0, fontweight='bold', color='#1E293B')
ax2.set_xlim(0, 8.6)
ax2.set_title('B. 32K 长上下文冷启动首字延迟对比', fontsize=10.0, fontweight='bold', color='#0F172A', pad=10)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

callout = (
    '反面消融提示（纯 HBM vs 过早挂载 L3 NVMe）：\n'
    '2×(TP4+EP4) @ C=128：纯 HBM 达 3,647 tok/s (TTFT 3.20s)；\n'
    '在 L2 主机内存未饱和前过早开启 L3 NVMe，吞吐骤降至 268 tok/s (TTFT 177.5s)。'
)
ax2.text(0.0, -0.27, callout, transform=ax2.transAxes, fontsize=7.6, color='#991B1B',
         va='top', ha='left',
         bbox=dict(boxstyle='round,pad=0.45', facecolor='#FEF2F2', edgecolor='#FCA5A5', linewidth=0.9))

plt.tight_layout(pad=1.6)
plt.savefig(os.path.join(OUT_DIR, 'fig2_cached_and_ablation.png'), dpi=240, bbox_inches='tight')
plt.close()
print('Refined charts generated!')
