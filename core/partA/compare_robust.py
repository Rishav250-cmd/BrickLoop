"""Chart + markdown table comparing robustness results.
usage: python compare_robust.py <out.png> <out.md>"""
import sys, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROB = r'D:/Downloads/Computer vision 2.0/work/robust'
CONDS = ['original', 'dark', 'overexposed', 'warm_light', 'cool_light', 'hard_shadows', 'spotlight',
         'blur_noise', 'new_background', 'new_background_dark']
LABEL = {'original': 'Original', 'dark': 'Dark (35% light + noise)', 'overexposed': 'Overexposed (1.9x)',
         'warm_light': 'Warm light', 'cool_light': 'Cool light', 'hard_shadows': 'Hard cast shadows',
         'spotlight': 'Spotlight / uneven light', 'blur_noise': 'Blur + noise + JPEG',
         'new_background': 'Unseen background', 'new_background_dark': 'Unseen background + dark'}
r3 = json.load(open(f'{ROB}/results_round3.json'))
r4 = json.load(open(f'{ROB}/results_round4.json'))
SERIES = [('Round 3 (before)', r3, ''), ('Round 4 (augmented)', r4, ''),
          ('Round 4 + CLAHE preprocessing', r4, '_clahe')]
COLORS = ['#257de0', '#f47230', '#00b894']
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'

fig, axes = plt.subplots(1, 2, figsize=(15, 7.5), sharey=True)
y = np.arange(len(CONDS))[::-1]
h = 0.26
for ax, (key, title) in zip(axes, [('frames_correct', 'Frames with all 22 parts correct (%)'),
                                   ('mask_map', 'Mask mAP50-95 (%)')]):
    for i, (name, res, suf) in enumerate(SERIES):
        vals = [100 * res[c + suf][key] for c in CONDS]
        ax.barh(y + (1 - i) * h, vals, height=h - 0.04, color=COLORS[i], label=name, zorder=3)
    ax.set_title(title, loc='left', color=INK, fontsize=12, pad=10)
    ax.set_xlim(0, 100)
    ax.grid(axis='x', color=GRID, zorder=0)
    for s in ['top', 'right', 'left']:
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
axes[0].axvline(100 * r4['original']['frames_correct'], color=INK2, ls='--', lw=1, zorder=4)
axes[0].text(100 * r4['original']['frames_correct'] + 1, y[-1] - 0.55,
             'highest score possible for the model alone:\n71 video-3 frames hide one L-beam\n(the annotation pipeline adds it back)',
             color=INK2, fontsize=8.5, va='center')
axes[0].set_yticks(y)
axes[0].set_yticklabels([LABEL[c] for c in CONDS], color=INK)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper left', ncol=3, frameon=False, bbox_to_anchor=(0.01, 1.0), labelcolor=INK)
fig.suptitle('Robustness to lighting and background (205 held-out frames per condition)',
             x=0.01, y=1.05, ha='left', fontsize=14, color=INK)
fig.tight_layout()
fig.savefig(sys.argv[1], dpi=130, bbox_inches='tight')

rows = ['| Condition | R3 frames correct | R4 frames correct | R4+CLAHE frames correct | R3 mask mAP50-95 | R4 mask mAP50-95 | R4+CLAHE mask mAP50-95 |',
        '|---|---|---|---|---|---|---|']
for c in CONDS:
    rows.append(f"| {LABEL[c]} | {100*r3[c]['frames_correct']:.1f}% | {100*r4[c]['frames_correct']:.1f}% | "
                f"{100*r4[c+'_clahe']['frames_correct']:.1f}% | {r3[c]['mask_map']:.3f} | {r4[c]['mask_map']:.3f} | "
                f"{r4[c+'_clahe']['mask_map']:.3f} |")
open(sys.argv[2], 'w').write('\n'.join(rows) + '\n')
print('\n'.join(rows))
