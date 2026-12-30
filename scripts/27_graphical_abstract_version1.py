import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
from PIL import Image
FIGDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figures')
DARK = '#1a202c'
MUTED = '#4a5568'
INSET_CAPTION = '#555555'
BG = '#eef2f7'
CARD = '#ffffff'
CANVAS_W = 19.0
CANVAS_H = 10.6
CW, GAP = (5.6, 0.95)
X0 = (CANVAS_W - 3 * CW - 2 * GAP) / 2

def _crop_featurespace():
    im = Image.open(os.path.join(FIGDIR, 'fig5_feature_space.png'))
    w, h = im.size
    crop = im.crop((int(w * 0.02), int(h * 0.03), int(w * 0.5), int(h * 0.5)))
    out = os.path.join(FIGDIR, '_crop_input_featurespace.png')
    crop.save(out)
    return out

def _crop_pareto():
    im = Image.open(os.path.join(FIGDIR, 'fig6_pareto_frontier.png'))
    w, h = im.size
    crop = im.crop((int(w * 0.02), int(h * 0.1), int(w * 0.98), int(h * 0.96)))
    out = os.path.join(FIGDIR, '_crop_method_pareto.png')
    crop.save(out)
    return out

def _crop_headline():
    im = Image.open(os.path.join(FIGDIR, 'fig1_headline_collapse.png'))
    w, h = im.size
    crop = im.crop((int(w * 0.02), int(h * 0.12), int(w * 0.98), int(h * 0.9)))
    out = os.path.join(FIGDIR, '_crop_discovery_headline.png')
    crop.save(out)
    return out

def inset_image(ax, cx, cy, w, path):
    im = plt.imread(path)
    aspect = im.shape[0] / im.shape[1]
    h = w * aspect
    ax.imshow(im, extent=(cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2), zorder=4)
    border = plt.Rectangle((cx - w / 2, cy - h / 2), w, h, fill=False, edgecolor='#cbd5e0', linewidth=1.0, zorder=5)
    ax.add_patch(border)
    return h

def shadow_card(ax, cx, cy, w, h, header_color=None, header_h=0.58):
    shadow = FancyBboxPatch((cx - w / 2 + 0.08, cy - h / 2 - 0.08), w, h, boxstyle='round,pad=0,rounding_size=0.2', linewidth=0, facecolor='#9aa7b8', alpha=0.35, zorder=1)
    ax.add_patch(shadow)
    card = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle='round,pad=0,rounding_size=0.2', linewidth=1.2, edgecolor='#d6dde5', facecolor=CARD, zorder=2)
    ax.add_patch(card)
    if header_color:
        top = cy + h / 2
        header_patch = FancyBboxPatch((cx - w / 2, top - header_h), w, header_h, boxstyle='round,pad=0,rounding_size=0.2', linewidth=0, facecolor=header_color, zorder=3)
        ax.add_patch(header_patch)
    return cy + h / 2

def header(ax, cx, top, text, color='white'):
    ax.text(cx, top - 0.3, text, fontsize=15, weight='bold', ha='center', va='center', color=color, zorder=4)

def body_text(ax, x, y, text, fontsize=9.8, color=DARK, ha='center', weight='normal', style='normal'):
    ax.text(x, y, text, fontsize=fontsize, color=color, ha=ha, va='center', weight=weight, style=style, zorder=4, wrap=True)

def divider(ax, cx, y, w, color='#cbd5e0'):
    ax.plot([cx - w / 2 + 0.3, cx + w / 2 - 0.3], [y, y], color=color, lw=1.2, zorder=4)

def node_network_icon(ax, cx, cy, w, h, color='#2166ac'):
    in_y = np.linspace(cy - h * 0.3, cy + h * 0.3, 3)
    hid_y = np.linspace(cy - h * 0.4, cy + h * 0.4, 4)
    out_y = np.linspace(cy - h * 0.15, cy + h * 0.15, 2)
    xin, xhid, xout = (cx - w * 0.35, cx, cx + w * 0.35)
    for y1 in in_y:
        for y2 in hid_y:
            ax.plot([xin, xhid], [y1, y2], color=color, alpha=0.25, lw=0.8, zorder=4)
    for y1 in hid_y:
        for y2 in out_y:
            ax.plot([xhid, xout], [y1, y2], color=color, alpha=0.25, lw=0.8, zorder=4)
    for y in in_y:
        ax.add_patch(Circle((xin, y), 0.05, facecolor=color, edgecolor='black', lw=0.5, zorder=5))
    for y in hid_y:
        ax.add_patch(Circle((xhid, y), 0.05, facecolor='#fdae61', edgecolor='black', lw=0.5, zorder=5))
    for y in out_y:
        ax.add_patch(Circle((xout, y), 0.06, facecolor='#d6604d', edgecolor='black', lw=0.5, zorder=5))

def mini_bar(ax, cx, cy, values, labels, colors, w, h, ylim):
    n = len(values)
    bw = w / (n * 1.8)
    x0 = cx - w / 2 + bw
    lo, hi = ylim
    for i, (v, lab, col) in enumerate(zip(values, labels, colors)):
        x = x0 + i * (w - 2 * bw) / max(n - 1, 1)
        bar_h = (v - lo) / (hi - lo) * h
        ax.add_patch(plt.Rectangle((x - bw / 2, cy - h / 2), bw, max(bar_h, 0.01), facecolor=col, edgecolor='black', lw=0.6, zorder=4))
        ax.text(x, cy - h / 2 - 0.14, lab, fontsize=8.2, ha='center', va='top', color=DARK, zorder=4)
        ax.text(x, cy - h / 2 + max(bar_h, 0.01) + 0.06, f'{v:.2f}', fontsize=8.2, ha='center', va='bottom', color=DARK, zorder=4, weight='bold')
    ax.plot([cx - w / 2, cx + w / 2], [cy - h / 2, cy - h / 2], color='#a0aec0', lw=1, zorder=3)

def named_box(ax, cx, cy, w, h, name, sub, color):
    box = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle='round,pad=0,rounding_size=0.08', linewidth=1.0, edgecolor='black', facecolor=color, zorder=4)
    ax.add_patch(box)
    ax.text(cx, cy + 0.08, name, fontsize=10.5, weight='bold', ha='center', va='center', color='white', zorder=5)
    ax.text(cx, cy - 0.17, sub, fontsize=8, ha='center', va='center', color='white', zorder=5)

def build():
    path_fs = _crop_featurespace()
    path_pareto = _crop_pareto()
    path_headline = _crop_headline()
    fig, ax = plt.subplots(figsize=(CANVAS_W, CANVAS_H))
    ax.set_xlim(0, CANVAS_W)
    ax.set_ylim(0, CANVAS_H)
    ax.set_aspect('equal')
    ax.axis('off')
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.text(CANVAS_W / 2, CANVAS_H - 0.55, 'Does simulation-trained ML for MOF CO$_2$ capture generalize to real materials?', fontsize=16, weight='bold', ha='center', va='center', color=DARK)
    card_h = 7.9
    card_cy = 1.35 + card_h / 2
    centers = [X0 + CW / 2, X0 + CW + GAP + CW / 2, X0 + 2 * (CW + GAP) + CW / 2]
    cx = centers[0]
    top = shadow_card(ax, cx, card_cy, CW, card_h, header_color='#2166ac')
    header(ax, cx, top, 'INPUT')
    named_box(ax, cx - 1.15, top - 1.15, 2.0, 0.65, 'Simulated (hMOF)', '137,652 rows', '#2166ac')
    named_box(ax, cx + 1.15, top - 1.15, 2.0, 0.65, 'Real (NIST ISODB)', '43 verified materials', '#b2182b')
    body_text(ax, cx, top - 1.85, 'Every real material individually verified\nagainst its primary source', fontsize=9, color=MUTED)
    divider(ax, cx, top - 2.35, CW)
    body_text(ax, cx, top - 2.85, '137,695 total CO$_2$-uptake records', fontsize=12.5, weight='bold')
    divider(ax, cx, top - 3.35, CW)
    inset_cy = top - 4.7
    inset_w = 2.6
    inset_h = inset_image(ax, cx, inset_cy, inset_w, path_fs)
    cap_y = inset_cy - inset_h / 2 - 0.3
    divider(ax, cx, cap_y - 0.35, CW)
    body_text(ax, cx, cap_y - 0.75, 'Real materials sit outside the simulated\nfeature-space distribution (MMD 9.6$\\times$ null)', fontsize=8.8, color=MUTED)
    cx = centers[1]
    top = shadow_card(ax, cx, card_cy, CW, card_h, header_color='#d4a017')
    header(ax, cx, top, 'METHOD')
    node_network_icon(ax, cx, top - 1.25, 2.8, 1.2)
    body_text(ax, cx, top - 2.1, '24 model families, trained simulated,\nevaluated zero-shot on real materials', fontsize=9.3)
    divider(ax, cx, top - 2.6, CW)
    body_text(ax, cx, top - 3.1, 'Best in-distribution $R^2=0.20$\n(CatBoost)', fontsize=10, weight='bold')
    divider(ax, cx, top - 3.6, CW)
    inset_cy = top - 5.15
    inset_h = inset_image(ax, cx, inset_cy, 4.0, path_pareto)
    cap_y = inset_cy - inset_h / 2 - 0.3
    divider(ax, cx, cap_y - 0.35, CW)
    body_text(ax, cx, cap_y - 0.75, 'SHAP, bias--variance, UMAP, and a\npermutation feature-sensitivity suite', fontsize=8.8, color=MUTED)
    cx = centers[2]
    top = shadow_card(ax, cx, card_cy, CW, card_h, header_color='#b2182b')
    header(ax, cx, top, 'DISCOVERY')
    mini_bar(ax, cx, top - 1.5, [0.2, -0.11, -0.13], ['Best\nin-dist.', 'Best\nzero-shot', 'Naive\nbaseline'], ['#999999', '#b2182b', '#fdae61'], 3.8, 1.15, (-0.3, 0.3))
    body_text(ax, cx, top - 2.75, 'Every one of 24 models collapses to\nnegative zero-shot $R^2$', fontsize=9.3)
    divider(ax, cx, top - 3.25, CW)
    body_text(ax, cx, top - 3.85, 'Best zero-shot model barely beats\na naive training-mean baseline', fontsize=10, weight='bold')
    divider(ax, cx, top - 4.75, CW)
    inset_cy = top - 6.2
    inset_h = inset_image(ax, cx, inset_cy, 4.2, path_headline)
    cap_y = inset_cy - inset_h / 2 - 0.3
    for c1, c2 in zip(centers[:-1], centers[1:]):
        arr = FancyArrowPatch((c1 + CW / 2 + 0.12, card_cy), (c2 - CW / 2 - 0.12, card_cy), arrowstyle='-|>', mutation_scale=22, color='#4a5568', lw=2.2, zorder=6)
        ax.add_patch(arr)
    ribbon_w = centers[2] + CW / 2 - (centers[0] - CW / 2)
    ribbon_x0 = centers[0] - CW / 2
    ribbon = FancyBboxPatch((ribbon_x0, 0.35), ribbon_w, 0.9, boxstyle='round,pad=0,rounding_size=0.1', linewidth=0, facecolor='#1a365d', zorder=4)
    ax.add_patch(ribbon)
    ax.text(CANVAS_W / 2, 0.8, 'Simulation-trained MOF CO$_2$-capture models do not generalize to real, measured adsorption', fontsize=12.5, weight='bold', ha='center', va='center', color='white', zorder=5)
    ax.add_patch(plt.Rectangle((0.12, 0.12), CANVAS_W - 0.24, CANVAS_H - 0.24, fill=False, edgecolor='black', lw=1.6, zorder=1000))
    fig.savefig(os.path.join(FIGDIR, 'graphical_abstract_Version1.png'), dpi=280, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print('saved graphical_abstract_Version1.png')
if __name__ == '__main__':
    build()
