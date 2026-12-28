"""Fig. 2 (audit of campaign 1) and Fig. S6 (campaign and board effects), drawn from the tables in results/.

Usage, from the repository root, after analysis/audit_campaign1.py:  python analysis/plot_fig2_figS6.py
Writes Fig2_audit_swap.pdf and FigS6_campaign_board.pdf to figures/. Code written with the help of Claude (Anthropic)."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; BLUE, GREY, ORANGE = '#0B5FA5', '#8A8A8A', '#B5651D'
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.titlelocation': 'left', 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'pdf.fonttype': 42})


def fig2():
    u = pd.read_csv(ROOT / 'results' / 'audit_campaign1_units.csv')
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True, layout='constrained')
    for a, col, title, letter in ((ax[0], 'recorded', 'Electrode roles as recorded', 'a'), (ax[1], 'corrected', 'Electrode roles corrected', 'b')):
        f, v = u['flagged_' + col] == 1, u['score_' + col]
        a.axvspan(0, 0.4, color='#EFEFEF', lw=0, zorder=0)
        a.scatter(u.contrast[f], v[f], s=16, color=BLUE, label='Flagged', zorder=3)
        a.scatter(u.contrast[~f], v[~f], s=16, facecolor='white', edgecolor=GREY, lw=.9, label='Not flagged', zorder=2)
        a.axhline(u.limit[0], color=ORANGE, ls='--', lw=1, label='Conformal limit')
        a.set(title=title, xlim=(-.03, 1.5), xlabel=r'Role contrast |ln($A_{CE}/A_{RE}$)|')
        a.text(-.1, 1.02, letter, transform=a.transAxes, fontsize=10, fontweight='bold')
    ax[0].set_ylabel('Counterfactual swap score $s$')
    fig.legend(*ax[0].get_legend_handles_labels(), loc='outside lower center', ncols=3)
    fig.savefig(ROOT / 'figures' / 'Fig2_audit_swap.pdf', bbox_inches='tight'); plt.close(fig)


def figS6():
    q = pd.read_csv(ROOT / 'results' / 'rq2_efek_papan_kampanye.csv')
    names = [('|Z| 1 Hz', '|Z| at 1 Hz'), ('|Z| 1 kHz', '|Z| at 1 kHz'), ('Kapasitansi', 'Capacitance'), ('Puncak DPV', 'DPV peak')]
    fig, ax = plt.subplots(1, 3, figsize=(6.4, 2.1), sharey=True, layout='constrained'); handles = {}
    for a, effect, title in zip(ax, q.efek.unique(), ('Campaign 2 vs 1 (board B)', 'Board A vs B', 'Board C vs B')):
        for i, (key, _) in enumerate(names):
            r = q[(q.respons == key) & (q.efek == effect)].iloc[0]; ex = r.ci_bawah > 1 or r.ci_atas < 1
            handles['CI excludes 1' if ex else 'CI includes 1'] = a.errorbar(
                r.rasio, i, xerr=[[r.rasio - r.ci_bawah], [r.ci_atas - r.rasio]], fmt='o' if ex else 's',
                color=BLUE if ex else GREY, mfc=BLUE if ex else 'white', ms=4.5, lw=1.3)
        a.axvline(1, color='black', ls=':', lw=.8); a.set_xscale('log'); a.set_xlim(.45, 2.1)
        a.set_xticks([.5, .7, 1, 1.4, 2], ['0.5', '0.7', '1', '1.4', '2']); a.minorticks_off(); a.set(title=title, xlabel='Ratio (95% CI)')
    ax[0].set_yticks(range(4), [n for _, n in names]); ax[0].set_ylim(3.5, -.5)
    fig.legend(handles.values(), handles.keys(), loc='outside lower center', ncols=2)
    fig.savefig(ROOT / 'figures' / 'FigS6_campaign_board.pdf', bbox_inches='tight'); plt.close(fig)


if __name__ == '__main__':
    (ROOT / 'figures').mkdir(exist_ok=True); fig2(); figS6()
