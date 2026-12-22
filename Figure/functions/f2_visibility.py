"""Render the four panels of Figure 2 from the plotted data tables."""
import numpy as np
import matplotlib.pyplot as plt

from f2_decision_limits import CONTROL_LOW_COPY, CONTROL_NONE


def visibility_figure(a, b, c, d, config, colors, construct_order, construct_colors):
    """Render exact exported plotting tables on a fixed 170 by 125 mm canvas."""
    fig = plt.figure(figsize=(config['figure_sizes']['full_width']['width_mm']/25.4, 125/25.4))
    grid = fig.add_gridspec(2, 2, left=.10, right=.985, bottom=.10, top=.93,
                          wspace=.39, hspace=.93, height_ratios=[1, 1])
    inner = grid[0, 0].subgridspec(2, 1, hspace=.20)
    aa = [fig.add_subplot(inner[0]), fig.add_subplot(inner[1])]
    aa[1].sharex(aa[0])
    display_hours = sorted(a.time_h.unique())
    if len(display_hours) != 2:
        raise ValueError('Panel A requires exactly two displayed time points.')
    for ax, hour in zip(aa, display_hours):
        for j, condition in enumerate(('inducible', 'fixed_control')):
            rows = a.loc[(a.time_h == hour) & (a.condition == condition)]
            edges = np.r_[rows.bin_left.to_numpy(), rows.bin_right.iloc[-1]]
            role = 'Inducible' if condition == 'inducible' else 'Low copy'
            ax.stairs(rows.normalized_frequency, edges, color=colors[condition], linewidth=.8,
                      label=role if ax is aa[0] else None)
        excess = rows.pairwise_excess_DNA_Mbp_per_cell.iloc[0]
        ax.text(.98, .82, f'Excess DNA {excess:.2f} Mbp cell⁻¹',
                color='0.15', transform=ax.transAxes, ha='right', va='top', fontsize=7)
        ax.text(.03, .93, f'{hour} h', transform=ax.transAxes, va='top', fontsize=8)
        ax.set(xscale='log', xlim=(a.bin_left.min(), a.bin_right.max()), ylim=(0, 1.12), yticks=[0, 1])
    aa[0].tick_params(labelbottom=False)
    aa[0].legend(loc='lower right', bbox_to_anchor=(1, 1.01), ncol=2,
                 fontsize=7, handlelength=1.2, columnspacing=.9, borderaxespad=0)
    aa[1].set_xlabel('DRAQ5 signal [a.u.]')
    p0, p1 = aa[0].get_position(), aa[1].get_position()
    fig.text(.025, (p0.y1+p1.y0)/2, 'Normalized frequency', rotation=90, va='center', fontsize=9)

    axb = fig.add_subplot(grid[0, 1])
    axb.axvspan(.5, 2.5, color='#7F7F7F', alpha=.07, lw=0)
    axb.axvspan(2.75, 7.75, color='#0072B2', alpha=.045, lw=0)
    for construct, rows in b.groupby('construct_id', sort=False):
        row = rows.iloc[0]
        axb.scatter(rows.plot_x, rows.Mean_total_DNA_Mbp, s=16,
                    color=construct_colors.get(construct, '#21355F'), edgecolor='black', linewidth=.3, zorder=3)
        axb.errorbar(row.position, row.group_mean, yerr=row.group_sd, fmt='_', color='black',
                     markersize=7, capsize=2, elinewidth=.8, zorder=4)
    labels = b.drop_duplicates('construct_id').set_index('construct_id').loc[list(construct_order)]
    axb.set_xticks(labels.position, labels.label, rotation=55, ha='right', rotation_mode='anchor')
    axb.set(xlim=(.5, 7.75), ylabel='Total DNA [Mbp cell⁻¹]')
    axb.tick_params(axis='x', pad=2)

    axc = fig.add_subplot(grid[1, 0])
    for identity, color, marker, label in (
        (CONTROL_NONE, '#4D4D4D', 'o', 'Plasmid-free'),
        (CONTROL_LOW_COPY, '#8C564B', 'D', 'Low-copy')):
        part = c.loc[c.control_identity == identity]
        axc.scatter(part.time_h, part.calibrated_total_DNA_Mbp, s=14, color=color,
                    marker=marker, edgecolor='black', linewidth=.25, label=label, zorder=3)
    limits = c.drop_duplicates('time_h').sort_values('time_h')
    axc.plot(limits.time_h, limits.background_mean_Mbp, color='black', label='Mean')
    multiplier = limits.threshold_sd_multiplier.iloc[0]
    axc.plot(limits.time_h, limits.threshold_Mbp, '--', color='#0072B2', label=f'Mean + {multiplier:g} SD')
    axc.set(xlabel='Cultivation time [h]', ylabel='Total DNA [Mbp cell⁻¹]', xlim=(.5, 10.5), xticks=[1, 4, 7, 10])
    axc.legend(loc='upper right', fontsize=8, handlelength=1.2, labelspacing=.2)

    axd = fig.add_subplot(grid[1, 1])
    for hour, part in d.groupby('time_h', sort=True):
        part = part.sort_values('plasmid_size_kbp')
        color = plt.get_cmap('YlOrBr')(.43) if hour == 1 else plt.get_cmap('YlGnBu')(.37+.12*(hour-6))
        axd.plot(part.plasmid_size_kbp, part.minimum_detectable_PCN, color=color, marker='o', markersize=3, label=f'{hour:g} h')
        axd.fill_between(part.plasmid_size_kbp, part.minimum_detectable_PCN_lower,
                         part.minimum_detectable_PCN_upper, color=color, alpha=.12, lw=0)
    axd.set(xlabel='Plasmid size [kbp]', ylabel='Copies needed [copies cell⁻¹]', xticks=[5, 10, 15, 20, 25])
    axd.legend(loc='upper right', fontsize=8, handlelength=1.4, labelspacing=.2)
    for letter, ax in zip('ABCD', (aa[0], axb, axc, axd)):
        panel_x = -.02 if letter == 'D' else -.15
        ax.text(panel_x, 1.05, letter, transform=ax.transAxes, fontweight='bold',
                fontsize=config['text']['panel_labelsize'], va='bottom')
    return fig
