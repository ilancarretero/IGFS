# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------
# IGFS - Stage 5: publication-ready bar charts, textured variant
#
# Same figure as final_bars_visualization with hatched bars, so the groups stay
# readable in grayscale print.
# -----------------------------------------------------------------------------

"""
Combined bars_visualization + bars_visualization_utils.
Generates bar plots with 500 DPI and styling requested:
- All plot borders (spines) visible
- Bold X/Y axis labels and tick labels
- Bold legend
- Gridlines aligned with tick marks (both axes)
- Bars translucent (alpha=0.8) and textured (hatches)
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import argparse

# ---------------- Data filter / wrangling utils ----------------
def data_filter_all_vars(df_, regex: str, n_sel_vars=None):
    """
    Filter rows by fs_method prefix (regex is used as startswith pattern here).
    n_sel_vars accepted for compatibility but ignored to mimic previous behaviour
    where 'all' kept regardless of n_sel_vars.
    """
    mask = df_['fs_method'].str.startswith(regex)
    return df_[mask].copy()

def data_wrangling(df_list):
    """
    For each dataframe in the list, compute mean/std of AUC grouped by model.
    Returns list of dataframes with columns: model, mean, std
    """
    df_list_mean_std = []
    for df in df_list:
        df_grouped = df.groupby(['model'])['AUC'].agg(['mean', 'std']).reset_index()
        df_list_mean_std.append(df_grouped)
    return df_list_mean_std

# ---------------- Visualization ----------------
def viz_res_igfs(df_list_mean_std, legend_names, args, viz_path):
    """
    Create grouped bar chart with errorbars and the requested visual style.
    Saves PNG with dpi=500.
    """
    os.makedirs(viz_path, exist_ok=True)

    # four blue variations (dark -> light)
    colors = ['#08306B', '#2B6CB0', '#5BA3E5', '#B9D7F5']
    # hatch patterns to differentiate bars
    hatches = ['/', '\\', 'x', 'o']

    sns.set_style("white")
    n_groups = df_list_mean_std[0]['model'].nunique()
    ML_models_name = df_list_mean_std[0]['model'].tolist()
    n_bars = len(df_list_mean_std)
    width = 1.0 / (n_bars + 1) if n_bars > 0 else 0.6
    mov = [width * i for i in range(n_bars)]

    fig, ax = plt.subplots()
    fig.set_size_inches(9, 6)
    equidistant_pos = np.arange(n_groups)

    # plot bars + errorbars with blue shades and hatch patterns
    for i in range(n_bars):
        y = df_list_mean_std[i]
        color = colors[i % len(colors)]
        hatch = hatches[i % len(hatches)]
        bars = ax.bar(equidistant_pos + mov[i], y['mean'], width=width,
                      label=legend_names[i], alpha=0.8, color=color,
                      edgecolor='black', linewidth=0.6, hatch=hatch)
        ax.errorbar(equidistant_pos + mov[i], y['mean'], yerr=y['std'], fmt='o',
                    color='gray', alpha=0.6, capsize=3, markersize=3)

    # ticks & labels (larger + bold)
    xt_positions = equidistant_pos + (mov[-1] / 2 if mov else 0)
    ax.set_xticks(xt_positions)
    ax.set_xticklabels(ML_models_name, fontsize=13, fontweight='bold')
    ax.set_xlabel('ML models', fontweight='bold', fontsize=15)
    ax.set_ylabel('AUC', fontweight='bold', fontsize=15)
    # no title

    # bold spines (full border)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.8)
        spine.set_color('black')

    # tick label styling
    ax.tick_params(axis='x', which='major', labelsize=13)
    ax.tick_params(axis='y', which='major', labelsize=13)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontweight('bold')

    # grid aligned with ticks
    ax.grid(True, which='major', axis='both', linestyle='--', color='lightgray', linewidth=0.8)
    ax.set_axisbelow(True)

    # legend with bold text and frame (show hatch in legend)
    leg = ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18),
                    fancybox=True, shadow=False, ncol=min(4, n_bars), frameon=True, fontsize=13)
    for text in leg.get_texts():
        text.set_fontweight('bold')
    if leg.get_frame() is not None:
        leg.get_frame().set_linewidth(1.2)
        leg.get_frame().set_edgecolor('black')

    plt.tight_layout()
    out_fname = os.path.join(viz_path, f'ML_models_rand_all_igfs_{args.db}.png')
    plt.savefig(out_fname, dpi=500, bbox_inches='tight')
    plt.show()
    plt.close(fig)

# ---------------- Main (merged logic) ----------------
def main(args):
    viz_path = './reports/figures/'
    trial_val_loss = '_best_v_loss_acc_mod'
    trial = trial_val_loss

    if args.db == 'all':
        res_path_colon_mm = args.root_data_path + 'colon' + '/' + 'results/' + 'colon' + '_results_igfs_' + 'mean_median' + trial + '.csv'
        res_path_colon_mmm = args.root_data_path + 'colon' + '/' + 'results/' + 'colon' + '_results_igfs_' + 'mode_mean_median' + trial + '.csv'
        res_path_leukemia_mm = args.root_data_path + 'leukemia' + '/' + 'results/' + 'leukemia' + '_results_igfs_' + 'mean_median' + trial + '.csv'
        res_path_leukemia_mmm = args.root_data_path + 'leukemia' + '/' + 'results/' + 'leukemia' + '_results_igfs_' + 'mode_mean_median' + trial + '.csv'
        res_path_crohn_mm = args.root_data_path + 'crohn' + '/' + 'results/' + 'crohn' + '_results_igfs_' + 'mean_median' + trial + '.csv'
        res_path_crohn_mmm = args.root_data_path + 'crohn' + '/' + 'results/' + 'crohn' + '_results_igfs_' + 'mode_mean_median' + trial + '.csv'
        res_path_colon_soa = './data/processed/' + 'colon' + '/' + 'results/' + 'colon' + '_results_SOA_all_good.csv'
        res_path_leukemia_soa = './data/processed/' + 'leukemia' + '/' + 'results/' + 'leukemia' + '_results_SOA_all_good.csv'
        res_path_crohn_soa = './data/processed/' + 'crohn' + '/' + 'results/' + 'crohn' + '_results_SOA_all_good.csv'
    else:
        res_path_mm = args.root_data_path + args.db + '/' + 'results/' + args.db + '_results_igfs_' + 'mean_median' + trial + '.csv'
        res_path_mmm = args.root_data_path + args.db + '/' + 'results/' + args.db + '_results_igfs_' + 'mode_mean_median' + trial + '.csv'
        res_path_soa = './data/processed/' + args.db + '/' + 'results/' + args.db + '_results_SOA_all_good.csv'

    # Read CSVs
    if args.db == 'all':
        colon_df_mm = pd.read_csv(res_path_colon_mm)
        colon_df_mmm = pd.read_csv(res_path_colon_mmm)
        colon_df_soa = pd.read_csv(res_path_colon_soa)
        colon_df = pd.concat([colon_df_mm, colon_df_mmm, colon_df_soa], ignore_index=True)

        leukemia_df_mm = pd.read_csv(res_path_leukemia_mm)
        leukemia_df_mmm = pd.read_csv(res_path_leukemia_mmm)
        leukemia_df_soa = pd.read_csv(res_path_leukemia_soa)
        leukemia_df = pd.concat([leukemia_df_mm, leukemia_df_mmm, leukemia_df_soa], ignore_index=True)

        crohn_df_mm = pd.read_csv(res_path_crohn_mm)
        crohn_df_mmm = pd.read_csv(res_path_crohn_mmm)
        crohn_df_soa = pd.read_csv(res_path_crohn_soa)
        crohn_df = pd.concat([crohn_df_mm, crohn_df_mmm, crohn_df_soa], ignore_index=True)

        df = pd.concat([colon_df, leukemia_df, crohn_df], ignore_index=True)
    else:
        df_mm = pd.read_csv(res_path_mm)
        df_mmm = pd.read_csv(res_path_mmm)
        df_soa = pd.read_csv(res_path_soa)
        df = pd.concat([df_mm, df_mmm, df_soa], ignore_index=True)

    if args.comparison == 'selector':
        regex = ['igfs_mean', 'igfs_median', 'igfs_mode_mean', 'igfs_mode_median']
    elif args.comparison == 'type':
        regex = ['igfs_' + args.type + '_acc', 'igfs_' + args.type + '_full']
    elif args.comparison == 'samples':
        regex = ['igfs_' + args.type + '_' + args.samples + '_neg',
                 'igfs_' + args.type + '_' + args.samples + '_pos',
                 'igfs_' + args.type + '_' + args.samples + '_pos_neg']
    elif args.comparison == 'all_rand_igfs':
        regex = ['igfs_mode_mean_acc_pos_neg', 'all', 'random']
    else:
        regex = [args.comparison]

    df_list = []
    for pat in regex:
        result_df = data_filter_all_vars(df, pat, args.vars)
        df_list.append(result_df)
    df_list_mean_std = data_wrangling(df_list)

    igfs_names = [x.replace('igfs_', '') for x in regex]
    viz_res_igfs(df_list_mean_std, igfs_names, args, viz_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    GLOBAL_DATA_PATH = './data/processed/'
    parser.add_argument('--root_data_path', default=GLOBAL_DATA_PATH, type=str)
    parser.add_argument('--db', default='colon', type=str)
    parser.add_argument('--vars', default=30, type=int)
    parser.add_argument('--comparison', default='selector', type=str)
    parser.add_argument('--type', default='mode_mean', type=str)
    parser.add_argument('--samples', default='acc', type=str)
    args = parser.parse_args()
    main(args)