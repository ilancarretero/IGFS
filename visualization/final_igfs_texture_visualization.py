# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------
# IGFS - Stage 5: publication-ready IGFS ablation bar charts, textured variant
#
# Hatched version of final_igfs_bars_visualization, used for the ablation figures
# that carry four series at once.
# -----------------------------------------------------------------------------

"""
Combined single script: reads data (like igfs_bars_visualization) and uses
the plotting style from final_bars_visualization.

- Saves PNG at 500 dpi
- Bold X/Y labels and tick labels
- All spines visible
- Grid aligned with ticks
- Legend bold
- Bars alpha=0.8, blue variations + different hatches to differentiate
"""
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch

# ---------------- Data filter / wrangling ----------------
def data_filter(df_, regex, n_sel_vars):
    mask = (df_['fs_method'].str.startswith(regex)) & (df_['n_sel_vars'] == n_sel_vars)
    return df_[mask].copy()

def data_filter_all_vars(df_, regex):
    mask = df_['fs_method'].str.startswith(regex)
    return df_[mask].copy()

def data_wrangling(df_list):
    """
    For each dataframe in df_list produce grouped dataframe with columns:
    ['n_sel_vars','model','mean','std'] (same behaviour as igfs_bars_visualization_utils)
    """
    out = []
    for df in df_list:
        grouped = df.groupby(['n_sel_vars', 'model'])['AUC'].agg(['mean', 'std']).reset_index()
        out.append(grouped)
    return out

# ---------------- Visualization ----------------
def viz_res_igfs(df_list_mean_std, legend_names, args, viz_path):
    os.makedirs(viz_path, exist_ok=True)

    # --- Ajustes de tamaño de fuente (modifica aquí) ---
    AXIS_LABEL_SIZE = 45    # tamaño de texto de los ejes X e Y
    TICK_LABEL_SIZE = 40    # tamaño de los números/labels de los ejes X e Y
    LEGEND_TEXT_SIZE = 40   # tamaño del texto de la leyenda
    # ----------------------------------------------------
    AXIS_LABEL_SIZE = 20    # tamaño de texto de los ejes X e Y
    TICK_LABEL_SIZE = 18    # tamaño de los números/labels de los ejes X e Y
    LEGEND_TEXT_SIZE = 18   # tamaño del texto de la leyenda
    # ----------------------------------------------------
    
    # --- Ajustes de la rejilla (modifica aquí) ---
    GRID_LINEWIDTH = 2          # grosor de las líneas de la rejilla
    GRID_COLOR = 'lightgray'      # color de la rejilla
    # patrón dash: (offset, (on_px, off_px, ...)), aumenta los valores para separar más las rayas
    GRID_DASH_PATTERN = (0, (4, 2))   # 4px línea, 4px espacio (ajusta a gusto)
    # ----------------------------------------------------


    # Blue variations + hatch patterns
    colors = ['#08306B', '#2B6CB0', '#5BA3E5', '#B9D7F5']
    colors = [ '#EF6A6A','#5DADE2', '#F4A261', '#9B8FE6']
    colors = ['#08306B', '#2B6CB0', '#B9D7F5', '#5DADE2']

    # Available hatch patterns in Matplotlib (for reference - can be used / repeated to increase density):
    # '/', '\\', '|', '-', '+', 'x', 'o', 'O', '.', '*'
    HATCHES = ['oo', '//', 'xx', '']  # four different textures used for the bars

    sns.set_style("white")
    # Determine models from first dataset (consistent with earlier code)
    first = df_list_mean_std[0]
    models = first['model'].unique().tolist()
    n_groups = len(models)
    n_bars = len(df_list_mean_std)
    width = 1.0 / (n_bars + 1) if n_bars > 0 else 0.6
    mov = [width * i for i in range(n_bars)]
    equidistant_pos = np.arange(n_groups)

    fig, ax = plt.subplots()
    fig_width_cm = 17.4
    fig_width_inch = fig_width_cm / 2.54  # Convert cm to inches
    fig_height_inch = fig_width_inch / 1.33  # Adjust height proportionally
    #fig.set_size_inches(15, 10)
    fig.set_size_inches(fig_width_inch, fig_height_inch)

    # For each series, pick rows matching args.vars (n_sel_vars). If missing, use max available.
    for i in range(n_bars):
        dfg = df_list_mean_std[i]
        if args.vars in dfg['n_sel_vars'].values:
            sel = dfg[dfg['n_sel_vars'] == args.vars]
        else:
            max_vars = dfg['n_sel_vars'].max()
            sel = dfg[dfg['n_sel_vars'] == max_vars]

        # Align sel to models order (in case)
        sel = sel.set_index('model').reindex(models).reset_index()
        color = colors[i % len(colors)]
        hatch = HATCHES[i % len(HATCHES)]
        bars = ax.bar(equidistant_pos + mov[i], sel['mean'], width=width,
                      label=legend_names[i], alpha=0.8, color=color,
                      edgecolor='black', linewidth=0.6, hatch=hatch)
        # Error bars: darker gray and thicker lines
        ax.errorbar(equidistant_pos + mov[i], sel['mean'], yerr=sel['std'],
                    fmt='o', color='dimgray', ecolor='dimgray', alpha=0.95,
                    elinewidth=2.5, capsize=4, markersize=4)


    # Ticks & labels (bigger + bold) -- usa las constantes arriba para cambiar
    xt_positions = equidistant_pos + (mov[-1] / 2 if mov else 0)
    ax.set_xticks(xt_positions)
    ax.set_xticklabels(models, fontsize=TICK_LABEL_SIZE)#, fontweight='bold')
    ax.set_xlabel('ML models', fontsize=AXIS_LABEL_SIZE)#, fontweight='bold')
    ax.set_ylabel('AUC', fontsize=AXIS_LABEL_SIZE)#, fontweight='bold')

    # Spines (make all visible)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.5)
        spine.set_color('black')

    # Tick labels bold & tamaño (usa constante)
    ax.tick_params(axis='x', which='major', labelsize=TICK_LABEL_SIZE)
    ax.tick_params(axis='y', which='major', labelsize=TICK_LABEL_SIZE)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        #lbl.set_fontweight('bold')
        continue
        
    y_min = ax.get_ylim()[0]
    y_max = ax.get_ylim()[1]
    if y_max < 1.5:
        y_max = 1.05
    ax.set_ylim(y_min, y_max)

    # Grid aligned with ticks: use custom dash pattern and increased linewidth
    # use GRID_DASH_PATTERN[1] to pass the (on, off) tuple to linestyle
    ax.grid(True, which='major', axis='both', color=GRID_COLOR, linewidth=GRID_LINEWIDTH, linestyle=(0, GRID_DASH_PATTERN[1]))
    ax.set_axisbelow(True)

    # Build legend entries using patches so hatch shows up
    legend_handles = []
    for i, name in enumerate(legend_names):
        patch = Patch(facecolor=colors[i % len(colors)],
                      edgecolor='black',
                      hatch=HATCHES[i % len(HATCHES)],
                      label=name)
        legend_handles.append(patch)
    # force legend to occupy two rows: ncol = ceil(n_bars / 2)
    ncol = int(np.ceil(n_bars / 2))
    leg = ax.legend(handles=legend_handles, loc='upper center', bbox_to_anchor=(0.5, -0.18),
                    fancybox=True, shadow=False, ncol=ncol, frameon=True, fontsize=LEGEND_TEXT_SIZE)
    for i, text in enumerate(leg.get_texts()):
        if i == len(legend_names) - 1:
            text.set_fontweight('bold')
    if leg.get_frame() is not None:
        # lighter gray, thinner border for the legend frame
        leg.get_frame().set_linewidth(1.0)
        leg.get_frame().set_edgecolor("#b6b3b3")

    plt.tight_layout()
    out_fname = os.path.join(viz_path, f'ML_models_igfs_{args.db}.png')
    plt.savefig(out_fname, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close(fig)
# ---------------- Main ----------------
def main(args):
    viz_path = './reports/figures/'
    trial_val_loss = '_best_v_loss_acc_mod'
    trial = trial_val_loss

    # Build paths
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

    # Choose regex list based on comparison
    if args.comparison == 'selector':
        regex = ['igfs_mean', 'igfs_median', 'igfs_mode_mean', 'igfs_mode_median']
    elif args.comparison == 'type':
        regex = ['igfs_' + args.type + '_acc', 'igfs_' + args.type + '_full']
    elif args.comparison == 'samples':
        regex = ['igfs_' + args.type + '_' + args.samples + '_neg',
                 'igfs_' + args.type + '_' + args.samples + '_pos',
                 'igfs_' + args.type + '_' + args.samples + '_pos_neg',
                 'igfs_' + args.type + '_' + args.samples + '_pos_neg_mod']
    elif args.comparison == 'all_rand_igfs':
        regex = ['igfs_median_acc_pos_neg_mod', 'all', 'random']
    else:
        regex = [args.comparison]

    # Filter & wrangle
    df_list = []
    for pat in regex:
        if pat == 'all':
            df_list.append(data_filter_all_vars(df, pat))
        else:
            df_list.append(data_filter(df, pat, args.vars))
    df_list_mean_std = data_wrangling(df_list)

    # Legend names (friendly)
    igfs_names = [x.replace('igfs_', '') for x in regex]
    igfs_names = ['Attr class 0', 'Attr class 1', 'Attr class 0 and 1 (50%)', 'Attr class 0 and 1 (module)']
    #igfs_names = ['Mean', 'Median', 'Mode (mean)', 'Mode (median)']
    viz_res_igfs(df_list_mean_std, igfs_names, args, viz_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    GLOBAL_DATA_PATH = './data/processed/'
    parser.add_argument('--root_data_path', default=GLOBAL_DATA_PATH, type=str)
    parser.add_argument('--db', default='crohn', type=str)
    parser.add_argument('--vars', default=30, type=int)
    parser.add_argument('--comparison', default='samples', type=str)
    parser.add_argument('--type', default='median', type=str)
    parser.add_argument('--samples', default='acc', type=str)
    args = parser.parse_args()
    main(args)