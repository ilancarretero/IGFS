# -----------------------------------------------------------------------------
# IGFS - Stage 5: data loading and plotting helpers for the comparison curves
#
# Merges the SoA and IGFS result CSVs into one frame per selection method.
# Three renderers are kept: viz_igfs (exploratory), viz_igfs_2 (intermediate)
# and viz_igfs_3, which produces the figure used in the manuscript.
# -----------------------------------------------------------------------------

# FUNCTIONS TO REPRESENT THE PERFORMANCE CURVES FOR EACH DATABASE 

# Import modules
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from cycler import cycler
import matplotlib.ticker as mticker

# Load all .xlsx
def read_data(res_path_soa, res_path_igfs, fs_methods):
    df_results_soa = pd.read_csv(res_path_soa)
    df_results_igfs = pd.read_csv(res_path_igfs)
    df_results = pd.concat([df_results_soa, df_results_igfs])
    fs_datasets = []
    for fs_method in fs_methods:
        df_fs_method = df_results[df_results['fs_method'] == fs_method]
        fs_datasets.append(df_fs_method)
    #all_index = fs_methods.index('all')
    #fs_methods.pop(all_index)
    #fs_datasets.pop(all_index)
    return fs_datasets

# Data wrangling
def data_wrangling(df_list):
    df_list_mean_std = ['none'] * len(df_list)
    for i in range(len(df_list)):
        df_grouped = df_list[i].groupby(['n_sel_vars','model'])['F1'].mean().reset_index()
        df_grouped = df_grouped.reset_index()
        df_grouped = df_grouped.groupby('n_sel_vars')['F1'].agg(['mean', 'std']).reset_index()
        df_list_mean_std[i] = df_grouped
    return df_list_mean_std

# Visualization
def viz_igfs(df_list_mean_std, fs_methods, args, viz_path):
    #fig = plt.figure()
    #plt.rc('lines', linewidth=4)
    #plt.rc('axes', prop_cycle=(cycler('color', ['indianred', 'gold', 'olive', 'turquoise', 'darkviolet'])))
    plt.style.use('seaborn-v0_8-whitegrid')
    high_contrast_palette = ['#EE334E', '#228B22', '#FFA500', '#6A1B9A', '#0077BB']
    plt.rcParams['axes.prop_cycle'] = cycler(color=high_contrast_palette)
    fig, ax = plt.subplots()
    # plt.subplots_adjust(left=0.04, right=0.05, top=0.9, bottom=0.1)
    equidistant_pos = df_list_mean_std[0]['n_sel_vars']#np.arange(df_list_mean_std[0].shape[0])
    for i in range(len(df_list_mean_std)):
        #plt.errorbar(equidistant_pos, df_list_mean_std[i]['mean'], yerr=df_list_mean_std[i]['std'], 
        #             elinewidth=2, capsize=4, barsabove=True, label=igfs_types[i])
        upper_bound = df_list_mean_std[i]['mean'] + df_list_mean_std[i]['std']
        lower_bound = df_list_mean_std[i]['mean'] - df_list_mean_std[i]['std']
        if i == 4:
            ax.scatter(equidistant_pos, df_list_mean_std[i]['mean'], s=45, marker="*", color=high_contrast_palette[i], alpha=0.9) # color='gray'
            ax.plot(equidistant_pos, df_list_mean_std[i]['mean'], label=fs_methods[i], color=high_contrast_palette[i], alpha=0.6, linewidth=2)
        else:
            ax.scatter(equidistant_pos, df_list_mean_std[i]['mean'], s=40, marker="*", color=high_contrast_palette[i], alpha=0.8) # color='gray'
            ax.plot(equidistant_pos, df_list_mean_std[i]['mean'], label=fs_methods[i], color=high_contrast_palette[i], alpha=0.5)
        ax.fill_between(equidistant_pos, lower_bound, upper_bound, alpha=0.1, color=high_contrast_palette[i])
    
    start_value = 0.5
    end_value = 1.05
    step = 0.05
    y_ticks = np.arange(start_value, end_value, step)
    ax.set_ylim(bottom=0.5, top=1)
    ax.set_yticks(y_ticks)
    ax.set_xticks(equidistant_pos, df_list_mean_std[0]['n_sel_vars'])
    ax.set_xlabel('Variables', fontsize=11)
    ax.set_ylabel('ACC', fontsize=11)
    #ax.set_title('SoA FS ' + args.db + ' results')
    ax.set_title('Crohn', fontsize=14)
    box = ax.get_position()
    ax.set_position([box.x0, box.y0 + box.height * 0.15,
                 box.width, box.height * 0.9])
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15),
          fancybox=True, shadow=True, ncol=5)
    #plt.legend(loc='upper left', bbox_to_anchor=(1, 1))
    plt.grid(True)
    plt.savefig(viz_path + 'fs_curves_' + args.db + '.png', dpi=1000)
    plt.show()


def viz_igfs_2(df_list_mean_std, fs_methods, args, viz_path):
    import numpy as np
    import matplotlib.pyplot as plt
    from cycler import cycler

    # --- Estilo visual coherente con tu figura de referencia ---
    high_contrast_palette = ['#EE334E', '#228B22', '#FFA500', '#6A1B9A', '#5DADE2']

    fig, ax = plt.subplots(figsize=(4.4, 3.3), dpi=300)

    equidistant_pos = df_list_mean_std[0]['n_sel_vars']
    for i in range(len(df_list_mean_std)):
        df = df_list_mean_std[i]
        y = df['mean'].to_numpy()
        std = df['std'].to_numpy()

        ax.plot(
            equidistant_pos, y,
            linewidth=2.0,
            alpha=0.75,
            marker='s',
            markersize=6.5,
            markerfacecolor=high_contrast_palette[i],
            markeredgecolor='black',
            markeredgewidth=0.75,
            color=high_contrast_palette[i],
            label=fs_methods[i],
        )

        # --- Sombreado ±std ---
        ax.fill_between(
            equidistant_pos,
            y - std,
            y + std,
            color=high_contrast_palette[i],
            alpha=0.18,
            linewidth=0,
        )

    # Límites automáticos con pequeño padding
    ymin = min([d['mean'].min() - d['std'].max() for d in df_list_mean_std])
    ymax = max([d['mean'].max() + d['std'].max() for d in df_list_mean_std])
    pad = max(0.02, 0.05 * (ymax - ymin))
    ax.set_ylim(ymin - pad, ymax + pad)

    ax.set_xticks(equidistant_pos)
    ax.set_xlabel('Variables', fontsize=11, fontweight='bold')
    ax.set_ylabel('ACC', fontsize=11, fontweight='bold')

    # Ejes y ticks
    ax.tick_params(axis='both', which='both', width=1.2, length=5)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight('bold')
        label.set_fontsize(10)

    # Cuadrícula discontinua gris
    ax.grid(True, which='major', axis='both',
            linestyle=(0, (3, 3)), color='#BFBFBF', linewidth=1.0)

    # Recuadro negro completo
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.4)
        spine.set_color('black')

    # --- Leyenda abajo a la derecha ---
    leg = ax.legend(loc='lower right', frameon=True, ncol=2)
    leg.get_frame().set_edgecolor('0.85')
    leg.get_frame().set_linewidth(0.8)
    leg.get_frame().set_facecolor('white')

    plt.tight_layout()
    plt.savefig(viz_path + 'fs_curves_' + args.db + '.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    
def viz_igfs_3(df_list_mean_std, fs_methods, args, viz_path, y_min=None, y_max=None):
    """
    Visualiza las curvas de rendimiento con sombreado de desviación típica.

    Parámetros:
    - df_list_mean_std: lista de DataFrames, cada uno con columnas ['n_sel_vars', 'mean', 'std'].
    - fs_methods: lista con los nombres de los métodos (en el mismo orden que df_list_mean_std).
    - args: objeto con al menos el atributo .db (para el nombre de salida del PNG).
    - viz_path: ruta donde guardar la figura (acabará en fs_curves_<db>.png).
    - y_min, y_max: límites del eje Y si se quieren fijar manualmente (por defecto se calculan automáticamente).
    """

    import numpy as np
    import matplotlib.pyplot as plt

    # Paleta de colores
    high_contrast_palette = ['#EE334E', '#228B22', '#FFA500', '#6A1B9A', '#5DADE2']

    fig, ax = plt.subplots(dpi=300)
    fig_width_cm = 17.4
    fig_width_inch = fig_width_cm / 2.54  # Convert cm to inches
    fig_height_inch = fig_width_inch / 1.33  # Adjust height proportionally
    #fig.set_size_inches(15, 10)
    fig.set_size_inches(fig_width_inch, fig_height_inch)

    equidistant_pos = df_list_mean_std[0]['n_sel_vars']
    # --- Orden personalizado para la leyenda ---
    # Formato en 3 filas: 
    # CAEu  CAEs
    # FsNet SNeL-FS
    # IGFS (ours)
    desired_order_names = ["CAEu", "SNeL-FS", "IGFS (ours)", "CAEs", "FsNet"]
    name_to_idx = {name: i for i, name in enumerate(fs_methods)}
    order = [name_to_idx[n] for n in desired_order_names if n in name_to_idx]

    handles, labels = [], []

    for i in order:
        df = df_list_mean_std[i]
        y = np.asarray(df['mean'], dtype=float)
        std = np.asarray(df['std'], dtype=float)

        # --- Línea con marcador de estrella ---
        h, = ax.plot(
            equidistant_pos, y,
            linewidth=2.0,
            alpha=0.85,
            marker='D',              # ⭐ marcador tipo estrella
            markersize=8.5,
            markerfacecolor=high_contrast_palette[i],
            markeredgecolor='black',
            markeredgewidth=0.8,
            color=high_contrast_palette[i],
            label=fs_methods[i],
        )
        handles.append(h)
        labels.append(fs_methods[i])

        # --- Sombreado ±std ---
        ax.fill_between(
            equidistant_pos,
            y - std,
            y + std,
            color=high_contrast_palette[i],
            alpha=0.18,
            linewidth=0,
        )

    # --- Límites del eje Y ---
    if y_min is not None and y_max is not None:
        ax.set_ylim(y_min, y_max)
    else:
        ymin = min([float(d['mean'].min() - d['std'].max()) for d in df_list_mean_std])
        ymax = max([float(d['mean'].max() + d['std'].max()) for d in df_list_mean_std])
        pad = max(0.02, 0.05 * (ymax - ymin))
        ax.set_ylim(ymin - pad, ymax + pad)

    # --- Eje X: mostrar todas las etiquetas, con ligera rotación ---
    ax.set_xticks(equidistant_pos)
    ax.set_xticklabels(
        [str(int(x)) if float(x).is_integer() else str(x) for x in equidistant_pos],
        rotation=0,  # 🔹 inclinación para evitar superposición
        ha='center',   # alineación estética
        fontsize=12,
        fontweight='bold'
    )

    ax.set_xlabel('Variables', fontsize=17, fontweight='bold')
    ax.set_ylabel('F1 Score', fontsize=17, fontweight='bold')

    # --- Ticks ---
    ax.tick_params(axis='both', which='both', width=1.2, length=5)
    for label in ax.get_yticklabels():
        label.set_fontweight('bold')
        label.set_fontsize(15)

    # --- Cuadrícula discontinua gris ---
    ax.grid(True, which='major', axis='both',
            linestyle=(0, (3, 3)), color='#BFBFBF', linewidth=1.0)

    # --- Recuadro negro completo ---
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.5)
        spine.set_color('black')

    # --- Leyenda (abajo derecha, 3 filas con orden fijo) ---
    # truco: usar ncol=2 pero forzar salto de línea entre pares
    legend_labels = [
        "CAEs", "SNeL-FS", 
        "IGFS (ours)", "CAEu", "FsNet",
        
    ]
    legend_handles = [handles[desired_order_names.index(l)] for l in legend_labels if l in desired_order_names]

    leg = ax.legend(
        legend_handles,
        legend_labels,
        loc='lower right',
        frameon=True,
        ncol=2,           # dos columnas
        columnspacing=0.8,
        handletextpad=0.4,
        borderaxespad=0.6,
        fontsize=15
    )
    leg.get_frame().set_edgecolor('0.85')
    leg.get_frame().set_linewidth(0.8)
    leg.get_frame().set_facecolor('white')
    for i, text in enumerate(leg.get_texts()):
        text.set_fontweight('bold')

    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.2f'))
    
    plt.tight_layout()
    plt.savefig(viz_path + 'fs_curves_' + args.db + '.png', dpi=600, bbox_inches='tight')
    plt.close(fig)

    # --- Opciones de marcadores ---
    # 'o' círculo, '^' triángulo arriba, 'v' triángulo abajo, '<' triángulo izquierda, '>' triángulo derecha
    # 's' cuadrado, 'D' diamante, 'd' diamante fino, 'p' pentágono, 'P' cruz gruesa, 'X' cruz rellena
    # 'h' hexágono1, 'H' hexágono2, '*' estrella (usado aquí)
