import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from streamlit_folium import st_folium

from sklearn.metrics import silhouette_score, silhouette_samples
import os
import json
import folium
import io
import time

from utils import load_data, get_template_file 
from clustering_algorithms import run_dbscan, run_intelligent_kmeans

import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.cm as cm
import matplotlib.colors as mcolors



skema_label = {
    2:  ["Sejahtera", "Tertinggal"],
    3:  ["Sejahtera", "Menengah", "Tertinggal"],
    4:  ["Sejahtera", "Menengah Atas", "Menengah Bawah", "Tertinggal"],
    5:  ["Sejahtera", "Menengah Atas", "Menengah", "Menengah Bawah", "Tertinggal"],
    6:  ["Sejahtera", "Cukup Sejahtera", "Menengah Atas", "Menengah Bawah", "Rentan", "Tertinggal"],
    7:  ["Sejahtera", "Cukup Sejahtera", "Menengah Atas", "Menengah", "Menengah Bawah", "Rentan", "Tertinggal"],
    8:  ["Sejahtera", "Cukup Sejahtera", "Menengah Atas", "Menengah", "Menengah Bawah", "Cukup Rentan", "Rentan", "Tertinggal"],
    9:  ["Sejahtera", "Cukup Sejahtera", "Menengah Atas", "Menengah", "Menengah Bawah", "Cukup Rentan", "Rentan", "Sangat Rentan", "Tertinggal"],
    10: ["Sejahtera", "Cukup Sejahtera", "Menengah Atas", "Menengah", "Menengah Bawah", "Cukup Rentan", "Rentan", "Sangat Rentan", "Tertinggal", "Tertinggal Berat"],
    11: ["Sejahtera Tinggi", "Sejahtera", "Cukup Sejahtera", "Menengah Atas", "Menengah", "Menengah Bawah", "Cukup Rentan", "Rentan", "Sangat Rentan", "Tertinggal", "Tertinggal Berat"],
}


@st.cache_data
def load_geojson(path):
    """Memuat file GeoJSON dari path yang diberikan."""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        st.error(f"File GeoJSON '{path}' tidak ditemukan. Pastikan file ini ada di folder yang sama dengan aplikasi Anda.")
        return None

def create_cluster_map(df_clustered: pd.DataFrame, geojson_data: dict, base_features: list):
    """
    Membuat peta Folium berdasarkan hasil clustering dengan tooltip rata-rata.
    """
    map_center = [-2.5, 118.0]
    m = folium.Map(location=map_center, zoom_start=5, tiles="cartodbpositron")

    # Palet warna dinamis (Anda bisa ganti "viridis" dengan palet lain)
    unique_labels = sorted([label for label in df_clustered['Cluster_Label'].unique() if 'Noise' not in str(label)])
    colors = sns.color_palette("viridis", len(unique_labels)).as_hex()
    color_map = dict(zip(unique_labels, colors))

    geojson_data_copy = geojson_data.copy()
    data_dict = df_clustered.set_index('Nama Wilayah').to_dict('index')

    for feature in geojson_data_copy['features']:
        nama_wilayah = feature['properties']['NAME_2']
        if nama_wilayah in data_dict:
            wilayah_data = data_dict[nama_wilayah]
            feature['properties']['Cluster_Label'] = wilayah_data.get('Cluster_Label', 'N/A')

            # Iterasi melalui fitur dasar yang dipilih (misal: 'AHH', 'RLS')
            for base_feat in base_features:
                # Temukan semua kolom yang berhubungan (misal: 'AHH_L_2024', 'AHH_P_2024')
                related_cols = [col for col in df_clustered.columns if col.startswith(base_feat)]
                
                # Ambil semua nilai numerik dari kolom-kolom tersebut untuk wilayah ini
                values = [
                    wilayah_data.get(col) for col in related_cols 
                    if pd.notna(wilayah_data.get(col)) and isinstance(wilayah_data.get(col), (int, float))
                ]
                
                # Hitung rata-ratanya jika ada data
                if values:
                    average_value = sum(values) / len(values)
                    # Tambahkan properti baru untuk rata-rata
                    feature['properties'][f'Rata-rata {base_feat}'] = f"{average_value:.2f}"


    # Fungsi untuk mewarnai setiap wilayah pada peta
    def style_function(feature):
        cluster_label = feature['properties'].get('Cluster_Label', None)
        
        fill_color = '#D3D3D3' # Default untuk data yang tidak ada/noise
        fill_opacity = 0.3
        
        if cluster_label and 'Noise' not in str(cluster_label):
            fill_color = color_map.get(cluster_label, '#808080')
            fill_opacity = 0.7
            
        return {
            'fillColor': fill_color,
            'color': 'black',
            'weight': 0.5,
            'fillOpacity': fill_opacity
        }

    # Dapatkan nama kolom fitur terbaru untuk ditampilkan
    fields_to_show = ['NAME_2', 'Cluster_Label'] + [f'Rata-rata {feat}' for feat in base_features]
    aliases_to_show = ['Wilayah:', 'Cluster:'] + [f'Rata-rata {feat}:' for feat in base_features]
    
    # Pastikan hanya menampilkan field yang ada
    available_fields = [f for f in fields_to_show if f in geojson_data_copy['features'][0]['properties']]
    available_aliases = [aliases_to_show[fields_to_show.index(f)] for f in available_fields]

    folium.GeoJson(
        geojson_data_copy,
        style_function=style_function,
        tooltip=folium.GeoJsonTooltip(
            fields=available_fields,
            aliases=available_aliases,
            style=("background-color: white; color: #333333; font-family: arial; font-size: 12px; padding: 10px;")
        )
    ).add_to(m)

    legend_html = '''
        <div style="position: fixed; 
        bottom: 50px; left: 50px; width: auto; height: auto; 
        border:2px solid grey; z-index:9999; font-size:14px;
        background-color:white; color: black; padding: 10px; border-radius: 5px;">
        <b>Legenda Cluster</b><br>
        '''
    for label, color in color_map.items():
        if 'Noise' not in str(label):
            legend_html += f'<i style="background:{color}; width:20px; height:20px; float:left; margin-right:8px; border:1px solid grey;"></i> {label}<br>'
    
    legend_html += '<i style="background:#D3D3D3; width:20px; height:20px; float:left; margin-right:8px; border:1px solid grey;"></i> Noise / Outlier<br>'
    legend_html += '</div>'
    m.get_root().html.add_child(folium.Element(legend_html))
    
    return m

def ambil_skema_label(jumlah_k: int):
    """Ambil daftar label cluster berdasarkan jumlah K."""
    return skema_label.get(jumlah_k, [f"Cluster {i+1}" for i in range(jumlah_k)])

def ringkasan_cluster(df: pd.DataFrame, judul: str = "Ringkasan Cluster"):
    s = df["Cluster"]
    hitung = s.value_counts().sort_index()
    k = len(hitung)
    total = hitung.sum()

    ringkasan = pd.DataFrame({
        "Cluster": hitung.index,
        "Jumlah": hitung.values,
        "Persen": (hitung.values / total * 100).round(1)
    })

    fig, ax = plt.subplots(figsize=(4, 3)) 
    warna = plt.cm.Blues(np.linspace(0.4, 0.8, k))
    
    ringkasan = ringkasan.sort_values(by="Cluster")
    
    bars = ax.bar(ringkasan["Cluster"].astype(str), ringkasan["Jumlah"], color=warna)


    ax.margins(y=0.2) 
    # ------------------------------------

    for bar, v, p in zip(bars, ringkasan["Jumlah"], ringkasan["Persen"]):
        ax.text(
            bar.get_x() + bar.get_width()/2, 
            bar.get_height(),
            f"{v}\n({p}%)", 
            ha="center", 
            va="bottom", 
            fontsize=8
        )

    ax.set_title(f"{judul} (K={k})", fontsize=12, pad=15)
    ax.set_xlabel("Cluster", fontsize=10)
    ax.set_ylabel("Jumlah Wilayah", fontsize=10)
    
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
    
    fig.tight_layout()
    fig.subplots_adjust(top=0.85, bottom=0.2) 
    return ringkasan, fig


def visualisasi_silhouette_full(data_matriks: np.ndarray, label_cluster: np.ndarray, label_map: dict, algo: str = ""):
    """
    Membuat plot silhouette untuk semua sampel.
    data_matriks: Data yang sudah ternormalisasi (array numpy).
    label_cluster: Array label numerik hasil cluster.
    label_map: Kamus untuk memetakan label numerik ke label deskriptif.
    """
    nilai_sample = silhouette_samples(data_matriks, label_cluster)
    nilai_rata   = silhouette_score(data_matriks, label_cluster)

    n_clusters = len(np.unique(label_cluster))
    y_bawah = 5
    
    fig, ax1 = plt.subplots(figsize=(4, 3))

    for i in sorted(np.unique(label_cluster)):
        nilai_i = nilai_sample[label_cluster == i]
        nilai_i.sort()

        ukuran_i = nilai_i.shape[0]
        y_atas = y_bawah + ukuran_i

        # Dapatkan label deskriptif dari map, gunakan label numerik jika tidak ada
        nama_label = label_map.get(i, str(i))

        warna = cm.nipy_spectral(float(i) / n_clusters)
        ax1.fill_betweenx(
            np.arange(y_bawah, y_atas),
            0,
            nilai_i,
            facecolor=warna,
            edgecolor=warna,
            alpha=0.7
        )

        ax1.text(1.02, y_bawah + 0.5 * ukuran_i, nama_label, fontsize=8, ha='left', va='center')    
        y_bawah = y_atas + 10

    ax1.set_title(f"Plot Silhouette ({algo})", fontsize=11, pad=10) 
    ax1.set_xlabel("Nilai Silhouette Coefficient", fontsize=10)
    ax1.set_ylabel("Cluster", fontsize=10)

    ax1.axvline(x=nilai_rata, color="red", linestyle="--", linewidth=1.5)
    ax1.text(
        nilai_rata + 0.01, 
        y_bawah * 0.01,
        f"Rata-rata: {nilai_rata:.2f}", 
        color="red", 
        fontsize=9, 
        ha="left", 
        va="bottom"
    )

    ax1.set_yticks([])
    ax1.set_xticks(np.linspace(-0.1, 1.0, 6))
    ax1.tick_params(axis="both", labelsize=9)

    plt.tight_layout(pad=1)
    return fig
# Analisis Cluster
def analisis_cluster(df: pd.DataFrame, fitur_digunakan, algoritma: str = ""):
    fitur_semua = fitur_digunakan
    fitur_negatif_heuristik = [f for f in fitur_semua if any(kata in f.upper() for kata in ["MISKIN", "P0", "P1", "P2"])]
    fitur_positif_heuristik = [f for f in fitur_semua if f not in fitur_negatif_heuristik]

    st.info(f"""
    **Heuristik Fitur untuk Penentuan Skor:**
    - **Positif (Lebih tinggi lebih baik):** {fitur_positif_heuristik or ['Tidak ada']}
    - **Negatif (Lebih rendah lebih baik):** {fitur_negatif_heuristik or ['Tidak ada']}
    """)

    rata_c = df.groupby("Cluster")[fitur_semua].mean().round(3)
    
    label_cluster = {i: f"Cluster {i}" for i in rata_c.index}

    # --- PERUBAHAN UNTUK DBSCAN ---
    if algoritma.upper() == "DBSCAN":
        skor = None
    
    else:
        skor = pd.Series(index=rata_c.index, dtype=float, data=0.0)
        if fitur_positif_heuristik:
            skor += rata_c[fitur_positif_heuristik].mean(axis=1)
        if fitur_negatif_heuristik:
            skor -= rata_c[fitur_negatif_heuristik].mean(axis=1)
        
        if not fitur_positif_heuristik and not fitur_negatif_heuristik and not skor.any():
            skor = rata_c[fitur_semua].mean(axis=1) 
    
    return rata_c, label_cluster, skor

def display_clustering_results(
    data_original,
    data_clustering,
    features_for_scaling,
    fitur_terpilih_base,
    selected_years,
    method_name,
    plot_args
):
    """
    Fungsi terpusat untuk menampilkan SEMUA visualisasi hasil analisis clustering.
    Fitur Boxplot ditampilkan dalam grid 2 kolom.
    """

    # =========================================================================
    # 1. VISUALISASI SEBARAN (SCATTER PLOT)
    # =========================================================================
    st.subheader("1. Visualisasi Sebaran (Data Ternormalisasi)")
    plot_col1, plot_col2 = st.columns(2)
    feat_x = plot_col1.selectbox("Pilih Fitur Sumbu X", features_for_scaling, index=0, key=f"{method_name}_x")
    feat_y_index = 1 if len(features_for_scaling) > 1 else 0
    feat_y = plot_col2.selectbox("Pilih Fitur Sumbu Y", features_for_scaling, index=feat_y_index, key=f"{method_name}_y")

    fig_scatter, ax_scatter = plt.subplots(figsize=(8, 6))
    plot_data = data_clustering.copy()
    plot_data['Cluster_Label'] = data_original['Cluster_Label'] 

    sns.scatterplot(data=plot_data, x=feat_x, y=feat_y, hue='Cluster_Label', palette="Set1", s=60, alpha=0.7, ax=ax_scatter)

    # Plot Centroid (Khusus K-Means)
    if method_name == "Intelligent K-Means" and 'centroids' in plot_args:
        centroids = plot_args['centroids']
        try:
            x_index = features_for_scaling.index(feat_x)
            y_index = features_for_scaling.index(feat_y)
            ax_scatter.scatter(centroids[:, x_index], centroids[:, y_index], marker='X', s=200, c='black', edgecolor='white', label='Centroids')
        except (ValueError, IndexError):
            pass

    ax_scatter.set_title(f"Sebaran Cluster ({method_name})", fontsize=14)
    ax_scatter.legend(title="Cluster", bbox_to_anchor=(1.05, 1), loc='upper left')
    
    col_kiri, col_plot, col_kanan = st.columns([1, 3, 1])
    with col_plot:
        st.pyplot(fig_scatter, use_container_width=True)

    # Download Button Scatter
    buf_png = io.BytesIO()
    fig_scatter.savefig(buf_png, format="png", bbox_inches='tight')
    buf_pdf = io.BytesIO()
    fig_scatter.savefig(buf_pdf, format="pdf", bbox_inches='tight')

    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button("📥 Download Scatter (PNG)", buf_png.getvalue(), f"scatter_{feat_x}_{feat_y}.png", "image/png", use_container_width=True)
    with dl_col2:
        st.download_button("📥 Download Scatter (PDF)", buf_pdf.getvalue(), f"scatter_{feat_x}_{feat_y}.pdf", "application/pdf", use_container_width=True)

    # =========================================================================
    # 2. SILHOUETTE SCORE
    # =========================================================================
    st.markdown("---")
    st.subheader("2. Analisis Plot Silhouette")
    data_matriks = data_clustering[features_for_scaling].values
    labels = plot_args['labels']
    label_map = plot_args.get('label_map', {})
    
    fig_sil = None
    plot_title = "silhouette_score" 

    # Logic DBSCAN vs KMeans
    if method_name == "DBSCAN":
        mask_non_noise = (labels != -1)
        if np.sum(mask_non_noise) > 1: # Minimal 2 data bukan noise
            labels_filtered = labels[mask_non_noise]
            if len(np.unique(labels_filtered)) > 1: # Minimal 2 cluster
                plot_title = f"{method_name} (Tanpa Noise)"
                fig_sil = visualisasi_silhouette_full(data_matriks[mask_non_noise], labels_filtered, label_map, plot_title)
            else:
                st.info("Hanya terbentuk 1 cluster valid (sisanya noise). Silhouette tidak ditampilkan.")
        else:
            st.info("Data didominasi Noise, Silhouette tidak dapat dibuat.")
    elif len(np.unique(labels)) > 1:
        plot_title = f"{method_name}"
        fig_sil = visualisasi_silhouette_full(data_matriks, labels, label_map, plot_title)  
    else:
        st.info("Jumlah Cluster = 1. Plot Silhouette tidak ditampilkan.")

    if fig_sil:
        col_kiri, col_plot, col_kanan = st.columns([1, 3, 1])
        with col_plot:
            st.pyplot(fig_sil, use_container_width=True)

        buf_png = io.BytesIO()
        fig_sil.savefig(buf_png, format="png", bbox_inches='tight')
        buf_pdf = io.BytesIO()
        fig_sil.savefig(buf_pdf, format="pdf", bbox_inches='tight')

        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            st.download_button("📥 Download Silhouette (PNG)", buf_png.getvalue(), f"sil_plot_{method_name}.png", "image/png", use_container_width=True)
        with dl_col2:
            st.download_button("📥 Download Silhouette (PDF)", buf_pdf.getvalue(), f"sil_plot_{method_name}.pdf", "application/pdf", use_container_width=True)

    # =========================================================================
    # 3. RINGKASAN ANGGOTA CLUSTER
    # =========================================================================
    st.markdown("---")
    st.subheader("3. Distribusi Anggota Cluster")
    df_ringkasan_label = data_original[['Cluster_Label']].rename(columns={"Cluster_Label": "Cluster"})
    _, fig_ringkasan = ringkasan_cluster(df_ringkasan_label, f"Ringkasan Anggota Cluster ({method_name})")
    
    col_kiri, col_plot, col_kanan = st.columns([1, 3, 1])
    with col_plot:
        st.pyplot(fig_ringkasan) 

    buf_png = io.BytesIO()
    fig_ringkasan.savefig(buf_png, format="png", bbox_inches='tight')
    buf_pdf = io.BytesIO()
    fig_ringkasan.savefig(buf_pdf, format="pdf", bbox_inches='tight')

    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button("📥 Download Bar Chart (PNG)", buf_png.getvalue(), f"bar_cluster_{method_name}.png", "image/png", use_container_width=True)
    with dl_col2:
        st.download_button("📥 Download Bar Chart (PDF)", buf_pdf.getvalue(), f"bar_cluster_{method_name}.pdf", "application/pdf", use_container_width=True)

    # =========================================================================
    # 4. BOXPLOT (GRID 2 KOLOM)
    # =========================================================================
    st.markdown("---")
    st.subheader("4. Distribusi Fitur per Cluster")

    # A. Persiapan Data (Melt ke Long Format)
    id_vars = ["Nama Wilayah", "Cluster_Label"]
    if 'Cluster_Num' in data_original.columns: id_vars.append('Cluster_Num')
    
    data_long = data_original.melt(id_vars=id_vars, value_vars=features_for_scaling, var_name="Fitur_Tahun", value_name="Nilai")
    
    # Bersihkan nama fitur (buang suffix tahun, misal IPM_2023 -> IPM)
    split_data = data_long['Fitur_Tahun'].str.rsplit('_', n=1, expand=True)
    data_long['Fitur'] = split_data[0]
    
    cluster_order = sorted(data_original['Cluster_Label'].unique())
    n_features = len(fitur_terpilih_base)
    
    # B. Hitung Dimensi Grid (2 Kolom)
    n_cols = 2
    n_rows = (n_features + 1) // 2
    
    # C. Buat Figure
    # Lebar 12 inch (cukup ringkas untuk 2 kolom), Tinggi 4.5 inch per baris
    fig_box, axes = plt.subplots(nrows=n_rows, ncols=n_cols, figsize=(12, 4.5 * n_rows))
    
    # Ratakan array axes
    if n_features <= 2:
        axes_flat = axes.flatten() if n_features > 1 else [axes]
    else:
        axes_flat = axes.flatten()

    # D. Loop Plotting
    for i, feature in enumerate(fitur_terpilih_base):
        ax = axes_flat[i]
        subset_data = data_long[data_long['Fitur'] == feature]
        
        sns.boxplot(
            data=subset_data, 
            x='Cluster_Label', 
            y='Nilai', 
            hue='Cluster_Label', 
            order=cluster_order, 
            palette="Set2", 
            ax=ax,
            dodge=False
        )
        
        min_y = min(selected_years)
        max_y = max(selected_years)
        
        # Logika: Jika 1 tahun, tulis (2020). Jika rentang, tulis (2020-2023)
        if min_y == max_y:
            judul_lengkap = f"{feature} ({min_y})"
        else:
            judul_lengkap = f"{feature} ({min_y}-{max_y})"

        ax.set_title(judul_lengkap, fontsize=14, fontweight='bold')
        ax.set_ylabel("Nilai Asli", fontsize=10)
        ax.set_xlabel("")
        ax.tick_params(axis='x', rotation=15, labelsize=9)
        ax.grid(True, axis='y', linestyle='--', alpha=0.5)
        
        # Hapus legend individual agar rapi
        if ax.get_legend():
            ax.get_legend().remove()

    # E. Hapus Slot Kosong (Jika Ganjil)
    for j in range(n_features, len(axes_flat)):
        fig_box.delaxes(axes_flat[j])
        
    # F. Tambahkan Legend Global di Atas
    if n_features > 0:
        handles, labels = axes_flat[0].get_legend_handles_labels()
        fig_box.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.02), ncol=len(cluster_order), title="Legend Cluster")

    plt.tight_layout()
    st.pyplot(fig_box)

    # Download Button Boxplot
    buf_png = io.BytesIO()
    fig_box.savefig(buf_png, format="png", bbox_inches='tight')
    buf_pdf = io.BytesIO()
    fig_box.savefig(buf_pdf, format="pdf", bbox_inches='tight')

    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button("📥 Download Boxplots (PNG)", buf_png.getvalue(), f"boxplot_grid_{method_name}.png", "image/png", use_container_width=True)
    with dl_col2:
        st.download_button("📥 Download Boxplots (PDF)", buf_pdf.getvalue(), f"boxplot_grid_{method_name}.pdf", "application/pdf", use_container_width=True)

    # =========================================================================
    # 5. PERBANDINGAN ANTAR TAHUN (SCATTER)
    # =========================================================================
    if len(selected_years) >= 2:
        st.markdown("---")
        st.subheader("5. Perbandingan Antar Tahun")
        base_feature_scatter = st.selectbox("Pilih Fitur Analisis", fitur_terpilih_base, key=f"{method_name}_scatter_feat")
        col_scat1, col_scat2 = st.columns(2)
        year_x = col_scat1.selectbox("Tahun Sumbu X", selected_years, index=0, key=f"{method_name}_scat_x")
        year_y = col_scat2.selectbox("Tahun Sumbu Y", selected_years, index=len(selected_years)-1, key=f"{method_name}_scat_y")
        feat_x_scat, feat_y_scat = f"{base_feature_scatter}_{year_x}", f"{base_feature_scatter}_{year_y}"

        fig_scatter_comp, ax_scatter_comp = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=data_original, x=feat_x_scat, y=feat_y_scat, hue='Cluster_Label', ax=ax_scatter_comp, palette="Set1", s=50, alpha=0.7)
        ax_scatter_comp.set_title(f"Perbandingan {base_feature_scatter}: {year_x} vs {year_y}")
        ax_scatter_comp.legend(title="Cluster", bbox_to_anchor=(1.05, 1), loc='upper left')

        col_kiri, col_plot, col_kanan = st.columns([1, 3, 1])
        with col_plot:
            st.pyplot(fig_scatter_comp)

        buf_png = io.BytesIO()
        fig_scatter_comp.savefig(buf_png, format="png", bbox_inches='tight')
        buf_pdf = io.BytesIO()
        fig_scatter_comp.savefig(buf_pdf, format="pdf", bbox_inches='tight')

        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            st.download_button("📥 Download Comparison (PNG)", buf_png.getvalue(), "compare.png", "image/png", use_container_width=True)
        with dl_col2:
            st.download_button("📥 Download Comparison (PDF)", buf_pdf.getvalue(), "compare.pdf", "application/pdf", use_container_width=True)

    # =========================================================================
    # 6. TABEL DATA & PETA
    # =========================================================================
    st.markdown("---")
    st.subheader("Data Hasil Clustering")
    column_order = ["Nama Wilayah", "Cluster_Label"] + features_for_scaling
    st.dataframe(data_original[column_order], use_container_width=True)

    st.markdown("---") 
    st.subheader("Peta Sebaran Cluster")
    geojson_data = load_geojson('indonesia_kabupaten.geojson')

    if geojson_data:
        map_object = create_cluster_map(data_original, geojson_data, fitur_terpilih_base)
        st_folium(map_object, use_container_width=True, height=600)
        st.caption("Arahkan kursor ke wilayah untuk melihat detail.")


st.set_page_config(page_title="Clustering", page_icon="🔬", layout="wide")
st.title("🔬 Laman Analisis Clustering")

st.header("1. Konfigurasi Analisis")
col1, col2 = st.columns([1, 2])

with col1:
    selected_method = st.selectbox(
        "Pilih Metode Clustering", 
        ["Intelligent K-Means", "DBSCAN"]
    )

with col2:
    data_source_option = st.radio(
        "Pilih Sumber Data", 
        ["Gunakan Contoh Dataset", "Unggah File Sendiri"], 
        horizontal=True,
        label_visibility="collapsed"
    )

st.header("2. Input Data & Fitur")
data = None

mapping_fitur = {
    "Indeks Pembangunan Manusia Laki-Laki": "IPM_L",
    "Indeks Pembangunan Manusia Perempuan": "IPM_P",
    "Angka Harapan Hidup Laki-Laki": "AHH_L",
    "Angka Harapan Hidup Perempuan": "AHH_P",
    "Pengeluaran Per Kapita Laki-Laki": "PKP_L",
    "Pengeluaran Per Kapita Perempuan": "PKP_P"
}

if data_source_option == "Gunakan Contoh Dataset":
    dataset_path = "contoh_dataset/dataset.xlsx"
    if os.path.exists(dataset_path):
        data = load_data(dataset_path)
    else:
        st.error(f"Error: File dataset contoh '{dataset_path}' tidak ditemukan.")
else:
    template_data = get_template_file()
    if template_data:
        st.download_button(
        label="📥 Download Template Dataset (.xlsx)",
        data=template_data,
        file_name="assets/template_dataset.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
    uploaded_file = st.file_uploader("Unggah file Anda (.xlsx atau .csv)", type=['xlsx', 'csv'])
    if uploaded_file:
        data = load_data(uploaded_file)
       


if data is not None:
    if "Label" in data.columns:
        data = data.rename(columns={"Label": "Nama Wilayah"})

if data is not None:
    st.subheader("Filter Data dan Fitur")

    if "Tahun" not in data.columns:
        st.error("Dataset Error: Kolom 'Tahun' tidak ditemukan. Silakan periksa template.")
        st.stop()
    if "Nama Wilayah" not in data.columns:
        st.warning("Dataset Peringatan: Kolom 'Nama Wilayah' (atau 'label') tidak ditemukan.")

    available_years = sorted(data["Tahun"].unique())
    selected_years = st.multiselect("Pilih Tahun", available_years, default=available_years)
    
    available_features_map = {key: val for key, val in mapping_fitur.items() if val in data.columns}
    if not available_features_map:
         st.error(f"Dataset Error: Tidak ditemukan satupun fitur yang dikenali dari daftar: {list(mapping_fitur.values())}")
         st.stop()

    selected_feature_keys = st.multiselect(
        "Pilih Fitur untuk Clustering", 
        available_features_map.keys(), 
        default=list(available_features_map.keys())
    )
    
    fitur_terpilih_base = [available_features_map[key] for key in selected_feature_keys]

    if not selected_years or not fitur_terpilih_base:
        st.warning("Silakan pilih minimal satu tahun dan satu fitur.")
        st.stop()
    
    data_to_pivot = data[data["Tahun"].isin(selected_years)].copy()
    data_to_pivot = data_to_pivot[["Nama Wilayah", "Tahun"] + fitur_terpilih_base]

    st.subheader("Data yang Dipersiapkan untuk Clustering (Setelah Pivot)")
    try:
        data_pivoted = data_to_pivot.pivot(
            index="Nama Wilayah", 
            columns="Tahun", 
            values=fitur_terpilih_base
        )
    except ValueError as e:
        st.error(f"Error saat mem-pivot data: {e}")
        st.error("Ini biasanya terjadi jika ada duplikat 'Nama Wilayah' untuk 'Tahun' yang sama.")
        st.stop()
    
    data_pivoted.columns = [f"{val}_{year}" for val, year in data_pivoted.columns]
    data_clustering = data_pivoted.reset_index().copy()
    data_original = data_clustering.copy()

    identifier_cols = ["Nama Wilayah"]
    features_for_scaling = [col for col in data_clustering.columns if col not in identifier_cols]
    
    st.info(f"Data berhasil di-pivot. Jumlah wilayah: **{len(data_clustering)}**. Jumlah fitur: **{len(features_for_scaling)}** ({len(fitur_terpilih_base)} fitur x {len(selected_years)} tahun).")

    if data_clustering[features_for_scaling].isnull().values.any():
        nan_count = data_clustering[features_for_scaling].isnull().values.sum()
        st.warning(f"Data mengandung **{nan_count}** nilai NaN. Baris yang mengandung NaN akan dihapus.")
        data_clustering = data_clustering.dropna(subset=features_for_scaling).reset_index(drop=True)
        data_original = data_original.dropna(subset=features_for_scaling).reset_index(drop=True)
    
    if data_clustering.empty:
        st.error("Tidak ada data tersisa setelah filtering/pivot.")
        st.stop()
        
    data_clustering.index = data_clustering.index + 1
    data_original.index = data_original.index + 1
    
    features_to_scale_df = data_clustering[features_for_scaling]
    scaler = MinMaxScaler()
    features_scaled = scaler.fit_transform(features_to_scale_df)
    
    data_clustering[features_for_scaling] = features_scaled
    st.success("Data telah dinormalisasi menggunakan MinMaxScaler (skala 0-1).")
    
    st.write("Data ternormalisasi yang siap di-cluster (Pratinjau):")
    st.dataframe(data_clustering, use_container_width=True)
    
    st.header("3. Parameter & Eksekusi")
    
    if selected_method == "DBSCAN":
        st.subheader("Parameter DBSCAN")
        col1_param, col2_param = st.columns(2)
        eps_value = col1_param.slider("Epsilon (eps)", 0.01, 1.0, 0.64, 0.01)
        min_samples_value = col2_param.slider("Minimum Samples (min_pts)", 1, 100, 7, 1)
        
        if st.button("🚀 Jalankan Analisis DBSCAN", type="primary"):
            st.header("4. Hasil Analisis DBSCAN")
            with st.spinner("Menjalankan DBSCAN..."):
                start_time = time.time()
                dbscan, clusters = run_dbscan(features_scaled, eps_value, min_samples_value)
                
                end_time = time.time()
                exec_time = end_time - start_time
                
                data_clustering['Cluster_Num'] = clusters
                data_original['Cluster_Num'] = clusters
                
                n_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)
                n_noise = list(clusters).count(-1)
                
                score = "N/A"
                if n_clusters > 1:
                    mask_non_noise = clusters != -1
                    score = silhouette_score(features_scaled[mask_non_noise], clusters[mask_non_noise])
                
                data_original_no_noise = data_original[data_original['Cluster_Num'] != -1].copy()
                data_original_no_noise = data_original_no_noise.rename(columns={'Cluster_Num': 'Cluster'})

                if n_clusters > 0:
                    rata_c, _, _ = analisis_cluster(
                        data_original_no_noise, 
                        features_for_scaling, 
                        "DBSCAN" 
                    )
                    st.write("Rata-rata Indikator per Cluster (Tanpa Noise):")
                    st.dataframe(rata_c, use_container_width=True)
                
                data_original['Cluster_Label'] = data_original['Cluster_Num'].apply(
                    lambda x: "Noise (-1)" if x == -1 else f"Cluster {x+1}"
                )
                
                unique_labels_dbscan = np.unique(clusters)
                label_map_dbscan = {
                    label: "Noise / Outlier" if label == -1 else f"Cluster {label + 1}"
                    for label in unique_labels_dbscan
                }

                st.session_state.clustering_complete = True
                st.session_state.method_name = "DBSCAN"
                st.session_state.data_original = data_original.copy()
                st.session_state.data_clustering = data_clustering.copy()
                st.session_state.features_for_scaling = features_for_scaling
                st.session_state.fitur_terpilih_base = fitur_terpilih_base
                st.session_state.selected_years = selected_years
                st.session_state.metrics = {'n_clusters': n_clusters, 'n_noise': n_noise, 'score': score, 'exec_time': exec_time}
                st.session_state.plot_args = {'labels': clusters, 'dbscan_model': dbscan, 'label_map': label_map_dbscan}                
                st.rerun()

    elif selected_method == "Intelligent K-Means":
        st.info("Metode ini secara otomatis menentukan jumlah klaster (K) yang optimal.")
        
        if st.button("🚀 Jalankan Analisis Intelligent K-Means", type="primary"):
            st.header("4. Hasil Analisis Intelligent K-Means")
            st.subheader("Log Proses Real-time")
            start_time = time.time()
            final_labels, final_centroids_scaled, final_k = run_intelligent_kmeans(features_scaled, features_for_scaling)
            
            end_time = time.time()
            exec_time = end_time - start_time
            
            st.success("🎉 Analisis Selesai!")
            st.markdown("---")
            
            data_clustering['Cluster'] = final_labels + 1
            data_original['Cluster'] = final_labels + 1
            
            score = silhouette_score(features_scaled, final_labels)

            rata_c, label_cluster, skor_analisis = analisis_cluster(
                data_original, 
                features_for_scaling, 
                "Intelligent K-Means"
            )
            data_original['Cluster_Label'] = data_original['Cluster'].map(label_cluster)
            label_map_for_silhouette = {k - 1: v for k, v in label_cluster.items()}
            st.session_state.clustering_complete = True
            st.session_state.method_name = "Intelligent K-Means"
            st.session_state.data_original = data_original.copy()
            st.session_state.data_clustering = data_clustering.copy()
            st.session_state.features_for_scaling = features_for_scaling
            st.session_state.fitur_terpilih_base = fitur_terpilih_base
            st.session_state.selected_years = selected_years
            st.session_state.metrics = {'k': final_k, 'score': score,'exec_time': exec_time}
            st.session_state.plot_args = {
                'labels': final_labels, 
                'centroids': final_centroids_scaled, 
                'scaler': scaler,
                'label_map': label_map_for_silhouette
            }
            
            st.rerun() 

    if 'clustering_complete' in st.session_state and st.session_state.clustering_complete:
        
        if st.session_state.method_name != selected_method:
            st.warning(f"Anda mengganti metode ke {selected_method}. Harap jalankan ulang analisis.")
            for key in list(st.session_state.keys()):
                if key.startswith('clustering_') or key.startswith('data_') or key.startswith('metrics_'):
                    del st.session_state[key]
        else:
            st.header(f"4. Hasil Analisis {st.session_state.method_name}")
            metrics = st.session_state.metrics
            
            if st.session_state.method_name == "DBSCAN":
                res_col1, res_col2, res_col3, res_col4 = st.columns(4)
                res_col1.metric("Jumlah Klaster", metrics['n_clusters'])
                res_col2.metric("Jumlah Noise/Outlier", metrics['n_noise'])
                res_col3.metric("Silhouette Score (tanpa noise)", f"{metrics['score']:.3f}" if isinstance(metrics['score'], float) else "N/A")
                res_col4.metric("Waktu Eksekusi", f"{metrics['exec_time']:.4f} detik")
            else:
                res_col1, res_col2, res_col3 = st.columns(3)
                res_col1.metric("Jumlah Klaster Optimal (K)", metrics['k'])
                res_col2.metric("Silhouette Score Final", f"{metrics['score']:.3f}")
                res_col3.metric("Waktu Eksekusi", f"{metrics['exec_time']:.4f} detik")

            display_clustering_results(
                data_original=st.session_state.data_original,
                data_clustering=st.session_state.data_clustering,
                features_for_scaling=st.session_state.features_for_scaling,
                fitur_terpilih_base=st.session_state.fitur_terpilih_base,
                selected_years=st.session_state.selected_years,
                method_name=st.session_state.method_name,
                plot_args=st.session_state.plot_args
            )

else:
    st.info("☝️ Silakan pilih atau unggah dataset Anda untuk memulai analisis.")