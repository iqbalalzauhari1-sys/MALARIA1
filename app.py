import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
import streamlit as st

# --- Konfigurasi Streamlit ---
st.set_page_config(
    page_title="Analisis Klastering K-Means Data Malaria",
    layout="wide"
)

st.title("🦠 Analisis Klastering K-Means (Data Malaria)")
st.caption("Penentuan Klaster Risiko Malaria Berdasarkan Faktor Lingkungan")
st.markdown("---")


# --- 1. Persiapan Data dan Scaling ---
# Ganti nama file jika berbeda
try:
    df = pd.read_csv('MALARIA_cleaned.csv')
except FileNotFoundError:
    st.error("File 'MALARIA_cleaned.csv' tidak ditemukan. Pastikan file berada di direktori yang sama.")
    st.stop()

selected_features = [
    'jumlah_kasus', 
    'persentase_sanitasi_layak', 
    'jumlah_puskesmas', 
    'kepadatan_penduduk'
]

# Pastikan hanya fitur yang dipilih yang digunakan, tanpa kolom 'Cluster' lama
X = df[selected_features].copy()

# Standardisasi Data (PENTING: Hanya dilakukan sekali)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

st.header("1. Data Input dan Standardisasi")
st.dataframe(df[['nama_kabupaten_kota', 'tahun'] + selected_features].head(), use_container_width=True)

st.info(f"Data distandardisasi menggunakan {len(selected_features)} fitur. Total data: {len(df)} baris.")

st.markdown("---")

# --- 2. Menentukan Jumlah Klaster Optimal (k) ---
st.header("2. Menentukan Klaster Optimal ($k$)")

# --- a) Elbow Method (WCSS) ---
wcss = []
K_range = range(1, 11)

for k in K_range:
    kmeans_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans_temp.fit(X_scaled)
    wcss.append(kmeans_temp.inertia_)

fig_elbow, ax_elbow = plt.subplots(figsize=(7, 5))
ax_elbow.plot(K_range, wcss, marker='o', color='#3498db')
ax_elbow.set_title("Elbow Method (WCSS)")
ax_elbow.set_xlabel("Jumlah Klaster (k)")
ax_elbow.set_ylabel("WCSS (Lebih Rendah Lebih Baik)")
ax_elbow.grid(True, linestyle='--', alpha=0.7)

st.subheader("A. Plot Elbow Method")
st.pyplot(fig_elbow, use_container_width=True)

# --- b) Metrik Validasi: Silhouette & Davies-Bouldin ---
silhouette_scores = []
db_scores = []
k_values = range(2, 11)

for k in k_values:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    sil_score = silhouette_score(X_scaled, labels)
    db_score = davies_bouldin_score(X_scaled, labels)
    
    silhouette_scores.append(sil_score)
    db_scores.append(db_score)

metrics_df = pd.DataFrame({
    'k': k_values,
    'Silhouette Score': silhouette_scores,
    'Davies-Bouldin Index': db_scores
}).round(4)


# Display Metrics Table
st.subheader("B. Evaluasi Metrik (Skor Kualitas Klaster)")
st.dataframe(metrics_df, use_container_width=True)

# Plot Metrik
col1, col2 = st.columns(2)

with col1:
    fig_sil, ax_sil = plt.subplots(figsize=(7, 5))
    ax_sil.plot(k_values, silhouette_scores, marker='o', color='#2ecc71', linewidth=2)
    ax_sil.set_title('Silhouette Score (Lebih tinggi lebih baik)')
    ax_sil.set_xlabel('Jumlah Klaster (k)')
    ax_sil.set_ylabel('Score')
    ax_sil.grid(True, linestyle='--', alpha=0.7)
    st.pyplot(fig_sil, use_container_width=True)

with col2:
    fig_db, ax_db = plt.subplots(figsize=(7, 5))
    ax_db.plot(k_values, db_scores, marker='o', color='#e74c3c', linewidth=2)
    ax_db.set_title('Davies-Bouldin Index (Lebih rendah lebih baik)')
    ax_db.set_xlabel('Jumlah Klaster (k)')
    ax_db.set_ylabel('Index')
    ax_db.grid(True, linestyle='--', alpha=0.7)
    st.pyplot(fig_db, use_container_width=True)

# --- Tentukan K Optimal berdasarkan visualisasi di atas ---
k_optimal = 3
st.markdown("---")

# --- 3. Clustering Akhir dan Interpretasi ---
st.header(f"3. Hasil Klastering Akhir (k = {k_optimal})")

# Lakukan clustering dengan k optimal yang dipilih
kmeans_final = KMeans(n_clusters=k_optimal, random_state=42, n_init=10)
df['Cluster'] = kmeans_final.fit_predict(X_scaled)

# --- A. Visualisasi Klaster ---
st.subheader("A. Visualisasi Klaster")

vis_col1, vis_col2 = st.columns(2)
# Pilih fitur untuk visualisasi 2D
x_vis = vis_col1.selectbox("Pilih Fitur X", selected_features, index=0)
y_vis = vis_col2.selectbox("Pilih Fitur Y", selected_features, index=1)

#warna
custom_palette = {
    0: '#4CAF50', # Hijau (Rawan Rendah)
    1: '#FFC107', # Kuning/Oranye (Rawan Sedang)
    2: '#F44336'  # Merah (Rawan Tinggi)
}
fig_cluster, ax_cluster = plt.subplots(figsize=(10, 8))
sns.scatterplot(
    data=df,
    x=x_vis,
    y=y_vis,
    hue='Cluster',
    palette=custom_palette,
    s=100,
    ax=ax_cluster
)
ax_cluster.set_title(f"Visualisasi Klaster ({k_optimal} Klaster)")
ax_cluster.set_xlabel(x_vis)
ax_cluster.set_ylabel(y_vis)
ax_cluster.grid(True, linestyle='--', alpha=0.5)

st.pyplot(fig_cluster, use_container_width=True)

# --- B. Interpretasi Klaster ---
st.subheader("B. Interpretasi Karakteristik Klaster (Rata-rata Fitur)")

# Hitung rata-rata fitur untuk setiap klaster
cluster_summary = df.groupby('Cluster')[selected_features].mean().round(2)

# Hitung jumlah anggota per klaster
cluster_counts = df['Cluster'].value_counts().sort_index().to_frame(name='Jumlah Anggota')

# Gabungkan ringkasan dan jumlah
final_summary = cluster_summary.join(cluster_counts)

st.dataframe(final_summary, use_container_width=True)


# --- Konfigurasi Halaman ---
st.set_page_config(
    page_title="Analisis Risiko Malaria",
    layout="wide"
)

# --- Judul Aplikasi ---
st.title("🗺️ Hasil Clustering Risiko Malaria")
st.markdown("Aplikasi untuk menampilkan hasil pengelompokan (clustering) risiko malaria di berbagai kabupaten/kota.")

# --- Fungsi untuk Memuat Data ---
@st.cache_data
def load_data():
    """Memuat data hasil clustering yang telah disimpan."""
    try:
        # Asumsi 'MALARIA_hasil_clustering.csv' memiliki kolom 'tahun'
        data = pd.read_csv('MALARIA_hasil_clustering.csv')
        # Pastikan kolom 'tahun' bertipe integer untuk sorting yang benar
        if 'tahun' in data.columns:
            data['tahun'] = data['tahun'].astype(int) 
        return data
    except FileNotFoundError:
        st.error("File 'MALARIA_hasil_clustering.csv' tidak ditemukan. Pastikan file tersebut ada di direktori yang sama dengan `app.py`.")
        return pd.DataFrame()

df = load_data()

if not df.empty:
    
    # --- Filter Sidebar ---
    with st.sidebar:
        st.header("⚙️ Filter Data")
        
        # 1. FILTER TAHUN BARU
        if 'tahun' in df.columns:
            # Dapatkan daftar unik tahun, lalu urutkan dari yang terbaru (descending)
            unique_years = sorted(df['tahun'].unique().tolist(), reverse=True)
            year_options = ['Semua Tahun'] + unique_years
            
            selected_year = st.selectbox(
                "Pilih Tahun Data:",
                year_options
            )
        else:
             st.warning("Kolom 'tahun' tidak ditemukan dalam data.")
             selected_year = 'Semua Tahun' # Default jika kolom tahun tidak ada
        # ---------------------

        # Pilihan untuk memfilter Kategori Risiko
        risk_options = ['Semua Risiko'] + df['Kategori_Resiko'].unique().tolist()
        selected_risk = st.selectbox(
            "Pilih Kategori Risiko:",
            risk_options
        ).replace('Semua Risiko', 'Semua') # Ganti 'Semua Risiko' menjadi 'Semua' untuk logika filter di bawah

        # Cekbox untuk menampilkan semua kolom atau hanya yang penting
        show_all_cols = st.checkbox("Tampilkan Semua Kolom", value=False)
    
    # --- Menerapkan Filter ---
    filtered_df = df.copy()
    
    # Menerapkan Filter TAHUN
    if selected_year != 'Semua Tahun' and 'tahun' in df.columns:
        filtered_df = filtered_df[filtered_df['tahun'] == selected_year]

    # Menerapkan Filter RISIKO
    if selected_risk != 'Semua':
        filtered_df = filtered_df[filtered_df['Kategori_Resiko'] == selected_risk]
        
    
    # --- Ringkasan Statistik ---
    st.header("📊 Ringkasan Data")
    
    col1, col2, col3 = st.columns(3)
    
    total_daerah = len(filtered_df)
    
    # Hitung jumlah daerah per kategori (berdasarkan data yang difilter)
    if not filtered_df.empty:
        count_per_risk = filtered_df['Kategori_Resiko'].value_counts().sort_index()
    else:
        count_per_risk = pd.Series()

    with col1:
        st.metric(label="Total Data (Tahun & Risiko Terpilih)", value=total_daerah)
    
    with col2:
        # Cek dan tampilkan jumlah untuk setiap kategori
        rawan_rendah = count_per_risk.get('Rawan Rendah', 0)
        st.metric(label="Rawan Rendah (Cluster 0)", value=rawan_rendah)

    with col3:
        # Tampilkan kategori risiko tertinggi (Cluster ID 2)
        rawan_tinggi = count_per_risk.get('Rawan Tinggi', 0)
        st.metric(label="Rawan Tinggi (Cluster 2)", value=rawan_tinggi)

    st.markdown("---")

    # --- Tampilan Utama Data ---
    st.header("📋 Data Clustering per Kabupaten/Kota")
    
    # Menampilkan informasi filter yang aktif
    year_info = selected_year if selected_year != 'Semua Tahun' else 'Semua Tahun'
    risk_info = selected_risk if selected_risk != 'Semua' else 'Semua Risiko'
    st.subheader(f"Data Tahun **{year_info}**, Risiko **{risk_info}** ({len(filtered_df)} Data)")

    if not filtered_df.empty:
        # Menentukan kolom yang akan ditampilkan
        if show_all_cols:
            cols_to_display = filtered_df.columns.tolist()
        else:
            # Kolom kunci yang sudah Anda sebutkan
            cols_to_display = [
                'nama_kabupaten_kota',
                'tahun', # Tampilkan kolom tahun
                'jumlah_kasus', 
                'persentase_sanitasi_layak', 
                'jumlah_puskesmas', 
                'kepadatan_penduduk', 
                'Cluster_ID', 
                'Kategori_Resiko'
            ]
            cols_to_display = [col for col in cols_to_display if col in filtered_df.columns]
        
        # Menampilkan DataFrame hasil filter
        st.dataframe(filtered_df[cols_to_display])
    else:
        st.info("Tidak ada data yang tersedia untuk kombinasi filter yang dipilih.")

    # --- Sisa kode (Interpretasi Cluster dan Summary) dapat mengikuti kode sebelumnya ---
    # ... (lanjutkan dengan interpretasi cluster dan visualisasi jika diperlukan)
    
    # ...

st.markdown("""
<style>
.stAlert {
    border-left: 5px solid #3498db;
    background-color: #eaf6ff;
    padding: 10px;
    border-radius: 5px;
}
</style>
<div class="stAlert">
Interpretasi: Klaster yang memiliki 'jumlah_kasus' tinggi dan 'persentase_sanitasi_layak' rendah biasanya merupakan area dengan risiko tertinggi.</div>
""", unsafe_allow_html=True)