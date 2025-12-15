"""
TUGAS AKHIR 09 (TA-09)
Aplikasi Web Simulasi Pertumbuhan Penduduk dengan Metode Euler

NIM: 3001230041
Topik: Pertumbuhan Penduduk (Model Logistik)
Framework: Streamlit

Cara Menjalankan:
    streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# KONFIGURASI HALAMAN
# ============================================================================

st.set_page_config(
    page_title="Simulasi Pertumbuhan Penduduk - Metode Euler",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS untuk styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# FUNGSI-FUNGSI UTAMA
# ============================================================================

@st.cache_data
def load_data():
    """Load dataset populasi dunia"""
    try:
        # Coba load dari CSV
        df = pd.read_csv('world_population.csv')
        
        # Transform CSV data: aggregate world population by year
        year_columns = [col for col in df.columns if col.isdigit() or 'population' in col.lower()]
        
        # Extract year and population columns
        year_cols = [col for col in df.columns if col.isdigit()]
        
        if year_cols:
            # Sum population for all countries per year
            world_pop_by_year = df[year_cols].sum(axis=0)
            years = np.array([int(col) for col in year_cols])
            population = world_pop_by_year.values / 1e9  # Convert to billions
            
            result_df = pd.DataFrame({
                'Year': years,
                'Population': population
            })
            st.success("✅ Data berhasil dimuat dari CSV!")
            return result_df
        else:
            raise ValueError("No year columns found")
            
    except Exception as e:
        # Jika gagal, buat data sintetis
        years = np.arange(1970, 2024)
        population_real = np.array([
            3.70, 3.77, 3.84, 3.91, 3.99, 4.07, 4.15, 4.23, 4.32, 4.40,
            4.45, 4.53, 4.61, 4.69, 4.77, 4.86, 4.94, 5.03, 5.11, 5.20,
            5.28, 5.37, 5.45, 5.54, 5.62, 5.71, 5.79, 5.88, 5.96, 6.05,
            6.14, 6.23, 6.32, 6.40, 6.49, 6.58, 6.67, 6.76, 6.85, 6.94,
            7.03, 7.12, 7.21, 7.30, 7.38, 7.47, 7.55, 7.63, 7.71, 7.79,
            7.84, 7.87, 7.94, 8.05
        ])
        np.random.seed(42)
        population_real += np.random.normal(0, 0.02, len(population_real))
        
        df = pd.DataFrame({
            'Year': years,
            'Population': population_real
        })
        st.info(f"ℹ️ Menggunakan data sintetis (Error: {str(e)})")
        return df

def logistic_model(t, P0, r, K):
    """Solusi analitik model logistik"""
    exp_term = np.exp(-r * (t - t[0]))
    return K / (1 + ((K - P0) / P0) * exp_term)

def logistic_derivative(P, t, r, K):
    """Fungsi turunan: dP/dt = rP(1 - P/K)"""
    return r * P * (1 - P / K)

def euler_method(derivative_func, P0, t_points, params):
    """Implementasi Metode Euler"""
    n_points = len(t_points)
    P_points = np.zeros(n_points)
    P_points[0] = P0
    h = t_points[1] - t_points[0]
    
    for i in range(n_points - 1):
        slope = derivative_func(P_points[i], t_points[i], *params)
        P_points[i + 1] = P_points[i] + h * slope
    
    return P_points

@st.cache_data
def estimate_parameters(years, population):
    """Estimasi parameter model dari data"""
    t_data = years - years[0]
    P_data = population
    
    P0_guess = P_data[0]
    K_guess = P_data[-1] * 1.2
    r_guess = 0.02
    
    try:
        params_opt, _ = curve_fit(
            logistic_model, 
            t_data, 
            P_data, 
            p0=[P0_guess, r_guess, K_guess],
            maxfev=10000
        )
        P0_fit, r_fit, K_fit = params_opt
    except:
        P0_fit = P_data[0]
        K_fit = 12.0
        growth_rates = np.diff(P_data) / P_data[:-1]
        r_fit = np.mean(growth_rates[:10])
    
    return P0_fit, r_fit, K_fit

def calculate_metrics(y_true, y_pred):
    """Hitung metrik error"""
    mae = np.mean(np.abs(y_true - y_pred))
    mse = np.mean((y_true - y_pred)**2)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return mae, mse, rmse, mape

# ============================================================================
# HEADER APLIKASI
# ============================================================================

st.markdown('<p class="main-header">🌍 Simulasi Pertumbuhan Penduduk Dunia</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Model Logistik dengan Metode Euler</p>', unsafe_allow_html=True)

st.markdown("---")

# ============================================================================
# SIDEBAR - INPUT PARAMETER
# ============================================================================

st.sidebar.header("⚙️ Pengaturan Parameter")
st.sidebar.markdown("Sesuaikan parameter model dan simulasi:")

# Load data
df = load_data()
years = df['Year'].values
population = df['Population'].values
t_data = years - years[0]

# Estimasi parameter default
P0_default, r_default, K_default = estimate_parameters(years, population)

st.sidebar.markdown("### 📊 Parameter Model Logistik")
st.sidebar.latex(r"\frac{dP}{dt} = rP\left(1 - \frac{P}{K}\right)")

# Input parameter dengan slider
P0_input = st.sidebar.number_input(
    "P₀ - Populasi Awal (miliar)",
    min_value=1.0,
    max_value=10.0,
    value=float(P0_default),
    step=0.1,
    help="Populasi pada tahun awal pengamatan"
)

r_input = st.sidebar.slider(
    "r - Laju Pertumbuhan (per tahun)",
    min_value=0.001,
    max_value=0.100,
    value=float(r_default),
    step=0.001,
    format="%.4f",
    help="Laju pertumbuhan intrinsik populasi"
)

K_input = st.sidebar.slider(
    "K - Carrying Capacity (miliar)",
    min_value=8.0,
    max_value=20.0,
    value=float(K_default),
    step=0.5,
    help="Kapasitas daya dukung maksimum"
)

st.sidebar.markdown("### ⚡ Pengaturan Simulasi")

h_input = st.sidebar.select_slider(
    "h - Step Size (tahun)",
    options=[0.1, 0.5, 1.0, 2.0, 5.0],
    value=1.0,
    help="Ukuran langkah untuk Metode Euler"
)

year_end = st.sidebar.slider(
    "Tahun Akhir Prediksi",
    min_value=int(years[-1]),
    max_value=2100,
    value=2050,
    step=5,
    help="Tahun terakhir untuk proyeksi"
)

# Tombol reset
if st.sidebar.button("🔄 Reset ke Default"):
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("### 📖 Tentang Aplikasi")
st.sidebar.info(
    "Aplikasi ini mensimulasikan pertumbuhan populasi dunia menggunakan "
    "**Model Logistik** yang diselesaikan dengan **Metode Euler**. "
    "Sesuaikan parameter untuk melihat dampaknya terhadap hasil simulasi."
)

# ============================================================================
# TAB NAVIGASI
# ============================================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Simulasi & Visualisasi", 
    "📊 Analisis Error", 
    "🔬 Sensitivitas Parameter",
    "📚 Dokumentasi"
])

# ============================================================================
# TAB 1: SIMULASI & VISUALISASI
# ============================================================================

with tab1:
    st.header("📈 Hasil Simulasi")
    
    # Jalankan simulasi
    with st.spinner("⏳ Menjalankan simulasi..."):
        # Simulasi untuk periode data historis
        t_sim = np.arange(0, t_data[-1] + h_input, h_input)
        P_euler = euler_method(logistic_derivative, P0_input, t_sim, (r_input, K_input))
        years_sim = years[0] + t_sim
        
        # Interpolasi untuk membandingkan dengan data aktual
        P_euler_interp = np.interp(years, years_sim, P_euler)
        
        # Solusi analitik
        P_analytic = logistic_model(t_data, P0_input, r_input, K_input)
        
        # Simulasi prediksi masa depan
        t_future = np.arange(0, year_end - years[0] + 1, h_input)
        P_future = euler_method(logistic_derivative, P0_input, t_future, (r_input, K_input))
        years_future = years[0] + t_future
    
    # Metrik Utama
    col1, col2, col3, col4 = st.columns(4)
    
    mae, mse, rmse, mape = calculate_metrics(population, P_euler_interp)
    
    with col1:
        st.metric("📊 MAE", f"{mae:.4f} M", help="Mean Absolute Error")
    with col2:
        st.metric("📊 RMSE", f"{rmse:.4f} M", help="Root Mean Squared Error")
    with col3:
        st.metric("📊 MAPE", f"{mape:.2f}%", help="Mean Absolute Percentage Error")
    with col4:
        r0 = r_input / (r_input / K_input)  # Simplified R0
        st.metric("🦠 R₀", f"{K_input:.2f}", help="Carrying Capacity")
    
    st.markdown("---")
    
    # Visualisasi Utama
    col_left, col_right = st.columns([2, 1])
    
    with col_left:
        st.subheader("📉 Grafik Simulasi Lengkap")
        
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        
        # Plot data historis
        ax1.plot(years, population, 'bo', markersize=6, label='Data Aktual (1970-2023)', 
                alpha=0.7, zorder=5)
        
        # Plot hasil Euler historis
        ax1.plot(years_sim[years_sim <= years[-1]], 
                P_euler[years_sim <= years[-1]], 
                'r-', linewidth=2.5, label=f'Metode Euler (h={h_input})', alpha=0.8)
        
        # Plot prediksi masa depan
        future_mask = years_future > years[-1]
        ax1.plot(years_future[future_mask], 
                P_future[future_mask], 
                'r--', linewidth=2, label='Prediksi Euler (2024+)', alpha=0.7)
        
        # Plot solusi analitik
        ax1.plot(years, P_analytic, 'g--', linewidth=1.5, 
                label='Solusi Analitik', alpha=0.6)
        
        # Carrying capacity line
        ax1.axhline(y=K_input, color='orange', linestyle=':', linewidth=2, 
                   label=f'Carrying Capacity K={K_input:.1f}B', alpha=0.7)
        
        # Vertical line untuk batas data
        ax1.axvline(x=years[-1], color='gray', linestyle='--', linewidth=1, alpha=0.5)
        ax1.text(years[-1], ax1.get_ylim()[1]*0.95, ' 2023\n (Data Terakhir)', 
                fontsize=9, color='gray')
        
        ax1.set_xlabel('Tahun', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Populasi (Miliar)', fontsize=11, fontweight='bold')
        ax1.set_title('Simulasi Pertumbuhan Populasi Dunia\n(Model Logistik dengan Metode Euler)', 
                     fontsize=12, fontweight='bold')
        ax1.legend(loc='lower right', fontsize=9)
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(years[0]-2, year_end+2)
        
        st.pyplot(fig1)
        plt.close()
    
    with col_right:
        st.subheader("🎯 Informasi Parameter")
        
        st.markdown(f"""
        <div class="metric-card">
        <h4>📌 Parameter Model</h4>
        <ul>
            <li><b>P₀:</b> {P0_input:.2f} miliar</li>
            <li><b>r:</b> {r_input:.5f} per tahun</li>
            <li><b>r (%):</b> {r_input*100:.3f}%</li>
            <li><b>K:</b> {K_input:.2f} miliar</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div class="metric-card">
        <h4>⚙️ Konfigurasi Simulasi</h4>
        <ul>
            <li><b>Step Size:</b> {h_input} tahun</li>
            <li><b>Periode:</b> {years[0]} - {year_end}</li>
            <li><b>Total Iterasi:</b> {len(t_future)} step</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
        
        # Prediksi nilai tertentu
        st.markdown("### 🔮 Prediksi Populasi")
        milestone_years = [2030, 2040, 2050, 2075, 2100]
        for my in milestone_years:
            if my <= year_end and my >= years[0]:
                idx = np.argmin(np.abs(years_future - my))
                st.write(f"**Tahun {my}:** {P_future[idx]:.3f} miliar")
    
    st.markdown("---")
    
    # Grafik Detail
    st.subheader("🔍 Detail Simulasi (Zoom)")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Zoom 20 tahun terakhir data
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        start_idx = max(0, len(years) - 20)
        
        ax2.plot(years[start_idx:], population[start_idx:], 'bo-', 
                markersize=6, label='Data Aktual')
        
        mask_sim = (years_sim >= years[start_idx]) & (years_sim <= years[-1])
        ax2.plot(years_sim[mask_sim], P_euler[mask_sim], 'r-', 
                linewidth=2, label='Metode Euler')
        
        ax2.plot(years[start_idx:], P_analytic[start_idx:], 'g--', 
                linewidth=1.5, label='Analitik')
        
        ax2.set_xlabel('Tahun')
        ax2.set_ylabel('Populasi (Miliar)')
        ax2.set_title('Detail: 20 Tahun Terakhir Data')
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)
        
        st.pyplot(fig2)
        plt.close()
    
    with col2:
        # Zoom prediksi 30 tahun ke depan
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        
        future_30_mask = (years_future >= years[-1]-5) & (years_future <= years[-1]+30)
        
        ax3.plot(years_future[future_30_mask], P_future[future_30_mask], 
                'r-', linewidth=2.5, label='Prediksi Euler')
        ax3.axhline(y=K_input, color='orange', linestyle=':', 
                   linewidth=2, label=f'K={K_input:.1f}B')
        ax3.axvline(x=years[-1], color='gray', linestyle='--', 
                   linewidth=1, alpha=0.5)
        
        ax3.set_xlabel('Tahun')
        ax3.set_ylabel('Populasi (Miliar)')
        ax3.set_title('Detail: Prediksi 30 Tahun ke Depan')
        ax3.legend(fontsize=8)
        ax3.grid(True, alpha=0.3)
        
        st.pyplot(fig3)
        plt.close()

# ============================================================================
# TAB 2: ANALISIS ERROR
# ============================================================================

with tab2:
    st.header("📊 Analisis Error dan Akurasi")
    
    # Hitung error
    error_vs_data = population - P_euler_interp
    error_vs_analytic = P_analytic - P_euler_interp
    
    # Metrik detail
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 Error vs Data Aktual")
        mae_d, mse_d, rmse_d, mape_d = calculate_metrics(population, P_euler_interp)
        
        st.markdown(f"""
        | Metrik | Nilai |
        |--------|-------|
        | **MAE** | {mae_d:.6f} miliar |
        | **MSE** | {mse_d:.6f} |
        | **RMSE** | {rmse_d:.6f} miliar |
        | **MAPE** | {mape_d:.4f}% |
        | **Max Error** | {np.max(np.abs(error_vs_data)):.6f} miliar |
        | **Min Error** | {np.min(np.abs(error_vs_data)):.6f} miliar |
        """)
    
    with col2:
        st.subheader("🎯 Error vs Solusi Analitik")
        mae_a, mse_a, rmse_a, mape_a = calculate_metrics(P_analytic, P_euler_interp)
        
        st.markdown(f"""
        | Metrik | Nilai |
        |--------|-------|
        | **MAE** | {mae_a:.6f} miliar |
        | **MSE** | {mse_a:.6f} |
        | **RMSE** | {rmse_a:.6f} miliar |
        | **MAPE** | {mape_a:.4f}% |
        | **Max Error** | {np.max(np.abs(error_vs_analytic)):.6f} miliar |
        | **Min Error** | {np.min(np.abs(error_vs_analytic)):.6f} miliar |
        """)
    
    st.markdown("---")
    
    # Visualisasi Error
    col1, col2 = st.columns(2)
    
    with col1:
        fig4, ax4 = plt.subplots(figsize=(7, 5))
        ax4.plot(years, error_vs_data, 'b-', linewidth=2, label='Error')
        ax4.axhline(y=0, color='black', linestyle='--', linewidth=1)
        ax4.fill_between(years, 0, error_vs_data, alpha=0.3)
        ax4.set_xlabel('Tahun')
        ax4.set_ylabel('Error (Miliar)')
        ax4.set_title(f'Error: Euler vs Data Aktual\nRMSE={rmse_d:.4f}')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        st.pyplot(fig4)
        plt.close()
    
    with col2:
        fig5, ax5 = plt.subplots(figsize=(7, 5))
        ax5.plot(years, error_vs_analytic, 'r-', linewidth=2, label='Error')
        ax5.axhline(y=0, color='black', linestyle='--', linewidth=1)
        ax5.fill_between(years, 0, error_vs_analytic, alpha=0.3, color='red')
        ax5.set_xlabel('Tahun')
        ax5.set_ylabel('Error (Miliar)')
        ax5.set_title(f'Error: Euler vs Solusi Analitik\nRMSE={rmse_a:.6f}')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        st.pyplot(fig5)
        plt.close()
    
    st.markdown("---")
    
    # Tabel perbandingan
    st.subheader("📋 Tabel Perbandingan Nilai (10 Tahun Terakhir)")
    
    compare_df = pd.DataFrame({
        'Tahun': years[-10:],
        'Data Aktual': population[-10:],
        'Euler': P_euler_interp[-10:],
        'Analitik': P_analytic[-10:],
        'Error (Data)': error_vs_data[-10:],
        'Error (Analitik)': error_vs_analytic[-10:]
    })
    
    st.dataframe(compare_df.style.format({
        'Data Aktual': '{:.4f}',
        'Euler': '{:.4f}',
        'Analitik': '{:.4f}',
        'Error (Data)': '{:.6f}',
        'Error (Analitik)': '{:.6f}'
    }), use_container_width=True)

# ============================================================================
# TAB 3: SENSITIVITAS PARAMETER
# ============================================================================

with tab3:
    st.header("🔬 Analisis Sensitivitas Parameter")
    
    st.markdown("""
    Bagian ini menunjukkan bagaimana perubahan parameter mempengaruhi hasil simulasi.
    Gunakan slider di sidebar untuk melihat pengaruhnya secara real-time.
    """)
    
    st.markdown("---")
    
    # Sensitivitas Step Size
    st.subheader("⚡ Pengaruh Step Size (h)")
    
    step_sizes = [0.1, 0.5, 1.0, 2.0, 5.0]
    results_h = {}
    mae_h = []
    
    for h_test in step_sizes:
        t_test = np.arange(0, t_data[-1] + h_test, h_test)
        P_test = euler_method(logistic_derivative, P0_input, t_test, (r_input, K_input))
        years_test = years[0] + t_test
        P_test_interp = np.interp(years, years_test, P_test)
        
        results_h[h_test] = (years_test, P_test)
        mae_test, _, _, _ = calculate_metrics(population, P_test_interp)
        mae_h.append(mae_test)
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig6, ax6 = plt.subplots(figsize=(7, 5))
        ax6.plot(years, population, 'ko', markersize=4, label='Data Aktual', alpha=0.5)
        
        colors = ['blue', 'green', 'red', 'purple', 'orange']
        for (h_test, (y_test, p_test)), color in zip(results_h.items(), colors):
            ax6.plot(y_test, p_test, color=color, linestyle='--', 
                    linewidth=1.5, label=f'h={h_test}', alpha=0.7)
        
        ax6.set_xlabel('Tahun')
        ax6.set_ylabel('Populasi (Miliar)')
        ax6.set_title('Perbandingan Hasil dengan Berbagai Step Size')
        ax6.legend(fontsize=8)
        ax6.grid(True, alpha=0.3)
        st.pyplot(fig6)
        plt.close()
    
    with col2:
        fig7, ax7 = plt.subplots(figsize=(7, 5))
        ax7.plot(step_sizes, mae_h, 'bo-', linewidth=2, markersize=8)
        ax7.set_xlabel('Step Size (h)')
        ax7.set_ylabel('Mean Absolute Error (MAE)')
        ax7.set_title('Akurasi vs Step Size\n(Semakin kecil h, semakin akurat)')
        ax7.grid(True, alpha=0.3)
        ax7.set_xticks(step_sizes)
        st.pyplot(fig7)
        plt.close()
    
    # Tabel MAE
    st.markdown("**Tabel MAE untuk berbagai Step Size:**")
    mae_df = pd.DataFrame({
        'Step Size (h)': step_sizes,
        'MAE (miliar)': mae_h,
        'Peningkatan Akurasi': ['Baseline'] + [f"{((mae_h[0]-mae_h[i])/mae_h[0]*100):.2f}%" 
                                                 for i in range(1, len(mae_h))]
    })
    st.dataframe(mae_df, use_container_width=True)
    
    st.markdown("---")
    
    # Sensitivitas r dan K
    st.subheader("📈 Pengaruh Parameter r (Laju Pertumbuhan)")
    
    r_values = [r_input * 0.5, r_input * 0.75, r_input, r_input * 1.25, r_input * 1.5]
    
    fig8, ax8 = plt.subplots(figsize=(10, 5))
    ax8.plot(years, population, 'ko', markersize=4, label='Data Aktual', alpha=0.6)
    
    for r_test in r_values:
        t_test = np.arange(0, year_end - years[0] + 1, 1.0)
        P_test = euler_method(logistic_derivative, P0_input, t_test, (r_test, K_input))
        years_test = years[0] + t_test
        ax8.plot(years_test, P_test, linewidth=2, 
                label=f'r={r_test:.5f} ({r_test/r_input*100:.0f}%)', alpha=0.7)
    
    ax8.axhline(y=K_input, color='red', linestyle=':', linewidth=2, alpha=0.5)
    ax8.set_xlabel('Tahun')
    ax8.set_ylabel('Populasi (Miliar)')
    ax8.set_title('Pengaruh Perubahan Laju Pertumbuhan (r) terhadap Proyeksi')
    ax8.legend(fontsize=8)
    ax8.grid(True, alpha=0.3)
    st.pyplot(fig8)
    plt.close()
    
    st.info("""
    💡 **Interpretasi:**
    - **r lebih besar** → Populasi tumbuh lebih cepat dan mencapai K lebih awal
    - **r lebih kecil** → Populasi tumbuh lebih lambat
    - Semua kurva tetap konvergen ke K (carrying capacity)
    """)
    
    st.markdown("---")
    
    st.subheader("📊 Pengaruh Parameter K (Carrying Capacity)")
    
    K_values = [K_input * 0.8, K_input * 0.9, K_input, K_input * 1.1, K_input * 1.2]
    
    fig9, ax9 = plt.subplots(figsize=(10, 5))
    ax9.plot(years, population, 'ko', markersize=4, label='Data Aktual', alpha=0.6)
    
    colors_k = ['red', 'orange', 'green', 'blue', 'purple']
    for K_test, color in zip(K_values, colors_k):
        t_test = np.arange(0, year_end - years[0] + 1, 1.0)
        P_test = euler_method(logistic_derivative, P0_input, t_test, (r_input, K_test))
        years_test = years[0] + t_test
        ax9.plot(years_test, P_test, color=color, linewidth=2, 
                label=f'K={K_test:.1f}B ({K_test/K_input*100:.0f}%)', alpha=0.7)
        ax9.axhline(y=K_test, color=color, linestyle=':', linewidth=1, alpha=0.3)
    
    ax9.set_xlabel('Tahun')
    ax9.set_ylabel('Populasi (Miliar)')
    ax9.set_title('Pengaruh Perubahan Carrying Capacity (K) terhadap Proyeksi')
    ax9.legend(fontsize=8)
    ax9.grid(True, alpha=0.3)
    st.pyplot(fig9)
    plt.close()
    
    st.info("""
    💡 **Interpretasi:**
    - **K lebih besar** → Populasi dapat tumbuh hingga batas yang lebih tinggi
    - **K lebih kecil** → Populasi terhambat dan stabil di tingkat yang lebih rendah
    - K menentukan "asimtot" atau batas maksimum populasi
    """)

# ============================================================================
# TAB 4: DOKUMENTASI
# ============================================================================

with tab4:
    st.header("📚 Dokumentasi Aplikasi")
    
    st.markdown("""
    ## 🎯 Tentang Aplikasi
    
    Aplikasi web ini dibuat untuk **Tugas Akhir 09 (TA-09)** mata kuliah 
    **Pemodelan dan Simulasi**. Aplikasi ini mensimulasikan pertumbuhan 
    populasi dunia menggunakan **Model Logistik** yang diselesaikan dengan 
    **Metode Euler** secara numerik.
    
    ---
    
    ## 📐 Model Matematika
    
    ### Model Pertumbuhan Logistik
    
    Model logistik menggambarkan pertumbuhan populasi dengan mempertimbangkan 
    kapasitas daya dukung lingkungan:
    """)
    
    st.latex(r"\frac{dP}{dt} = rP\left(1 - \frac{P}{K}\right)")
    
    st.markdown("""
    **Dimana:**
    - **P(t)** = Populasi pada waktu t (dalam miliar)
    - **r** = Laju pertumbuhan intrinsik (per tahun)
    - **K** = Carrying capacity / kapasitas daya dukung (miliar)
    - **dP/dt** = Laju perubahan populasi terhadap waktu
    
    ### Karakteristik Model:
    
    1. **Ketika P << K** (populasi jauh di bawah kapasitas):
       - Pertumbuhan mendekati eksponensial: dP/dt ≈ rP
       - Kompetisi sumber daya rendah
    
    2. **Ketika P → K** (populasi mendekati kapasitas):
       - Pertumbuhan melambat: dP/dt → 0
       - Kompetisi sumber daya tinggi
    
    3. **Kurva Solusi:**
       - Berbentuk sigmoid (kurva S)
       - Asimtotik terhadap K
    
    ---
    
    ## 🔢 Metode Euler
    
    Metode Euler adalah metode numerik orde pertama untuk menyelesaikan 
    persamaan diferensial biasa (ODE).
    
    ### Formula:
    """)
    
    st.latex(r"P_{n+1} = P_n + h \cdot f(P_n, t_n)")
    
    st.markdown("""
    **Dimana:**
    - **Pₙ** = Populasi pada iterasi ke-n
    - **h** = Step size (ukuran langkah)
    - **f(Pₙ, tₙ)** = Fungsi turunan (slope) pada titik (Pₙ, tₙ)
    
    ### Algoritma:
    
    ```python
    1. Set nilai awal: P₀, t₀
    2. For i = 0 to n-1:
        a. Hitung slope: f(Pᵢ, tᵢ) = rPᵢ(1 - Pᵢ/K)
        b. Update: Pᵢ₊₁ = Pᵢ + h × slope
    3. Return array hasil
    ```
    
    ### Trade-off Step Size:
    
    | Step Size | Akurasi | Kecepatan Komputasi |
    |-----------|---------|---------------------|
    | Kecil (h=0.1) | ⭐⭐⭐⭐⭐ | ⭐ |
    | Sedang (h=1.0) | ⭐⭐⭐ | ⭐⭐⭐ |
    | Besar (h=5.0) | ⭐ | ⭐⭐⭐⭐⭐ |
    
    ---
    
    ## 📊 Sumber Data
    
    ### Dataset
    - **Sumber:** World Population Data (Kaggle)
    - **Periode:** 1970 - 2023 (54 tahun)
    - **Resolusi:** Data tahunan
    - **Unit:** Miliar jiwa
    
    ### Estimasi Parameter
    Parameter model (r dan K) diestimasikan menggunakan **Curve Fitting** 
    dengan metode **Least Squares** pada data historis.
    
    ---
    
    ## 📈 Metrik Evaluasi
    
    Aplikasi ini menggunakan beberapa metrik untuk mengevaluasi akurasi simulasi:
    
    1. **MAE (Mean Absolute Error)**
    """)
    st.latex(r"MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|")
    
    st.markdown("2. **MSE (Mean Squared Error)**")
    st.latex(r"MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2")
    
    st.markdown("3. **RMSE (Root Mean Squared Error)**")
    st.latex(r"RMSE = \sqrt{MSE}")
    
    st.markdown("4. **MAPE (Mean Absolute Percentage Error)**")
    st.latex(r"MAPE = \frac{100\%}{n}\sum_{i=1}^{n}\left|\frac{y_i - \hat{y}_i}{y_i}\right|")
    
    st.markdown("""
    ---
    
    ## 🚀 Cara Menggunakan
    
    1. **Sesuaikan Parameter** di sidebar:
       - Ubah nilai P₀, r, K sesuai skenario yang ingin disimulasikan
       - Pilih step size (h) untuk trade-off akurasi vs kecepatan
       - Tentukan tahun akhir prediksi
    
    2. **Lihat Hasil** di Tab "Simulasi & Visualisasi":
       - Grafik menampilkan data aktual vs hasil simulasi
       - Prediksi masa depan hingga tahun yang ditentukan
       - Metrik akurasi ditampilkan secara real-time
    
    3. **Analisis Error** di Tab "Analisis Error":
       - Perbandingan detil dengan data aktual dan solusi analitik
       - Visualisasi error sepanjang waktu
    
    4. **Eksperimen** di Tab "Sensitivitas Parameter":
       - Lihat pengaruh perubahan step size
       - Bandingkan efek variasi parameter r dan K
    
    ---
    
    ## 🛠️ Teknologi
    
    - **Python 3.8+**
    - **Streamlit** - Framework web app
    - **NumPy** - Komputasi numerik
    - **Pandas** - Manipulasi data
    - **Matplotlib** - Visualisasi
    - **SciPy** - Curve fitting
    
    ---
    
    ## 👨‍💻 Informasi Pengembang
    
    - **NIM:** 301230041
    - **Topik:** Pertumbuhan Penduduk (Model Logistik)
    - **Mata Kuliah:** Praktikum Pemodelan dan Simulasi
    - **Dosen:** Mohammad Bayu Anggara, S.Kom., M.Kom.
    
    ---
    
    ## 📝 Referensi
    
    1. Dawkins, P. (2022). *Euler's Method*. Paul's Online Math Notes.
    2. Kumar, A. (2024). *Differential Equations and Simulation: An In-Depth Exploration*. Medium.
    3. Verhulst, P. F. (1838). *Notice sur la loi que la population suit dans son accroissement*. 
    4. World Population Data. Kaggle Dataset.
    
    ---
    
    ## 📬 Feedback
    
    Untuk pertanyaan, saran, atau pelaporan bug, silakan hubungi pengembang 
    atau gunakan fitur feedback di repositori GitHub.
    
    ---
    
    **© 2024 - TA-09 Pemodelan dan Simulasi**
    """)

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; padding: 2rem;'>
    <p>🌍 <b>Simulasi Pertumbuhan Penduduk Dunia</b> | Metode Euler</p>
    <p>Tugas Akhir 09 - Pemodelan dan Simulasi | NIM: 301230041</p>
    <p>Dibuat dengan ❤️ menggunakan Streamlit</p>
</div>
""", unsafe_allow_html=True)