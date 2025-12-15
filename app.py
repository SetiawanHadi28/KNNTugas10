import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib
matplotlib.use('Agg')  # Set backend untuk Streamlit Cloud
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Konfigurasi halaman
st.set_page_config(
    page_title="KNN Fraud Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Fungsi untuk load CSS dari index.html
def load_css_from_html():
    """Load dan inject CSS dari index.html ke Streamlit"""
    try:
        import re
        with open('templates/index.html', 'r', encoding='utf-8') as f:
            html_content = f.read()
        
        # Extract style dari HTML
        style_match = re.search(r'<style[^>]*>(.*?)</style>', html_content, re.DOTALL)
        if style_match:
            style_content = style_match.group(1)
            # Inject CSS ke Streamlit
            st.markdown(f"<style>{style_content}</style>", unsafe_allow_html=True)
            return True
    except FileNotFoundError:
        return False
    except Exception:
        return False

# Load CSS dari index.html
load_css_from_html()

# Fungsi untuk train model (jika belum ada)
def train_model_if_needed():
    """Train model jika file .pkl belum ada"""
    import pandas as pd
    import numpy as np
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.metrics import accuracy_score
    
    st.info("🔄 Model belum ditemukan. Melatih model... (ini mungkin memakan waktu beberapa saat)")
    
    # Load dan gabungkan dataset
    transaction_records = pd.read_csv('Data/Transaction Data/transaction_records.csv')
    fraud_indicators = pd.read_csv('Data/Fraudulent Patterns/fraud_indicators.csv')
    amount_data = pd.read_csv('Data/Transaction Amounts/amount_data.csv')
    anomaly_scores = pd.read_csv('Data/Transaction Amounts/anomaly_scores.csv')
    customer_data = pd.read_csv('Data/Customer Profiles/customer_data.csv')
    transaction_metadata = pd.read_csv('Data/Transaction Data/transaction_metadata.csv')
    
    df = transaction_records.merge(fraud_indicators, on='TransactionID', how='inner')
    df = df.merge(amount_data, on='TransactionID', how='inner')
    df = df.merge(anomaly_scores, on='TransactionID', how='inner')
    df = df.merge(transaction_metadata, on='TransactionID', how='inner')
    df = df.merge(customer_data, on='CustomerID', how='inner')
    
    # Pilih fitur
    features = ['Amount', 'TransactionAmount', 'AnomalyScore', 'Age']
    X = df[features].copy()
    y = df['FraudIndicator'].copy()
    
    # Handle missing values
    if X.isnull().sum().sum() > 0:
        X = X.fillna(X.median())
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Cari K optimal (disederhanakan: test K 1-20 saja)
    progress_bar = st.progress(0)
    status_text = st.empty()
    k_range = range(1, 21)
    k_scores = []
    
    for idx, k in enumerate(k_range):
        knn = KNeighborsClassifier(n_neighbors=k)
        scores = cross_val_score(knn, X_train_scaled, y_train, cv=5, scoring='accuracy')
        k_scores.append(scores.mean())
        progress_bar.progress((idx + 1) / len(k_range))
        status_text.text(f"Mencari K optimal... K = {k}/{max(k_range)}")
    
    optimal_k = k_range[np.argmax(k_scores)]
    max_score = max(k_scores)
    
    # Train model final
    status_text.text("Training model final...")
    knn_model = KNeighborsClassifier(n_neighbors=optimal_k)
    knn_model.fit(X_train_scaled, y_train)
    
    # Evaluasi
    y_test_pred = knn_model.predict(X_test_scaled)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    
    # Simpan model dan scaler
    with open('knn_model.pkl', 'wb') as f:
        pickle.dump(knn_model, f)
    
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    # Simpan info model
    model_info = {
        'optimal_k': optimal_k,
        'features': features,
        'test_accuracy': test_accuracy,
        'k_scores': dict(zip(k_range, k_scores))
    }
    
    with open('model_info.pkl', 'wb') as f:
        pickle.dump(model_info, f)
    
    progress_bar.empty()
    status_text.empty()
    st.success(f"✅ Model berhasil di-train! K Optimal: {optimal_k}, Accuracy: {test_accuracy:.2%}")
    
    return knn_model, scaler, model_info

# Cache untuk load model (hanya load sekali)
@st.cache_resource
def load_model():
    """Load model, scaler, dan info yang sudah di-train"""
    try:
        with open('knn_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        with open('model_info.pkl', 'rb') as f:
            info = pickle.load(f)
        return model, scaler, info
    except FileNotFoundError:
        # Auto-train model jika belum ada
        return train_model_if_needed()

# Load model
model, scaler, model_info = load_model()

# Sidebar untuk navigasi
st.sidebar.title("📋 Menu")
page = st.sidebar.selectbox(
    "Pilih Halaman",
    ["🏠 Home", "🔮 Prediksi", "📊 Visualisasi", "ℹ️ Tentang Model"]
)

# Fungsi untuk load body content dari index.html
def load_html_body():
    """Load body content dari index.html (tanpa style, karena sudah di-inject sebelumnya)"""
    try:
        import re
        with open('templates/index.html', 'r', encoding='utf-8') as f:
            html_content = f.read()
        
        # Extract body content saja (tanpa style karena sudah di-inject)
        body_match = re.search(r'<body[^>]*>(.*?)</body>', html_content, re.DOTALL)
        if body_match:
            body_content = body_match.group(1)
            # Hapus script tags untuk menghindari konflik
            body_content = re.sub(r'<script.*?</script>', '', body_content, flags=re.DOTALL)
            return body_content
    except FileNotFoundError:
        return None
    except Exception:
        return None

# Load dan tampilkan index.html untuk halaman Home
if page == "🏠 Home":
    
    # Welcome Card
    st.markdown("""
    <div class="welcome-card">
        <h2>Selamat Datang! 👋</h2>
        <p>
            Sistem ini menggunakan algoritma Machine Learning <strong>KNN (K-Nearest Neighbors)</strong> untuk 
            mendeteksi transaksi yang berpotensi fraud. Masukkan data transaksi Anda dan dapatkan prediksi 
            real-time apakah transaksi tersebut normal atau fraud.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Feature Cards
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="feature-card-home">
            <div class="feature-icon-home">🎯</div>
            <div class="feature-title-home">Prediksi Akurat</div>
            <div class="feature-desc-home">Model KNN dengan K optimal untuk hasil terbaik</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card-home">
            <div class="feature-icon-home">📊</div>
            <div class="feature-title-home">Visualisasi Data</div>
            <div class="feature-desc-home">Heatmap, scatter plot, dan diagram evaluasi</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="feature-card-home">
            <div class="feature-icon-home">⚡</div>
            <div class="feature-title-home">Real-time</div>
            <div class="feature-desc-home">Prediksi instan dengan probabilitas</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Model Statistics
    st.markdown("### 📈 Statistik Model")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("K Optimal", model_info['optimal_k'])
    with col2:
        st.metric("Accuracy", f"{model_info['test_accuracy']:.2%}")
    with col3:
        st.metric("Jumlah Fitur", len(model_info['features']))
    with col4:
        st.metric("Algoritma", "KNN")
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Call to Action
    st.markdown("""
    <div class="cta-card">
        <h2>Siap untuk Memprediksi?</h2>
        <p>Pilih menu <strong>Prediksi</strong> di sidebar untuk mulai menggunakan sistem ini</p>
    </div>
    """, unsafe_allow_html=True)
    
elif page == "🔮 Prediksi":
    st.header("🔮 Prediksi Fraud Detection")
    st.markdown("Masukkan data transaksi untuk memprediksi apakah transaksi tersebut fraud atau normal.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        amount = st.number_input("Amount", min_value=0.0, value=50.0, step=0.1)
        transaction_amount = st.number_input("Transaction Amount", min_value=0.0, value=45.0, step=0.1)
    
    with col2:
        anomaly_score = st.slider("Anomaly Score", min_value=0.0, max_value=1.0, value=0.1, step=0.01)
        age = st.number_input("Age", min_value=1, max_value=100, value=35, step=1)
    
    # Tombol prediksi
    if st.button("🔮 Prediksi", type="primary", use_container_width=True):
        # Prepare data
        input_data = pd.DataFrame({
            'Amount': [amount],
            'TransactionAmount': [transaction_amount],
            'AnomalyScore': [anomaly_score],
            'Age': [age]
        })
        
        # Scale data
        input_scaled = scaler.transform(input_data)
        
        # Prediksi
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0]
        
        # Tampilkan hasil
        st.markdown("---")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if prediction == 1:
                st.error("🚨 **FRAUD**")
            else:
                st.success("✅ **NORMAL**")
        
        with col2:
            st.metric("Probabilitas Normal", f"{probability[0]:.2%}")
        
        with col3:
            st.metric("Probabilitas Fraud", f"{probability[1]:.2%}")
        
        # Visualisasi probabilitas
        fig, ax = plt.subplots(figsize=(8, 4))
        categories = ['Normal', 'Fraud']
        colors = ['#2ecc71', '#e74c3c']
        bars = ax.bar(categories, probability, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
        ax.set_ylabel('Probabilitas', fontsize=12, fontweight='bold')
        ax.set_title('Hasil Prediksi', fontsize=14, fontweight='bold', pad=15)
        ax.set_ylim([0, 1])
        
        # Tambahkan nilai di atas bar
        for bar, prob in zip(bars, probability):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                   f'{prob:.2%}', ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        st.pyplot(fig)

elif page == "📊 Visualisasi":
    st.header("Visualisasi Data")
    
    # Load data untuk visualisasi
    @st.cache_data
    def load_data():
        transaction_records = pd.read_csv('Data/Transaction Data/transaction_records.csv')
        fraud_indicators = pd.read_csv('Data/Fraudulent Patterns/fraud_indicators.csv')
        amount_data = pd.read_csv('Data/Transaction Amounts/amount_data.csv')
        anomaly_scores = pd.read_csv('Data/Transaction Amounts/anomaly_scores.csv')
        customer_data = pd.read_csv('Data/Customer Profiles/customer_data.csv')
        
        df = transaction_records.merge(fraud_indicators, on='TransactionID', how='inner')
        df = df.merge(amount_data, on='TransactionID', how='inner')
        df = df.merge(anomaly_scores, on='TransactionID', how='inner')
        df = df.merge(customer_data, on='CustomerID', how='inner')
        
        return df
    
    df = load_data()
    features = ['Amount', 'TransactionAmount', 'AnomalyScore', 'Age']
    X = df[features].copy()
    y = df['FraudIndicator'].copy()
    
    tab1, tab2, tab3 = st.tabs(["Heatmap Korelasi", "Scatter Plot", "Evaluasi K"])
    
    with tab1:
        st.subheader("Heatmap Korelasi Antar Fitur")
        fig, ax = plt.subplots(figsize=(10, 8))
        correlation_matrix = X.corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=1, cbar_kws={"shrink": 0.8}, fmt='.3f', ax=ax)
        ax.set_title('Heatmap Korelasi Antar Fitur', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        st.pyplot(fig)
    
    with tab2:
        st.subheader("Scatter Plot Hubungan Antar Fitur")
        
        col1, col2 = st.columns(2)
        with col1:
            x_feature = st.selectbox("Fitur X", features, index=0)
        with col2:
            y_feature = st.selectbox("Fitur Y", features, index=2)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        normal_data = X[y == 0]
        fraud_data = X[y == 1]
        
        ax.scatter(normal_data[x_feature], normal_data[y_feature],
                  alpha=0.5, label='Normal', color='blue', s=30)
        ax.scatter(fraud_data[x_feature], fraud_data[y_feature],
                  alpha=0.5, label='Fraud', color='red', s=30)
        
        ax.set_xlabel(x_feature, fontsize=12)
        ax.set_ylabel(y_feature, fontsize=12)
        ax.set_title(f'Scatter Plot: {x_feature} vs {y_feature}', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
    
    with tab3:
        st.subheader("Diagram Evaluasi K")
        k_scores = model_info['k_scores']
        optimal_k = model_info['optimal_k']
        max_score = max(k_scores.values())
        
        fig, ax = plt.subplots(figsize=(12, 6))
        k_values = list(k_scores.keys())
        accuracies = list(k_scores.values())
        
        ax.plot(k_values, accuracies, marker='o', linestyle='-', linewidth=2, 
               markersize=8, color='steelblue')
        ax.axvline(x=optimal_k, color='red', linestyle='--', linewidth=2, 
                  label=f'K Optimal = {optimal_k}')
        ax.axhline(y=max_score, color='red', linestyle='--', linewidth=2, alpha=0.5)
        
        ax.set_xlabel('Nilai K', fontsize=12, fontweight='bold')
        ax.set_ylabel('Accuracy (Cross-Validation)', fontsize=12, fontweight='bold')
        ax.set_title('Diagram Evaluasi K: Mencari Nilai K Optimal', 
                    fontsize=14, fontweight='bold', pad=15)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(fontsize=11)
        plt.tight_layout()
        st.pyplot(fig)
        
        st.info(f"**K Optimal:** {optimal_k} dengan accuracy **{max_score:.4f}**")

elif page == "ℹ️ Tentang Model":
    st.header("Informasi Model")
    
    st.subheader("📋 Spesifikasi Model")
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Nilai K Optimal", model_info['optimal_k'])
        st.metric("Test Accuracy", f"{model_info['test_accuracy']:.2%}")
    
    with col2:
        st.metric("Jumlah Fitur", len(model_info['features']))
        st.metric("Algoritma", "K-Nearest Neighbors")
    
    st.subheader("🔧 Fitur yang Digunakan")
    for i, feature in enumerate(model_info['features'], 1):
        st.write(f"{i}. **{feature}**")
    
    st.subheader("📊 Alur Pengerjaan")
    st.markdown("""
    1. **Load Data** - Menggabungkan dataset transaksi
    2. **Split Data** - Membagi data train (80%) dan test (20%)
    3. **Scale Features** - Normalisasi menggunakan StandardScaler
    4. **Cari K Optimal** - Eksperimen K dari 1-20 dengan cross-validation
    5. **Evaluasi Model** - Testing accuracy dan metrics
    6. **Prediksi Data Baru** - Prediksi transaksi baru
    """)
    
    st.subheader("💡 Cara Menggunakan")
    st.markdown("""
    1. Pilih halaman **Prediksi** di sidebar
    2. Masukkan nilai untuk setiap fitur:
       - **Amount**: Jumlah transaksi
       - **Transaction Amount**: Jumlah transaksi aktual
       - **Anomaly Score**: Skor anomali (0-1)
       - **Age**: Usia customer
    3. Klik tombol **Prediksi** untuk melihat hasil
    4. Hasil akan menampilkan prediksi (Normal/Fraud) dan probabilitas
    """)

# Footer (hanya tampil di halaman selain Home)
if page != "🏠 Home":
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; padding: 20px; color: #ffffff;">
        <p><strong>KNN Fraud Detection System</strong> | Dibuat untuk Tugas Machine Learning</p>
        <p style="margin-top: 10px; font-size: 0.9em;">Dibuat dengan menggunakan Streamlit</p>
    </div>
    """, unsafe_allow_html=True)

