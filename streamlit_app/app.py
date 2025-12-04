"""
Streamlit Web Application for Financial Fraud Detection

This application provides an interactive interface for fraud detection,
model evaluation, and data exploration.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import sys
import os
from datetime import datetime
import warnings

# Add the src directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

# Import custom modules
try:
    from preprocessing import DataPreprocessor
    from feature_engineering import FeatureEngineer
    from modeling import FraudDetectionModels
    from evaluation import ModelEvaluator
except ImportError:
    st.error("Unable to import custom modules. Please ensure the src directory is properly configured.")

warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Financial Fraud Detection System",
    page_icon="��",
    layout="wide",
    initial_sidebar_state="expanded"
)

class FraudDetectionApp:
    """Main application class for the Streamlit fraud detection app."""
    
    def __init__(self):
        # Check if data exists in session state and load it
        self.data = st.session_state.get('data', None)
        self.preprocessor = None
        self.feature_engineer = None
        self.model_trainer = None
        self.evaluator = None
        self.models = {}
        self.data_info = {}  # Store metadata about loaded data
    
    def get_memory_usage(self, df):
        """Calculate memory usage of dataframe in MB."""
        return df.memory_usage(deep=True).sum() / 1024 / 1024
    
    def suggest_sample_size(self, file_path):
        """Suggest appropriate sample size based on file size."""
        try:
            file_size = os.path.getsize(file_path) / 1024 / 1024  # MB
            if file_size < 50:
                return "Full dataset"
            elif file_size < 200:
                return "500K rows"
            elif file_size < 500:
                return "100K rows"
            else:
                return "50K rows"
        except:
            return "100K rows"
    
    def generate_fraud_insights(self, data):
        """Generate comprehensive fraud detection insights from the dataset."""
        insights = {
            'overview': {},
            'patterns': {},
            'risks': {},
            'recommendations': []
        }
        
        # Basic fraud statistics
        total_transactions = len(data)
        fraud_transactions = data['isFraud'].sum()
        fraud_rate = (fraud_transactions / total_transactions) * 100
        
        insights['overview'] = {
            'total_transactions': total_transactions,
            'fraud_transactions': fraud_transactions,
            'fraud_rate': fraud_rate,
            'legitimate_transactions': total_transactions - fraud_transactions
        }
        
        # Transaction type analysis
        if 'type' in data.columns:
            type_analysis = data.groupby('type').agg({
                'isFraud': ['count', 'sum', 'mean']
            }).round(4)
            type_analysis.columns = ['total', 'fraud_count', 'fraud_rate']
            type_analysis['fraud_rate'] *= 100
            
            insights['patterns']['transaction_types'] = type_analysis.to_dict('index')
            insights['patterns']['highest_risk_type'] = type_analysis['fraud_rate'].idxmax()
            insights['patterns']['highest_risk_rate'] = type_analysis['fraud_rate'].max()
        
        # Amount analysis
        if 'amount' in data.columns:
            fraud_amounts = data[data['isFraud'] == 1]['amount']
            legit_amounts = data[data['isFraud'] == 0]['amount']
            
            insights['patterns']['amount_analysis'] = {
                'fraud_median': fraud_amounts.median(),
                'fraud_mean': fraud_amounts.mean(),
                'legit_median': legit_amounts.median(),
                'legit_mean': legit_amounts.mean(),
                'fraud_max': fraud_amounts.max() if len(fraud_amounts) > 0 else 0
            }
        
        # Risk factors
        risk_factors = []
        
        # Check for balance inconsistencies
        if all(col in data.columns for col in ['oldbalanceOrg', 'newbalanceOrig', 'amount']):
            balance_errors = ((data['newbalanceOrig'] - data['oldbalanceOrg'] + data['amount']).abs() > 0.01)
            fraud_with_balance_errors = data[balance_errors]['isFraud'].mean() * 100
            if fraud_with_balance_errors > fraud_rate * 2:
                risk_factors.append({
                    'factor': 'Balance Inconsistencies',
                    'fraud_rate': fraud_with_balance_errors,
                    'severity': 'High' if fraud_with_balance_errors > 50 else 'Medium'
                })
        
        # Check for zero balance patterns
        if 'oldbalanceOrg' in data.columns and 'newbalanceOrig' in data.columns:
            zero_balance_mask = (data['oldbalanceOrg'] == 0) & (data['newbalanceOrig'] == 0)
            if zero_balance_mask.any():
                zero_balance_fraud_rate = data[zero_balance_mask]['isFraud'].mean() * 100
                if zero_balance_fraud_rate > fraud_rate * 2:
                    risk_factors.append({
                        'factor': 'Zero Balance Transactions',
                        'fraud_rate': zero_balance_fraud_rate,
                        'severity': 'High' if zero_balance_fraud_rate > 20 else 'Medium'
                    })
        
        insights['risks']['factors'] = risk_factors
        
        # Generate recommendations
        recommendations = []
        
        if fraud_rate > 1.0:
            recommendations.append("⚠️ High fraud rate detected - implement stricter monitoring")
        
        if 'patterns' in insights and 'highest_risk_type' in insights['patterns']:
            risk_type = insights['patterns']['highest_risk_type']
            risk_rate = insights['patterns']['highest_risk_rate']
            if risk_rate > 5.0:
                recommendations.append(f"�� Focus monitoring on {risk_type} transactions (fraud rate: {risk_rate:.2f}%)")
        
        if len(risk_factors) > 0:
            high_risk_factors = [f['factor'] for f in risk_factors if f['severity'] == 'High']
            if high_risk_factors:
                recommendations.append(f"�� Critical: Monitor {', '.join(high_risk_factors)}")
        
        recommendations.append("�� Use feature engineering to create balance ratio and time-based features")
        recommendations.append("�� Train ensemble models for better fraud detection accuracy")
        
        insights['recommendations'] = recommendations
        
        return insights
        
    def load_sample_data(self, n_samples=1000):
        """Load sample fraud detection data for demonstration."""
        # Create sample data similar to the Kaggle dataset structure
        np.random.seed(42)
        
        data = {
            'step': np.random.randint(1, 744, n_samples),  # 1 month in hours
            'type': np.random.choice(['PAYMENT', 'TRANSFER', 'CASH_OUT', 'DEBIT', 'CASH_IN'], n_samples, 
                                   p=[0.4, 0.2, 0.2, 0.1, 0.1]),
            'amount': np.random.lognormal(5, 2, n_samples),
            'nameOrig': [f'C{i}' for i in np.random.randint(1, 100, n_samples)],
            'oldbalanceOrg': np.random.lognormal(8, 2, n_samples),
            'newbalanceOrig': np.random.lognormal(8, 2, n_samples),
            'nameDest': [f'M{i}' for i in np.random.randint(1, 50, n_samples)],
            'oldbalanceDest': np.random.lognormal(8, 2, n_samples),
            'newbalanceDest': np.random.lognormal(8, 2, n_samples),
        }
        
        df = pd.DataFrame(data)
        
        # Create fraud labels (5% fraud rate)
        fraud_mask = np.random.choice([0, 1], n_samples, p=[0.95, 0.05])
        df['isFraud'] = fraud_mask
        
        # Make fraud cases more realistic
        fraud_indices = df[df['isFraud'] == 1].index
        df.loc[fraud_indices, 'type'] = np.random.choice(['TRANSFER', 'CASH_OUT'], len(fraud_indices))
        df.loc[fraud_indices, 'amount'] = np.random.lognormal(7, 1.5, len(fraud_indices))
        
        return df
    
    def align_prediction_features(self, prediction_data: pd.DataFrame, training_features: list) -> pd.DataFrame:
        """
        Align prediction features with training features.
        
        Args:
            prediction_data (pd.DataFrame): Engineered prediction data
            training_features (list): List of feature names used during training
            
        Returns:
            pd.DataFrame: Aligned feature data ready for prediction
        """
        aligned_data = pd.DataFrame()
        
        for feature in training_features:
            if feature in prediction_data.columns:
                # Feature exists in prediction data
                aligned_data[feature] = prediction_data[feature]
            else:
                # Feature missing - fill with appropriate default
                if 'ratio' in feature.lower():
                    # Ratio features - use 1.0 as neutral default
                    aligned_data[feature] = 1.0
                elif 'category' in feature.lower() or 'flag' in feature.lower():
                    # Categorical/flag features - use 0 as default
                    aligned_data[feature] = 0
                elif 'balance' in feature.lower() or 'amount' in feature.lower():
                    # Balance/amount features - use 0.0 as default
                    aligned_data[feature] = 0.0
                elif 'time' in feature.lower() or 'hour' in feature.lower() or 'day' in feature.lower():
                    # Time features - use reasonable defaults
                    if 'hour' in feature.lower():
                        aligned_data[feature] = 12  # Mid-day default
                    elif 'day' in feature.lower():
                        aligned_data[feature] = 3   # Mid-week default
                    else:
                        aligned_data[feature] = 0
                else:
                    # Default to 0 for unknown features
                    aligned_data[feature] = 0.0
        
        # Ensure data types match (convert to numeric where possible)
        for col in aligned_data.columns:
            try:
                aligned_data[col] = pd.to_numeric(aligned_data[col], errors='coerce')
            except:
                pass
        
        # Fill any remaining NaN values with 0
        aligned_data = aligned_data.fillna(0)
        
        return aligned_data
    
    def sidebar_navigation(self):
        """Create sidebar navigation."""
        st.sidebar.title("�� Navigation")
        
        pages = {
            "�� Home": "home",
            "�� Data Explorer": "data_explorer",
            "�� Data Preprocessing": "preprocessing", 
            "⚙️ Feature Engineering": "feature_engineering",
            "�� Model Training": "model_training",
            "�� Model Evaluation": "evaluation",
            "�� Prediction": "prediction"
        }
        
        selected_page = st.sidebar.selectbox("Select Page", list(pages.keys()))
        return pages[selected_page]
    
    def home_page(self):
        """Display the home page."""
        st.title("�� Financial Fraud Detection System")
        
        st.markdown("""
        ## Welcome to the Financial Fraud Detection System
        
        This comprehensive system helps detect fraudulent financial transactions using machine learning techniques.
        
        ### Features:
        - **Data Exploration**: Analyze transaction patterns and distributions
        - **Data Preprocessing**: Clean and prepare data for modeling
        - **Feature Engineering**: Create meaningful features from raw transaction data
        - **Model Training**: Train various machine learning models
        - **Model Evaluation**: Comprehensive evaluation with business metrics
        - **Real-time Prediction**: Make predictions on new transactions
        
        ### Getting Started:
        1. Start by exploring your data in the **Data Explorer**
        2. Preprocess your data to handle missing values and outliers
        3. Engineer features to improve model performance
        4. Train multiple models and compare their performance
        5. Evaluate models using comprehensive metrics
        6. Use the best model for real-time predictions
        
        ### Dataset Information:
        This system is designed to work with the **Financial Fraud Detection dataset by Aman Ali Siddiqui** from Kaggle.
        The dataset contains financial transaction records with features like transaction type, amount, 
        origin/destination balances, and fraud labels.
        
        ### �� Large Dataset (470MB) Loading Guide:
        **Option 1: File Path Method (Recommended)**
        1. Download the Kaggle dataset to your computer
        2. Go to **Data Explorer** → **Local File Path** tab
        3. Enter the full path to your CSV file
        4. Choose sample size or use chunked reading
        
        **Option 2: Raw Folder Method**
        1. Copy CSV to: `data/raw/fraud_detection_dataset.csv`
        2. Go to **Data Explorer** → **Load from Raw Folder** tab
        3. Click "Load from Raw Folder"
        
        **Option 3: Start with Sample Data**
        1. Use **Generate Sample Data** for testing
        2. Experiment with different features
        3. Switch to real data when ready
        """)
        
        # Display dataset statistics if data is loaded
        if self.data is not None:
            st.subheader("�� Dataset Overview")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Transactions", len(self.data))
            with col2:
                fraud_count = self.data['isFraud'].sum() if 'isFraud' in self.data.columns else 0
                st.metric("Fraud Cases", fraud_count)
            with col3:
                fraud_rate = (fraud_count / len(self.data)) * 100 if len(self.data) > 0 else 0
                st.metric("Fraud Rate", f"{fraud_rate:.2f}%")
            with col4:
                total_amount = self.data['amount'].sum() if 'amount' in self.data.columns else 0
                st.metric("Total Amount", f"${total_amount:,.2f}")
    
    def data_explorer_page(self):
        """Display data exploration page."""
        st.title("�� Data Explorer")
        
        # Data loading section
        st.subheader("�� Data Loading Options")
        
        # Add tabs for different loading methods
        tab1, tab2, tab3, tab4 = st.tabs(["�� Local File Path", "☁️ Upload Small File", "�� Sample Data", "⚡ Load from Raw Folder"])
        
        with tab1:
            st.write("**Load Large Dataset from File Path** (Optimized for 6.3M row dataset)")
            
            # Add dataset info
            st.info("�� **Kaggle Dataset Info**: 6.3M rows, 493MB, ~0.13% fraud rate")
            
            file_path = st.text_input(
                "Enter full path to your CSV file:", 
                placeholder="e.g., C:/Users/YourName/Downloads/AIML Dataset.csv",
                help="Best for the 493MB Kaggle fraud detection dataset"
            )
            
            # Show recommended workflow
            with st.expander("�� Recommended Workflow for 6.3M Dataset", expanded=False):
                st.write("""
                **�� For First Time:**
                1. Start with "100K rows (Recommended)" + "Random sample"
                2. Explore patterns, test preprocessing 
                3. Train initial models to validate approach
                
                **�� For Model Development:**
                1. Use "250K-500K rows" for comprehensive testing
                2. Try "Stratified sampling" to preserve fraud ratio
                3. Compare different model performances
                
                **�� For Final Analysis:**
                1. Use "1M-2M rows" for robust model training
                2. Full dataset only if you have 8+ GB RAM
                3. Consider batch processing outside Streamlit
                
                **⚡ Performance Tips:**
                - Random sampling gives better results than sequential
                - Stratified sampling preserves fraud patterns better
                - 100K rows trains models in ~30 seconds vs 10+ minutes for full dataset
                """)
            
            col1, col2 = st.columns(2)
            with col1:
                sample_size = st.selectbox(
                    "Sample size for 6.3M row dataset:", 
                    ["100K rows (Recommended)", "250K rows", "500K rows", "1M rows", "2M rows", "Full dataset (⚠️ Slow)"],
                    index=0,
                    help="6.3M rows total. Start small for exploration, scale up for final analysis."
                )
            with col2:
                sampling_method = st.selectbox(
                    "Sampling method:",
                    ["Random sample (balanced)", "Sequential (first N rows)", "Stratified (preserve fraud ratio)"],
                    index=0,
                    help="Random sampling gives better representation than just first N rows"
                )
            
            if st.button("Load from Path", type="primary"):
                if file_path:
                    try:
                        with st.spinner(f"Loading data from {file_path}..."):
                            # Parse sample size
                            if "Full dataset" in sample_size:
                                nrows = None
                                st.warning("⚠️ Loading full 6.3M dataset - this may take several minutes and use 4+ GB RAM")
                            else:
                                nrows = int(sample_size.split()[0].replace('K', '000').replace('M', '000000'))
                                st.info(f"�� Loading {nrows:,} rows from 6.3M total dataset")
                            
                            # Implement intelligent sampling
                            if sampling_method == "Random sample (balanced)" and nrows:
                                # Random sampling with fraud preservation
                                st.info("�� Using random sampling to get representative data...")
                                
                                # First, get a quick peek at fraud rate
                                sample_peek = pd.read_csv(file_path, nrows=10000)
                                if 'isFraud' in sample_peek.columns:
                                    fraud_rate = sample_peek['isFraud'].mean()
                                    st.write(f"Sample fraud rate: {fraud_rate:.4f} ({fraud_rate*100:.2f}%)")
                                
                                # Load larger sample and randomly select
                                temp_sample_size = min(nrows * 3, 1000000)  # Load 3x more to choose from
                                temp_data = pd.read_csv(file_path, nrows=temp_sample_size)
                                
                                if len(temp_data) > nrows:
                                    # Random sample
                                    self.data = temp_data.sample(n=nrows, random_state=42).reset_index(drop=True)
                                    st.success(f"✅ Random sample of {len(self.data):,} rows selected")
                                else:
                                    self.data = temp_data
                                    
                            elif sampling_method == "Stratified (preserve fraud ratio)" and nrows:
                                # Stratified sampling to preserve fraud ratio
                                st.info("⚖️ Using stratified sampling to preserve fraud ratio...")
                                
                                # Load enough data to stratify properly
                                temp_sample_size = min(nrows * 5, 2000000)
                                temp_data = pd.read_csv(file_path, nrows=temp_sample_size)
                                
                                if 'isFraud' in temp_data.columns and len(temp_data) > nrows:
                                    # Stratified sample
                                    fraud_data = temp_data[temp_data['isFraud'] == 1]
                                    normal_data = temp_data[temp_data['isFraud'] == 0]
                                    
                                    # Calculate how many of each to sample
                                    fraud_ratio = len(fraud_data) / len(temp_data)
                                    fraud_samples = int(nrows * fraud_ratio)
                                    normal_samples = nrows - fraud_samples
                                    
                                    fraud_sample = fraud_data.sample(n=min(fraud_samples, len(fraud_data)), random_state=42)
                                    normal_sample = normal_data.sample(n=min(normal_samples, len(normal_data)), random_state=42)
                                    
                                    self.data = pd.concat([fraud_sample, normal_sample]).sample(frac=1, random_state=42).reset_index(drop=True)
                                    st.success(f"✅ Stratified sample: {len(fraud_sample):,} fraud, {len(normal_sample):,} normal")
                                else:
                                    self.data = temp_data
                                    
                            else:
                                # Sequential loading (original method)
                                if nrows is None:
                                    # Full dataset with chunked reading for memory efficiency
                                    st.warning("Loading full dataset in chunks...")
                                    chunk_size = 100000
                                    chunks = []
                                    total_chunks = 0
                                    progress_bar = st.progress(0)
                                    
                                    try:
                                        for chunk in pd.read_csv(file_path, chunksize=chunk_size):
                                            chunks.append(chunk)
                                            total_chunks += 1
                                            progress_bar.progress(min(total_chunks * chunk_size / 6300000, 1.0))
                                            
                                            # Memory safeguard - stop at 2M rows to prevent crashes
                                            if total_chunks >= 25:
                                                st.warning("⚠️ Stopped at 2M rows to prevent memory issues. Use smaller sample for exploration.")
                                                break
                                    except Exception as e:
                                        st.error(f"Chunked reading failed: {str(e)}")
                                        if chunks:
                                            st.info("Using partially loaded data...")
                                        else:
                                            raise e
                                    
                                    self.data = pd.concat(chunks, ignore_index=True)
                                    progress_bar.empty()
                                else:
                                    # Regular sequential loading
                                    self.data = pd.read_csv(file_path, nrows=nrows)
                            
                            # Store in session state for persistence across pages
                            st.session_state['data'] = self.data
                            st.session_state['data_loaded'] = True
                            
                            st.success(f"✅ Data loaded successfully! Shape: {self.data.shape}")
                            st.info(f"�� Memory usage: {self.data.memory_usage(deep=True).sum() / 1024 / 1024:.1f} MB")
                            
                    except FileNotFoundError:
                        st.error("❌ File not found. Please check the file path.")
                    except Exception as e:
                        st.error(f"❌ Error loading file: {str(e)}")
                        st.write("**Troubleshooting tips:**")
                        st.write("- Make sure the file path is correct")
                        st.write("- Try with a smaller sample size first")
                        st.write("- Ensure the file is not open in another program")
                else:
                    st.warning("Please enter a file path")
        
        with tab2:
            st.write("**Upload Small Files** (< 200MB)")
            st.warning("⚠️ Large files (470MB+) may cause browser issues. Use 'Local File Path' instead.")
            
            uploaded_file = st.file_uploader(
                "Choose CSV file", 
                type=['csv'], 
                help="For files larger than 200MB, use the 'Local File Path' option"
            )
            if uploaded_file is not None:
                try:
                    # Check file size
                    file_size = len(uploaded_file.getvalue()) / 1024 / 1024  # MB
                    st.write(f"File size: {file_size:.1f} MB")
                    
                    if file_size > 200:
                        st.error("⚠️ File too large for upload. Please use 'Local File Path' option instead.")
                    else:
                        with st.spinner("Processing uploaded file..."):
                            self.data = pd.read_csv(uploaded_file)
                            # Store in session state for persistence across pages
                            st.session_state['data'] = self.data
                            st.session_state['data_loaded'] = True
                            st.success(f"✅ Data uploaded successfully! Shape: {self.data.shape}")
                except Exception as e:
                    st.error(f"❌ Error loading file: {str(e)}")
        
        with tab3:
            st.write("**Generate Sample Data** (For testing and demonstration)")
            sample_size = st.selectbox("Sample size:", ["1K", "10K", "50K", "100K"], index=1)
            
            if st.button("Generate Sample Data"):
                with st.spinner("Generating sample data..."):
                    size = int(sample_size.replace('K', '000'))
                    self.data = self.load_sample_data(size)
                    # Store in session state for persistence across pages
                    st.session_state['data'] = self.data
                    st.session_state['data_loaded'] = True
                    st.success(f"✅ Sample data generated! Shape: {self.data.shape}")
        
        with tab4:
            st.write("**Quick Load from Raw Data Folder**")
            st.write("Place your CSV file in: `data/raw/fraud_detection_dataset.csv`")
            
            expected_path = "data/raw/fraud_detection_dataset.csv"
            if st.button("Load from Raw Folder"):
                try:
                    if os.path.exists(expected_path):
                        with st.spinner("Loading data from raw folder..."):
                            # Load first 100K rows for quick exploration
                            self.data = pd.read_csv(expected_path, nrows=100000)
                            # Store in session state for persistence across pages
                            st.session_state['data'] = self.data
                            st.session_state['data_loaded'] = True
                            st.success(f"✅ Data loaded from raw folder! Shape: {self.data.shape}")
                            st.info("�� Showing first 100K rows for performance. Use 'Local File Path' for full dataset.")
                    else:
                        st.error(f"❌ File not found at: {expected_path}")
                        st.write("�� **Setup Instructions:**")
                        st.write("1. Create folder: `data/raw/`")
                        st.write("2. Copy your CSV file there")
                        st.write("3. Rename it to: `fraud_detection_dataset.csv`")
                except Exception as e:
                    st.error(f"❌ Error loading file: {str(e)}")
        
        # Check if data is loaded in session state
        if not st.session_state.get('data_loaded', False) or self.data is None:
            st.info("Please load data to continue with exploration.")
            return
        
        # Dataset overview
        st.subheader("�� Dataset Overview")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Dataset Info:**")
            st.write(f"- Shape: {self.data.shape}")
            st.write(f"- Missing values: {self.data.isnull().sum().sum()}")
            st.write(f"- Memory usage: {self.data.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB")
        
        with col2:
            st.write("**Data Types:**")
            dtype_counts = self.data.dtypes.value_counts()
            for dtype, count in dtype_counts.items():
                st.write(f"- {dtype}: {count} columns")
        
        # Display first few rows
        st.subheader("�� Data Sample")
        st.dataframe(self.data.head(10), width="stretch")
        
        # Statistical summary
        st.subheader("�� Statistical Summary")
        st.dataframe(self.data.describe(), width="stretch")
        
        # Enhanced Visualizations for Fraud Detection
        if 'isFraud' in self.data.columns:
            st.subheader("�� Comprehensive Fraud Analysis Visualizations")
            
            # Create tabs for organized visualization sections
            viz_tab1, viz_tab2, viz_tab3, viz_tab4 = st.tabs([
                "�� Fraud Overview", "�� Amount Analysis", "⏰ Time Patterns", "�� Transaction Flow"
            ])
            
            with viz_tab1:
                st.markdown("### �� Fraud Distribution & Transaction Types")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # Enhanced fraud distribution with metrics
                    fraud_count = self.data['isFraud'].sum()
                    total_count = len(self.data)
                    fraud_rate = (fraud_count / total_count) * 100
                    
                    fig_fraud = px.pie(
                        values=self.data['isFraud'].value_counts().values,
                        names=['Legitimate', 'Fraud'],
                        title=f"Transaction Distribution<br><sub>Fraud Rate: {fraud_rate:.4f}% ({fraud_count:,} / {total_count:,})</sub>",
                        color_discrete_map={'Legitimate': '#2E86C1', 'Fraud': '#E74C3C'}
                    )
                    fig_fraud.update_traces(textposition='inside', textinfo='percent+label')
                    st.plotly_chart(fig_fraud, use_container_width=True)
                
                with col2:
                    # Transaction type fraud rates
                    if 'type' in self.data.columns:
                        type_fraud = self.data.groupby('type').agg({
                            'isFraud': ['count', 'sum']
                        }).round(4)
                        type_fraud.columns = ['Total', 'Fraud_Count']
                        type_fraud['Fraud_Rate'] = (type_fraud['Fraud_Count'] / type_fraud['Total'] * 100).round(4)
                        type_fraud = type_fraud.reset_index()
                        
                        fig_type_rate = px.bar(
                            type_fraud, x='type', y='Fraud_Rate',
                            title="Fraud Rate by Transaction Type",
                            color='Fraud_Rate',
                            color_continuous_scale='Reds',
                            text='Fraud_Rate'
                        )
                        fig_type_rate.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
                        fig_type_rate.update_layout(showlegend=False)
                        st.plotly_chart(fig_type_rate, use_container_width=True)
                
                # Transaction type distribution with fraud overlay
                if 'type' in self.data.columns:
                    fig_type = px.histogram(
                        self.data, x='type', color='isFraud',
                        title="Transaction Volume by Type and Fraud Status",
                        color_discrete_map={0: '#3498DB', 1: '#E74C3C'},
                        barmode='group'
                    )
                    fig_type.update_layout(
                        xaxis_title="Transaction Type",
                        yaxis_title="Number of Transactions",
                        legend_title="Transaction Status"
                    )
                    st.plotly_chart(fig_type, use_container_width=True)
                
            with viz_tab2:
                st.markdown("### �� Transaction Amount Analysis")
                
                if 'amount' in self.data.columns:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Amount distribution comparison
                        fig_amount_hist = px.histogram(
                            self.data, x='amount', color='isFraud',
                            title="Transaction Amount Distribution",
                            color_discrete_map={0: '#3498DB', 1: '#E74C3C'},
                            nbins=50, marginal="box"
                        )
                        fig_amount_hist.update_xaxes(type="log", title="Amount (Log Scale)")
                        fig_amount_hist.update_layout(barmode='overlay')
                        fig_amount_hist.update_traces(opacity=0.7)
                        st.plotly_chart(fig_amount_hist, use_container_width=True)
                    
                    with col2:
                        # Amount box plots by fraud status
                        fig_amount_box = px.box(
                            self.data, x='isFraud', y='amount',
                            title="Amount Distribution: Fraud vs Legitimate",
                            color='isFraud',
                            color_discrete_map={0: '#3498DB', 1: '#E74C3C'}
                        )
                        fig_amount_box.update_yaxes(type="log", title="Amount (Log Scale)")
                        fig_amount_box.update_xaxes(tickmode='array', tickvals=[0, 1], ticktext=['Legitimate', 'Fraud'])
                        st.plotly_chart(fig_amount_box, use_container_width=True)
                    
                    # Amount statistics by fraud status
                    amount_stats = self.data.groupby('isFraud')['amount'].agg(['count', 'mean', 'median', 'std', 'min', 'max']).round(2)
                    amount_stats.index = ['Legitimate', 'Fraud']
                    st.write("**�� Amount Statistics by Fraud Status:**")
                    st.dataframe(amount_stats, use_container_width=True)
                    
                    # High-value transaction analysis
                    high_value_threshold = self.data['amount'].quantile(0.95)
                    high_value_data = self.data[self.data['amount'] >= high_value_threshold]
                    if len(high_value_data) > 0:
                        high_value_fraud_rate = high_value_data['isFraud'].mean() * 100
                        st.metric(
                            f"�� High-Value Transactions (≥ ${high_value_threshold:,.2f})",
                            f"{len(high_value_data):,} transactions",
                            f"Fraud Rate: {high_value_fraud_rate:.2f}%"
                        )
            
            with viz_tab3:
                st.markdown("### ⏰ Temporal Fraud Patterns")
                
                if 'step' in self.data.columns:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Fraud rate over time
                        time_analysis = self.data.groupby('step').agg({
                            'isFraud': ['count', 'sum']
                        }).round(4)
                        time_analysis.columns = ['Total_Transactions', 'Fraud_Count']
                        time_analysis['Fraud_Rate'] = (time_analysis['Fraud_Count'] / time_analysis['Total_Transactions'] * 100).fillna(0)
                        time_analysis = time_analysis.reset_index()
                        
                        fig_time_fraud = px.line(
                            time_analysis, x='step', y='Fraud_Rate',
                            title="Fraud Rate Over Time",
                            line_shape='spline'
                        )
                        fig_time_fraud.update_traces(line_color='#E74C3C', line_width=2)
                        fig_time_fraud.update_layout(
                            xaxis_title="Time Step (Hours)",
                            yaxis_title="Fraud Rate (%)"
                        )
                        st.plotly_chart(fig_time_fraud, use_container_width=True)
                    
                    with col2:
                        # Transaction volume over time
                        fig_time_volume = px.line(
                            time_analysis, x='step', y='Total_Transactions',
                            title="Transaction Volume Over Time",
                            line_shape='spline'
                        )
                        fig_time_volume.update_traces(line_color='#3498DB', line_width=2)
                        fig_time_volume.update_layout(
                            xaxis_title="Time Step (Hours)",
                            yaxis_title="Number of Transactions"
                        )
                        st.plotly_chart(fig_time_volume, use_container_width=True)
                    
                    # Time-based fraud heatmap (if enough data)
                    if len(self.data) > 1000:
                        # Create hour and day features for heatmap
                        time_data = self.data.copy()
                        time_data['hour'] = time_data['step'] % 24
                        time_data['day'] = time_data['step'] // 24
                        
                        if time_data['day'].nunique() > 1:
                            # Create heatmap data
                            heatmap_data = time_data.groupby(['day', 'hour'])['isFraud'].mean().reset_index()
                            heatmap_pivot = heatmap_data.pivot(index='day', columns='hour', values='isFraud').fillna(0)
                            
                            fig_heatmap = px.imshow(
                                heatmap_pivot,
                                title="Fraud Rate Heatmap: Day vs Hour",
                                color_continuous_scale='Reds',
                                aspect='auto'
                            )
                            fig_heatmap.update_layout(
                                xaxis_title="Hour of Day",
                                yaxis_title="Day"
                            )
                            st.plotly_chart(fig_heatmap, use_container_width=True)
            
            with viz_tab4:
                st.markdown("### �� Balance & Transaction Flow Analysis")
                
                col1, col2 = st.columns(2)
                
                # Balance analysis
                if all(col in self.data.columns for col in ['oldbalanceOrg', 'newbalanceOrig']):
                    with col1:
                        # Balance change analysis
                        balance_data = self.data.copy()
                        balance_data['balance_change_orig'] = balance_data['newbalanceOrig'] - balance_data['oldbalanceOrg']
                        balance_data['balance_error'] = (balance_data['balance_change_orig'] + balance_data['amount']).abs() > 0.01
                        
                        # Balance error by fraud status
                        balance_error_analysis = balance_data.groupby(['isFraud', 'balance_error']).size().unstack(fill_value=0)
                        balance_error_pct = balance_error_analysis.div(balance_error_analysis.sum(axis=1), axis=0) * 100
                        
                        fig_balance_error = px.bar(
                            x=balance_error_pct.index,
                            y=[balance_error_pct[True], balance_error_pct[False]],
                            title="Balance Error Patterns",
                            color_discrete_map={'Balance Error': '#E74C3C', 'No Balance Error': '#27AE60'}
                        )
                        fig_balance_error.update_layout(
                            xaxis=dict(tickmode='array', tickvals=[0, 1], ticktext=['Legitimate', 'Fraud']),
                            yaxis_title="Percentage (%)",
                            showlegend=True
                        )
                        st.plotly_chart(fig_balance_error, use_container_width=True)
                    
                    with col2:
                        # Zero balance analysis
                        zero_balance_data = balance_data.copy()
                        zero_balance_data['zero_balance'] = (
                            (zero_balance_data['oldbalanceOrg'] == 0) & 
                            (zero_balance_data['newbalanceOrig'] == 0)
                        )
                        
                        zero_balance_fraud = zero_balance_data.groupby('zero_balance')['isFraud'].agg(['count', 'sum', 'mean']).round(4)
                        zero_balance_fraud['fraud_rate'] = zero_balance_fraud['mean'] * 100
                        
                        fig_zero_balance = px.bar(
                            x=['Non-Zero Balance', 'Zero Balance'],
                            y=zero_balance_fraud['fraud_rate'].values,
                            title="Fraud Rate: Zero vs Non-Zero Balances",
                            color=zero_balance_fraud['fraud_rate'].values,
                            color_continuous_scale='Reds'
                        )
                        fig_zero_balance.update_layout(
                            yaxis_title="Fraud Rate (%)",
                            showlegend=False
                        )
                        st.plotly_chart(fig_zero_balance, use_container_width=True)
                
                # Transaction type and amount correlation
                if 'type' in self.data.columns and 'amount' in self.data.columns:
                    st.write("**�� Insights Summary:**")
                    
                    # Generate key insights
                    insights = []
                    
                    # Fraud rate insight
                    fraud_rate = self.data['isFraud'].mean() * 100
                    insights.append(f"�� Overall fraud rate: **{fraud_rate:.4f}%** ({self.data['isFraud'].sum():,} out of {len(self.data):,} transactions)")
                    
                    # Most fraudulent transaction type
                    if 'type' in self.data.columns:
                        type_fraud_rates = self.data.groupby('type')['isFraud'].mean() * 100
                        most_fraudulent_type = type_fraud_rates.idxmax()
                        highest_fraud_rate = type_fraud_rates.max()
                        insights.append(f"⚠️ Highest risk transaction type: **{most_fraudulent_type}** ({highest_fraud_rate:.2f}% fraud rate)")
                    
                    # Amount insight
                    if 'amount' in self.data.columns:
                        fraud_median_amount = self.data[self.data['isFraud'] == 1]['amount'].median()
                        legit_median_amount = self.data[self.data['isFraud'] == 0]['amount'].median()
                        insights.append(f"�� Median fraud amount: **${fraud_median_amount:,.2f}** vs legitimate: **${legit_median_amount:,.2f}**")
                    
                    for insight in insights:
                        st.markdown(f"- {insight}")
                        
                    # Add fraud detection tips
                    st.info("""
                    �� **Key Fraud Indicators Observed:**
                    - Balance inconsistencies (amount doesn't match balance change)
                    - Zero balance patterns in high-value transactions
                    - Specific transaction types with elevated fraud rates
                    - Unusual temporal patterns in fraud occurrence
                    """)
        
        # �� COMPREHENSIVE FRAUD INSIGHTS SECTION
        with st.container():
            st.header("�� Advanced Fraud Detection Insights")
            st.write("Deep analysis and actionable recommendations for fraud detection:")
            
            try:
                # Generate comprehensive insights
                insights = self.generate_fraud_insights(self.data)
                
                # Display insights in organized tabs
                insight_tabs = st.tabs(["�� Key Findings", "⚠️ Risk Analysis", "�� Recommendations"])
                
                with insight_tabs[0]:
                    st.subheader("Key Fraud Detection Findings")
                    
                    # Overview metrics in columns
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric(
                            "Total Transactions",
                            f"{insights['overview']['total_transactions']:,}"
                        )
                    with col2:
                        st.metric(
                            "Fraud Transactions",
                            f"{insights['overview']['fraud_transactions']:,}"
                        )
                    with col3:
                        fraud_rate = insights['overview']['fraud_rate']
                        delta_label = "⚠️ High" if fraud_rate > 1.0 else "✅ Normal"
                        st.metric(
                            "Fraud Rate",
                            f"{fraud_rate:.3f}%",
                            delta=delta_label
                        )
                    with col4:
                        st.metric(
                            "Legitimate Transactions",
                            f"{insights['overview']['legitimate_transactions']:,}"
                        )
                    
                    # Transaction type insights
                    if 'transaction_types' in insights['patterns']:
                        st.subheader("Transaction Type Risk Analysis")
                        
                        # Create DataFrame for transaction types
                        type_data = []
                        for t_type, stats in insights['patterns']['transaction_types'].items():
                            type_data.append({
                                'Transaction Type': t_type,
                                'Total Count': f"{stats['total']:,}",
                                'Fraud Count': f"{stats['fraud_count']:,}",
                                'Fraud Rate (%)': f"{stats['fraud_rate']:.4f}%"
                            })
                        
                        type_df = pd.DataFrame(type_data)
                        st.dataframe(type_df, use_container_width=True)
                        
                        # Highlight highest risk
                        st.info(
                            f"�� **Highest Risk Transaction Type**: {insights['patterns']['highest_risk_type']} "
                            f"(Fraud Rate: {insights['patterns']['highest_risk_rate']:.4f}%)"
                        )
                    
                    # Amount analysis insights
                    if 'amount_analysis' in insights['patterns']:
                        st.subheader("Transaction Amount Patterns")
                        amount_analysis = insights['patterns']['amount_analysis']
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.write("**Fraudulent Transactions**")
                            st.write(f"• Median Amount: ${amount_analysis['fraud_median']:,.2f}")
                            st.write(f"• Average Amount: ${amount_analysis['fraud_mean']:,.2f}")
                            st.write(f"• Maximum Amount: ${amount_analysis['fraud_max']:,.2f}")
                        
                        with col2:
                            st.write("**Legitimate Transactions**")
                            st.write(f"• Median Amount: ${amount_analysis['legit_median']:,.2f}")
                            st.write(f"• Average Amount: ${amount_analysis['legit_mean']:,.2f}")
                            
                            # Calculate ratio
                            if amount_analysis['legit_median'] > 0:
                                fraud_legit_ratio = amount_analysis['fraud_median'] / amount_analysis['legit_median']
                                st.write(f"• **Fraud/Legit Ratio**: {fraud_legit_ratio:.2f}x")
                
                with insight_tabs[1]:
                    st.subheader("Risk Factor Analysis")
                    
                    if insights['risks']['factors']:
                        for risk in insights['risks']['factors']:
                            severity_color = "��" if risk['severity'] == 'High' else "��"
                            st.warning(
                                f"{severity_color} **{risk['factor']}** (Severity: {risk['severity']})\n\n"
                                f"Fraud Rate: {risk['fraud_rate']:.2f}%"
                            )
                    else:
                        st.success("✅ No major risk factors detected in the current analysis")
                    
                    # Additional risk metrics
                    st.subheader("Risk Assessment Summary")
                    
                    # Risk level assessment
                    fraud_rate = insights['overview']['fraud_rate']
                    if fraud_rate > 2.0:
                        risk_level = "�� Very High"
                        risk_color = "red"
                    elif fraud_rate > 1.0:
                        risk_level = "�� High"
                        risk_color = "orange"
                    elif fraud_rate > 0.5:
                        risk_level = "�� Medium"
                        risk_color = "yellow"
                    else:
                        risk_level = "�� Low"
                        risk_color = "green"
                    
                    st.metric("Overall Risk Level", risk_level)
                    
                    # Class imbalance warning
                    if fraud_rate < 0.1:
                        st.warning(
                            f"⚖️ **Severe Class Imbalance Detected**\n\n"
                            f"Fraud rate is only {fraud_rate:.3f}%. This may require:\n"
                            f"• Advanced sampling techniques (SMOTE, ADASYN)\n"
                            f"• Cost-sensitive learning algorithms\n"
                            f"• Ensemble methods with balanced sampling"
                        )
                
                with insight_tabs[2]:
                    st.subheader("Fraud Detection Recommendations")
                    
                    for i, recommendation in enumerate(insights['recommendations'], 1):
                        st.write(f"{i}. {recommendation}")
                    
                    # Additional technical recommendations
                    st.subheader("Technical Implementation Suggestions")
                    
                    st.info(
                        "**Feature Engineering Ideas:**\n"
                        "• Transaction velocity (transactions per hour/day)\n"
                        "• Balance ratios and balance change patterns\n"
                        "• Time-based features (hour of day, day of week)\n"
                        "• Network analysis features (sender/receiver patterns)\n"
                        "• Statistical aggregations (rolling averages, std dev)"
                    )
                    
                    st.info(
                        "**Model Selection Guidance:**\n"
                        "• Use ensemble methods (Random Forest, XGBoost, LightGBM)\n"
                        "• Consider anomaly detection algorithms (Isolation Forest)\n"
                        "• Apply proper cross-validation with stratification\n"
                        "• Use appropriate evaluation metrics (Precision, Recall, F1, AUC-ROC)\n"
                        "• Implement threshold optimization for business requirements"
                    )
                    
                    st.success(
                        "�� **Pro Tip**: Focus on minimizing false negatives (missing frauds) "
                        "while managing false positives to avoid blocking legitimate transactions."
                    )
            
            except Exception as e:
                st.error(f"Error generating fraud insights: {str(e)}")
                st.info("Basic insights generation failed. Please check your data format.")
        
        st.success("✅ Data exploration completed! The comprehensive analysis above provides deep insights into fraud patterns and actionable recommendations.")
    
    
    def preprocessing_page(self):
        """Display data preprocessing page."""
        st.title("�� Data Preprocessing")
        
        # Check if data is loaded in session state
        if not st.session_state.get('data_loaded', False) or self.data is None:
            st.warning("Please load data first in the Data Explorer.")
            return
        
        st.subheader("⚙️ Preprocessing Options")
        
        # Initialize preprocessor
        if self.preprocessor is None:
            self.preprocessor = DataPreprocessor()
        
        col1, col2 = st.columns(2)
        
        with col1:
            handle_missing = st.checkbox("Handle Missing Values", value=True)
            encode_categorical = st.checkbox("Encode Categorical Features", value=True)
            remove_outliers = st.checkbox("Remove Outliers", value=False)
        
        with col2:
            if remove_outliers:
                outlier_method = st.selectbox("Outlier Detection Method", ['iqr', 'zscore'])
                outlier_threshold = st.slider("Outlier Threshold", 1.0, 3.0, 1.5, 0.1)
            scale_features = st.checkbox("Scale Features", value=True)
        
        if st.button("Run Preprocessing"):
            with st.spinner("Preprocessing data..."):
                try:
                    processed_data = self.data.copy()
                    
                    # Handle missing values
                    if handle_missing:
                        processed_data = self.preprocessor.handle_missing_values(processed_data)
                        st.success("✅ Missing values handled")
                    
                    # Encode categorical features
                    if encode_categorical:
                        processed_data = self.preprocessor.encode_categorical_features(processed_data)
                        st.success("✅ Categorical features encoded")
                    
                    # Remove outliers
                    if remove_outliers:
                        processed_data = self.preprocessor.remove_outliers(
                            processed_data, outlier_method, outlier_threshold
                        )
                        st.success("✅ Outliers removed")
                    
                    # Store processed data
                    st.session_state['processed_data'] = processed_data
                    
                    st.success("�� Preprocessing completed successfully!")
                    
                    # Show before/after comparison
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write("**Original Data:**")
                        st.write(f"Shape: {self.data.shape}")
                    with col2:
                        st.write("**Processed Data:**")
                        st.write(f"Shape: {processed_data.shape}")
                    
                except Exception as e:
                    st.error(f"Error during preprocessing: {str(e)}")
        
        # Display processed data if available
        if 'processed_data' in st.session_state:
            st.subheader("�� Processed Data Sample")
            st.dataframe(st.session_state['processed_data'].head(), width="stretch")
    
    def feature_engineering_page(self):
        """Display feature engineering page."""
        st.title("⚙️ Feature Engineering")
        
        # Check if data is loaded in session state
        if not st.session_state.get('data_loaded', False) or self.data is None:
            st.warning("Please load data first in the Data Explorer.")
            return
        
        # Initialize feature engineer
        if self.feature_engineer is None:
            self.feature_engineer = FeatureEngineer()
        
        st.subheader("��️ Feature Engineering Options")
        
        col1, col2 = st.columns(2)
        
        with col1:
            time_features = st.checkbox("Create Time Features", value=True)
            amount_features = st.checkbox("Create Amount Features", value=True)
            balance_features = st.checkbox("Create Balance Features", value=True)
        
        with col2:
            transaction_features = st.checkbox("Create Transaction Type Features", value=True)
            fraud_indicators = st.checkbox("Create Fraud Indicators", value=True)
        
        if st.button("Engineer Features"):
            with st.spinner("Engineering features..."):
                try:
                    # Use processed data if available, otherwise use original data
                    input_data = st.session_state.get('processed_data', self.data)
                    engineered_data = input_data.copy()
                    
                    if time_features:
                        engineered_data = self.feature_engineer.create_time_features(engineered_data)
                        st.success("✅ Time features created")
                    
                    if amount_features:
                        engineered_data = self.feature_engineer.create_amount_features(engineered_data)
                        st.success("✅ Amount features created")
                    
                    if balance_features:
                        engineered_data = self.feature_engineer.create_balance_features(engineered_data)
                        st.success("✅ Balance features created")
                    
                    if transaction_features:
                        engineered_data = self.feature_engineer.create_transaction_type_features(engineered_data)
                        st.success("✅ Transaction type features created")
                    
                    if fraud_indicators:
                        engineered_data = self.feature_engineer.create_fraud_indicators(engineered_data)
                        st.success("✅ Fraud indicator features created")
                    
                    # Store engineered data
                    st.session_state['engineered_data'] = engineered_data
                    
                    st.success("�� Feature engineering completed successfully!")
                    
                    # Show feature count comparison
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write("**Original Features:**")
                        st.write(f"Count: {input_data.shape[1]}")
                    with col2:
                        st.write("**Engineered Features:**")
                        st.write(f"Count: {engineered_data.shape[1]}")
                        st.write(f"New features: {engineered_data.shape[1] - input_data.shape[1]}")
                    
                except Exception as e:
                    st.error(f"Error during feature engineering: {str(e)}")
        
        # Display new features
        if 'engineered_data' in st.session_state:
            st.subheader("�� New Features")
            input_data = st.session_state.get('processed_data', self.data)
            new_features = [col for col in st.session_state['engineered_data'].columns 
                          if col not in input_data.columns]
            
            if new_features:
                st.write("**Newly created features:**")
                for i, feature in enumerate(new_features, 1):
                    st.write(f"{i}. {feature}")
            
            st.subheader("�� Engineered Data Sample")
            st.dataframe(st.session_state['engineered_data'].head(), width="stretch")
    
    def model_training_page(self):
        """Display model training page."""
        st.title("�� Model Training")
        
        if 'engineered_data' not in st.session_state:
            st.warning("Please complete data preprocessing and feature engineering first.")
            return
        
        # Initialize model trainer
        if self.model_trainer is None:
            self.model_trainer = FraudDetectionModels(random_state=42)
        
        st.subheader("�� Training Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            target_column = st.selectbox("Target Column", ['isFraud'], index=0)
            test_size = st.slider("Test Set Size", 0.1, 0.4, 0.2, 0.05)
            cv_folds = st.slider("Cross-Validation Folds", 3, 10, 5)
        
        with col2:
            resample_method = st.selectbox("Class Imbalance Handling", 
                                         ['smote', 'undersample', 'none'])
            # Smart model recommendations based on dataset size
            if 'engineered_data' in st.session_state:
                dataset_size = len(st.session_state['engineered_data'])
                
                if dataset_size < 50000:
                    recommended_models = ['logistic_regression', 'random_forest', 'gradient_boosting', 'svm']
                    performance_note = "✅ Small dataset - all models will be fast"
                elif dataset_size < 200000:
                    recommended_models = ['logistic_regression', 'random_forest', 'gradient_boosting_fast', 'sgd_classifier']
                    performance_note = "⚡ Medium dataset - using optimized models"
                else:
                    recommended_models = ['logistic_regression', 'sgd_classifier', 'gradient_boosting_fast', 'svm_fast']
                    performance_note = f"�� Large dataset ({dataset_size:,} rows) - using fast models only"
                
                st.info(performance_note)
            else:
                recommended_models = ['logistic_regression', 'random_forest', 'gradient_boosting_fast', 'sgd_classifier']
                dataset_size = 100000  # Default assumption
            
            # Available models (including fast alternatives)
            available_models = ['logistic_regression', 'random_forest', 'gradient_boosting', 'gradient_boosting_fast',
                              'svm', 'svm_fast', 'sgd_classifier', 'naive_bayes', 'neural_network']
            
            # Add XGBoost/LightGBM if available
            try:
                import xgboost
                available_models.append('xgboost')
            except ImportError:
                pass
                
            try:
                import lightgbm
                available_models.append('lightgbm')
            except ImportError:
                pass
            
            models_to_train = st.multiselect(
                f"Models to Train (Dataset: {dataset_size:,} rows)",
                available_models,
                default=recommended_models,
                help="�� Fast models recommended for large datasets. Gradient Boosting optimized for your data size."
            )
            
            # Training timeout settings with intelligent defaults
            st.write("**Performance Settings:**")
            if dataset_size > 200000:
                default_timeout = 4  # 30 minutes for large datasets
                timeout_help = "Large dataset detected - longer timeout recommended for Gradient Boosting"
            else:
                default_timeout = 1  # 10 minutes for smaller datasets
                timeout_help = "Gradient Boosting optimized for your dataset size"
                
            max_training_time = st.selectbox(
                "Max training time per model:",
                [5, 10, 15, 20, 30],
                index=default_timeout,
                help=timeout_help
            )
            
            # Show performance expectations
            if 'gradient_boosting' in models_to_train and dataset_size > 200000:
                st.warning("⚠️ Standard Gradient Boosting may be slow on 200K+ rows. Consider 'gradient_boosting_fast' instead.")
            if 'gradient_boosting_fast' in models_to_train:
                st.success("✅ Fast Gradient Boosting selected - optimized for large datasets!")
        
        if st.button("Train Models"):
            if not models_to_train:
                st.error("Please select at least one model to train.")
                return
            
            with st.spinner("Training models... This may take a few minutes."):
                try:
                    data = st.session_state['engineered_data']
                    
                    # Create preprocessor instance for data splitting
                    temp_preprocessor = DataPreprocessor()
                    
                    # Prepare data
                    X_train, X_test, y_train, y_test = temp_preprocessor.prepare_data(
                        data, target_column, test_size, random_state=42
                    )
                    
                    # Pre-training validation for class imbalance
                    fraud_count = y_train.sum()
                    fraud_rate = y_train.mean()
                    
                    st.info(f"�� **Class Distribution Analysis:**")
                    st.write(f"- Total training samples: {len(y_train):,}")
                    st.write(f"- Fraud cases: {fraud_count:,}")
                    st.write(f"- Fraud rate: {fraud_rate:.6f} ({fraud_rate*100:.4f}%)")
                    
                    # Warning for extremely imbalanced data
                    if fraud_rate < 0.001:
                        st.warning("⚠️ **Extremely imbalanced dataset detected!**")
                        st.write("- This dataset has very few fraud cases")
                        st.write("- SMOTE resampling will be automatically applied")
                        st.write("- Cross-validation folds may be reduced for stability")
                        resample_method = 'smote'  # Force resampling for very imbalanced data
                    
                    # Clean data: handle infinite values and very large numbers
                    def clean_data_for_training(X):
                        """Clean data to remove infinite values and very large numbers."""
                        X_clean = X.copy()
                        
                        # Replace infinite values with NaN
                        X_clean = X_clean.replace([np.inf, -np.inf], np.nan)
                        
                        # Cap very large values
                        for col in X_clean.select_dtypes(include=[np.number]).columns:
                            # Cap at 99.9th percentile to handle extreme outliers
                            upper_cap = X_clean[col].quantile(0.999)
                            lower_cap = X_clean[col].quantile(0.001)
                            X_clean[col] = X_clean[col].clip(lower=lower_cap, upper=upper_cap)
                        
                        # Fill any remaining NaN values with median
                        X_clean = X_clean.fillna(X_clean.median())
                        
                        return X_clean
                    
                    # Apply cleaning to training and test sets
                    X_train_clean = clean_data_for_training(X_train)
                    X_test_clean = clean_data_for_training(X_test)
                    
                    # Validate cleaned data
                    def validate_data(X, name):
                        """Validate data for training."""
                        issues = []
                        
                        # Check for infinite values
                        if np.isinf(X).any().any():
                            issues.append(f"Infinite values found in {name}")
                        
                        # Check for NaN values
                        if X.isnull().any().any():
                            issues.append(f"NaN values found in {name}")
                        
                        # Check for very large values
                        if (np.abs(X.select_dtypes(include=[np.number])) > 1e15).any().any():
                            issues.append(f"Very large values found in {name}")
                        
                        return issues
                    
                    # Validate both sets
                    train_issues = validate_data(X_train_clean, "training data")
                    test_issues = validate_data(X_test_clean, "test data")
                    
                    if train_issues or test_issues:
                        st.warning("Data validation issues found:")
                        for issue in train_issues + test_issues:
                            st.write(f"- {issue}")
                        st.write("Attempting additional cleaning...")
                        
                        # Additional aggressive cleaning
                        X_train_clean = X_train_clean.fillna(0)
                        X_test_clean = X_test_clean.fillna(0)
                        X_train_clean = X_train_clean.replace([np.inf, -np.inf], 0)
                        X_test_clean = X_test_clean.replace([np.inf, -np.inf], 0)
                    
                    st.info(f"✅ Data cleaned and validated. Training shape: {X_train_clean.shape}, Test shape: {X_test_clean.shape}")
                    
                    # Train models with timeout and smart SVM handling
                    st.write("�� **Starting model training with optimized performance...**")
                    
                    # Handle class imbalance first
                    if resample_method != 'none':
                        X_train_resampled, y_train_resampled = self.model_trainer.handle_class_imbalance(
                            pd.DataFrame(X_train_clean), pd.Series(y_train), resample_method
                        )
                        st.success(f"✅ Class imbalance handled using {resample_method}")
                    else:
                        X_train_resampled, y_train_resampled = pd.DataFrame(X_train_clean), pd.Series(y_train)
                    
                    # Get optimized models based on dataset size
                    dataset_size = len(X_train_resampled)
                    
                    if dataset_size > 100000:
                        # Use fast models for large datasets
                        base_models = self.model_trainer.get_fast_models_for_large_data(dataset_size)
                        st.info(f"�� Using optimized models for large dataset ({dataset_size:,} rows)")
                    else:
                        # Use standard models for smaller datasets
                        base_models = self.model_trainer.get_base_models()
                        st.info(f"✅ Using standard models for dataset ({dataset_size:,} rows)")
                    
                    results = {}
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    for i, model_name in enumerate(models_to_train):
                        if model_name in base_models:
                            # Special handling and time estimates
                            if model_name in ['gradient_boosting'] and dataset_size > 200000:
                                status_text.warning(f"⚠️ Training {model_name} on large dataset ({dataset_size:,} samples). This may take {max_training_time}+ minutes...")
                            elif model_name in ['gradient_boosting_fast']:
                                status_text.info(f"⚡ Training {model_name} (optimized for large data)... ({i+1}/{len(models_to_train)})")
                            elif model_name == 'svm' and dataset_size > 50000:
                                status_text.warning(f"⚠️ Training {model_name} on large dataset ({dataset_size:,} samples). This may take {max_training_time}+ minutes...")
                            else:
                                status_text.info(f"�� Training {model_name}... ({i+1}/{len(models_to_train)})")
                            
                            # Use timeout method for training
                            model_results = self.model_trainer.train_single_model_with_timeout(
                                model_name, 
                                base_models[model_name], 
                                X_train_resampled, 
                                y_train_resampled, 
                                cv_folds,
                                max_training_time
                            )
                            
                            results[model_name] = model_results
                            
                            # Show completion status
                            if 'error' in model_results:
                                status_text.error(f"❌ {model_name} failed: {model_results.get('error', 'Unknown error')}")
                            elif 'fallback' in model_name or model_results.get('cv_mean_auc', 0) > 0:
                                status_text.success(f"✅ {model_name} completed (AUC: {model_results.get('cv_mean_auc', 0):.3f})")
                        
                        progress_bar.progress((i + 1) / len(models_to_train))
                    
                    status_text.success("�� All models completed!")
                    
                    # Store results and data splits (use cleaned data)
                    st.session_state['training_results'] = results
                    st.session_state['data_splits'] = {
                        'X_train': X_train_clean, 'X_test': X_test_clean,
                        'y_train': y_train, 'y_test': y_test
                    }
                    st.session_state['trained_models'] = self.model_trainer.models
                    # Store feature names for prediction alignment
                    st.session_state['training_feature_names'] = list(X_train_resampled.columns)
                    
                    st.success("�� Model training completed!")
                    
                except Exception as e:
                    st.error(f"Error during training: {str(e)}")
                    
                    # Provide diagnostic information
                    st.write("**Diagnostic Information:**")
                    try:
                        data = st.session_state['engineered_data']
                        st.write(f"- Data shape: {data.shape}")
                        st.write(f"- Data types: {data.dtypes.value_counts().to_dict()}")
                        
                        # Check for problematic values
                        numeric_cols = data.select_dtypes(include=[np.number]).columns
                        inf_cols = []
                        large_cols = []
                        
                        for col in numeric_cols:
                            if np.isinf(data[col]).any():
                                inf_cols.append(col)
                            if (np.abs(data[col]) > 1e10).any():
                                large_cols.append(col)
                        
                        if inf_cols:
                            st.write(f"- Columns with infinite values: {inf_cols}")
                        if large_cols:
                            st.write(f"- Columns with very large values: {large_cols}")
                            
                    except Exception as diag_e:
                        st.write(f"Could not generate diagnostics: {str(diag_e)}")
                    
                    st.write("**Troubleshooting:**")
                    st.write("- Try using a smaller sample of data first")
                    st.write("- Check the Data Explorer for any unusual values")
                    st.write("- Consider different preprocessing options")
        
        # Display training results
        if 'training_results' in st.session_state:
            st.subheader("�� Training Results")
            
            results = st.session_state['training_results']
            
            # Separate successful results from errors
            successful_results = {}
            failed_results = {}
            
            for model_name, result in results.items():
                if 'cv_mean_auc' in result:
                    successful_results[model_name] = result
                else:
                    failed_results[model_name] = result
            
            # Display successful results
            if successful_results:
                results_df = pd.DataFrame(successful_results).T
                
                # Only sort if we have the AUC column
                if 'cv_mean_auc' in results_df.columns:
                    results_df = results_df.sort_values('cv_mean_auc', ascending=False)
                
                st.dataframe(results_df, width="stretch")
                
                # Plot model comparison for successful models
                if len(successful_results) > 1 and 'cv_mean_auc' in results_df.columns:
                    fig = px.bar(
                        x=results_df.index,
                        y=results_df['cv_mean_auc'],
                        error_y=results_df.get('cv_std_auc', 0),
                        title="Model Performance Comparison (Cross-Validation AUC)",
                        labels={'x': 'Model', 'y': 'CV AUC Score'}
                    )
                    st.plotly_chart(fig, width="stretch")
            
            # Display failed results
            if failed_results:
                st.subheader("⚠️ Training Issues")
                for model_name, result in failed_results.items():
                    with st.expander(f"❌ {model_name}"):
                        if 'error' in result:
                            st.error(f"Error: {result['error']}")
                        if 'note' in result:
                            st.info(f"Note: {result['note']}")
            
            # Summary
            total_models = len(results)
            successful_count = len(successful_results)
            st.write(f"**Summary:** {successful_count}/{total_models} models trained successfully")
    
    def evaluation_page(self):
        """Display model evaluation page."""
        st.title("�� Model Evaluation")
        
        if 'trained_models' not in st.session_state:
            st.warning("Please train models first.")
            return
        
        # Initialize evaluator
        if self.evaluator is None:
            self.evaluator = ModelEvaluator()
        
        st.subheader("�� Model Selection")
        
        model_names = list(st.session_state['trained_models'].keys())
        selected_model = st.selectbox("Select Model for Evaluation", model_names)
        
        if st.button("Evaluate Model"):
            with st.spinner("Evaluating model..."):
                try:
                    # Get data splits and model
                    data_splits = st.session_state['data_splits']
                    X_test = data_splits['X_test']
                    y_test = data_splits['y_test']
                    model = st.session_state['trained_models'][selected_model]
                    
                    # Make predictions
                    y_pred = model.predict(X_test)
                    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
                    
                    # Generate evaluation report
                    report = self.evaluator.generate_evaluation_report(
                        y_test.values, y_pred, y_prob, model_name=selected_model
                    )
                    
                    st.session_state['evaluation_report'] = report
                    st.session_state['predictions'] = {
                        'y_test': y_test.values, 'y_pred': y_pred, 'y_prob': y_prob
                    }
                    
                    st.success("✅ Model evaluation completed!")
                    
                except Exception as e:
                    st.error(f"Error during evaluation: {str(e)}")
        
        # Display evaluation results
        if 'evaluation_report' in st.session_state:
            report = st.session_state['evaluation_report']
            
            st.subheader("�� Performance Metrics")
            
            # Basic metrics
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Classification Metrics:**")
                basic_metrics = report['basic_metrics']
                for metric, value in basic_metrics.items():
                    st.metric(metric.replace('_', ' ').title(), f"{value:.4f}")
            
            with col2:
                st.write("**Business Metrics:**")
                business_metrics = report['business_metrics']
                for metric, value in business_metrics.items():
                    if isinstance(value, (int, float)):
                        st.metric(metric.replace('_', ' ').title(), f"{value:.4f}")
            
            # Visualizations
            if 'predictions' in st.session_state:
                pred_data = st.session_state['predictions']
                
                st.subheader("�� Performance Visualizations")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # ROC Curve
                    if pred_data['y_prob'] is not None:
                        fig_roc = self.evaluator.plot_roc_curve(
                            pred_data['y_test'], pred_data['y_prob'], selected_model
                        )
                        st.pyplot(fig_roc)
                
                with col2:
                    # Confusion Matrix
                    fig_cm = self.evaluator.plot_confusion_matrix(
                        pred_data['y_test'], pred_data['y_pred']
                    )
                    st.pyplot(fig_cm)
    
    def prediction_page(self):
        """Display prediction page for new transactions."""
        st.title("�� Transaction Prediction")
        
        if 'trained_models' not in st.session_state:
            st.warning("Please train models first.")
            return
        
        st.subheader("�� Enter Transaction Details")
        
        # Model selection
        model_names = list(st.session_state['trained_models'].keys())
        selected_model = st.selectbox("Select Model", model_names)
        
        col1, col2 = st.columns(2)
        
        with col1:
            step = st.number_input("Step (Hour)", min_value=1, max_value=8760, value=100)
            transaction_type = st.selectbox("Transaction Type", 
                                          ['PAYMENT', 'TRANSFER', 'CASH_OUT', 'DEBIT', 'CASH_IN'])
            amount = st.number_input("Amount", min_value=0.0, value=1000.0, step=0.01)
            old_balance_orig = st.number_input("Origin Old Balance", min_value=0.0, value=5000.0)
            new_balance_orig = st.number_input("Origin New Balance", min_value=0.0, value=4000.0)
        
        with col2:
            old_balance_dest = st.number_input("Destination Old Balance", min_value=0.0, value=0.0)
            new_balance_dest = st.number_input("Destination New Balance", min_value=0.0, value=1000.0)
        
        if st.button("Predict Fraud Risk"):
            try:
                # Create transaction dataframe
                transaction_data = pd.DataFrame({
                    'step': [step],
                    'type': [transaction_type],
                    'amount': [amount],
                    'oldbalanceOrg': [old_balance_orig],
                    'newbalanceOrig': [new_balance_orig],
                    'oldbalanceDest': [old_balance_dest],
                    'newbalanceDest': [new_balance_dest],
                    'nameOrig': ['C_TEST'],
                    'nameDest': ['M_TEST']
                })
                
                # Apply same preprocessing and feature engineering pipeline as training
                if self.preprocessor is None:
                    self.preprocessor = DataPreprocessor()
                if self.feature_engineer is None:
                    self.feature_engineer = FeatureEngineer()
                
                # Step 1: Preprocess (encode categorical features)
                processed_transaction = self.preprocessor.encode_categorical_features(transaction_data)
                
                # Step 2: Engineer features (same as training)
                engineered_transaction = self.feature_engineer.engineer_features(processed_transaction)
                
                # Step 3: Get training feature names for alignment
                training_features = None
                
                if 'training_feature_names' in st.session_state:
                    # Use exact feature names from training
                    training_features = st.session_state['training_feature_names']
                elif 'engineered_data' in st.session_state:
                    # Fallback: Get the feature names used during training (excluding target)
                    training_features = [col for col in st.session_state['engineered_data'].columns if col != 'isFraud']
                
                # Show feature engineering results
                with st.expander("�� Feature Engineering Details", expanded=False):
                    st.write(f"**Original features:** {list(transaction_data.columns)}")
                    st.write(f"**After preprocessing:** {list(processed_transaction.columns)}")
                    st.write(f"**After feature engineering:** {list(engineered_transaction.columns)}")
                    if training_features:
                        st.write(f"**Training features expected:** {len(training_features)} features")
                
                # Align prediction features with training features
                if training_features:
                    aligned_features = self.align_prediction_features(engineered_transaction, training_features)
                    
                    # Check feature alignment
                    matched_features = [col for col in training_features if col in engineered_transaction.columns]
                    missing_features = [col for col in training_features if col not in engineered_transaction.columns]
                    
                    st.info(f"✅ Features aligned: {len(matched_features)}/{len(training_features)} training features matched")
                    
                    if missing_features and len(missing_features) <= 10:
                        with st.expander(f"⚠️ Missing Features ({len(missing_features)})", expanded=False):
                            for feat in missing_features[:10]:
                                st.write(f"- {feat} (filled with default value)")
                    elif missing_features:
                        st.warning(f"⚠️ {len(missing_features)} features filled with defaults (expand to see details)")
                else:
                    # Fallback: use available features
                    st.warning("⚠️ Training feature names not available. Using available features.")
                    aligned_features = engineered_transaction
                
                # Step 4: Get model and make prediction
                model = st.session_state['trained_models'][selected_model]
                
                # Make prediction with properly aligned features
                prediction = model.predict(aligned_features)[0]
                probability = model.predict_proba(aligned_features)[0] if hasattr(model, 'predict_proba') else None
                
                # Display results
                st.subheader("�� Prediction Results")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if prediction == 1:
                        st.error("�� HIGH FRAUD RISK")
                        st.write("This transaction shows characteristics of potential fraud.")
                    else:
                        st.success("✅ LOW FRAUD RISK")
                        st.write("This transaction appears to be legitimate.")
                
                with col2:
                    if probability is not None:
                        fraud_prob = probability[1] * 100
                        st.metric("Fraud Probability", f"{fraud_prob:.2f}%")
                        
                        # Risk gauge
                        fig_gauge = go.Figure(go.Indicator(
                            mode = "gauge+number+delta",
                            value = fraud_prob,
                            domain = {'x': [0, 1], 'y': [0, 1]},
                            title = {'text': "Fraud Risk %"},
                            gauge = {
                                'axis': {'range': [None, 100]},
                                'bar': {'color': "darkblue"},
                                'steps': [
                                    {'range': [0, 25], 'color': "lightgray"},
                                    {'range': [25, 50], 'color': "yellow"},
                                    {'range': [50, 75], 'color': "orange"},
                                    {'range': [75, 100], 'color': "red"}
                                ],
                                'threshold': {
                                    'line': {'color': "red", 'width': 4},
                                    'thickness': 0.75,
                                    'value': 90
                                }
                            }
                        ))
                        st.plotly_chart(fig_gauge, width="stretch")
                
                # Risk factors
                st.subheader("�� Risk Factors Analysis")
                risk_factors = []
                
                if transaction_type in ['TRANSFER', 'CASH_OUT']:
                    risk_factors.append("High-risk transaction type")
                if amount > 10000:
                    risk_factors.append("High transaction amount")
                if old_balance_orig == 0 and new_balance_orig == 0:
                    risk_factors.append("Suspicious balance pattern")
                
                if risk_factors:
                    for factor in risk_factors:
                        st.warning(f"⚠️ {factor}")
                else:
                    st.info("ℹ️ No major risk factors detected")
                
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")
    
    def run(self):
        """Run the Streamlit application."""
        # Sidebar navigation
        page = self.sidebar_navigation()
        
        # Add data loading info in sidebar
        st.sidebar.markdown("---")
        st.sidebar.subheader("�� Data Status")
        
        # Large dataset help
        with st.sidebar.expander("�� Large Dataset Help"):
            st.write("**Can't upload 470MB file?**")
            st.write("• Use 'Local File Path' tab")
            st.write("• Place file in data/raw/ folder")
            st.write("• Start with sample data")
            st.write("• See LARGE_DATA_GUIDE.md")
        if st.session_state.get('data_loaded', False) and self.data is not None:
            st.sidebar.success(f"Data loaded: {self.data.shape[0]} rows")
        else:
            st.sidebar.info("No data loaded")
        
        if 'processed_data' in st.session_state:
            st.sidebar.success("Data preprocessed ✅")
        
        if 'engineered_data' in st.session_state:
            st.sidebar.success("Features engineered ✅")
        
        if 'trained_models' in st.session_state:
            st.sidebar.success("Models trained ✅")
        
        # Page routing
        if page == "home":
            self.home_page()
        elif page == "data_explorer":
            self.data_explorer_page()
        elif page == "preprocessing":
            self.preprocessing_page()
        elif page == "feature_engineering":
            self.feature_engineering_page()
        elif page == "model_training":
            self.model_training_page()
        elif page == "evaluation":
            self.evaluation_page()
        elif page == "prediction":
            self.prediction_page()


def main():
    """Main function to run the Streamlit app."""
    app = FraudDetectionApp()
    app.run()


if __name__ == "__main__":
    main()