# Building the interactive Streamlit dashboard application
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import json

# Setting up the Streamlit page configuration with a wide layout and title
st.set_page_config(
    page_title="Demand Intelligence & Forecasting Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Customizing the dashboard style using CSS for a premium look
st.markdown("""
<style>
    .reportview-container {
        background: #f8f9fa;
    }
    .main-header {
        font-size: 2.2rem;
        color: #1f3a60;
        font-weight: 800;
        margin-bottom: 0.5rem;
        text-align: left;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #5a6e85;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: white;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border-left: 5px solid #2f6cf6;
        margin-bottom: 1rem;
    }
    .metric-title {
        font-size: 0.9rem;
        color: #7a8c9e;
        text-transform: uppercase;
        font-weight: 600;
    }
    .metric-value {
        font-size: 1.8rem;
        color: #1f3a60;
        font-weight: 700;
        margin-top: 0.2rem;
    }
</style>
""", unsafe_allow_html=True)

# Loading the main Superstore Sales dataset
@st.cache_data
def load_raw_data():
    # Reading the train.csv file and parsing the order dates
    df = pd.read_csv('train.csv')
    df['Order Date'] = pd.to_datetime(df['Order Date'], format='%d/%m/%Y')
    df['Year'] = df['Order Date'].dt.year
    df['Month'] = df['Order Date'].dt.month
    df['Week_Number'] = df['Order Date'].dt.isocalendar().week
    return df

# Loading the precomputed modeling results and forecasts
@st.cache_data
def load_precomputed_data():
    # Reading the JSON file containing precomputed metrics and predictions
    try:
        with open('dashboard_data.json', 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return None

# Initializing the data loading process
df = load_raw_data()
dashboard_data = load_precomputed_data()

# Rendering the sidebar navigation
st.sidebar.markdown("<h2 style='text-align: center; color: #1f3a60;'>Navigation</h2>", unsafe_allow_html=True)
page = st.sidebar.radio(
    "Select Dashboard Page",
    ["Sales Overview", "Forecast Explorer", "Anomaly Report", "Product Demand Segments"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
**About the System**  
This Demand Intelligence System predicts future retail demand, automatically detects sales anomalies, and clusters products into action-oriented groups.
""")

# --- PAGE 1: SALES OVERVIEW ---
if page == "Sales Overview":
    st.markdown("<h1 class='main-header'>📊 Sales Overview Dashboard</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-header'>Analyzing historical sales trends, geographic distribution, and performance by category.</p>", unsafe_allow_html=True)
    
    # Implementing interactive filters in the sidebar or columns
    st.markdown("### Interactive Filters")
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        selected_regions = st.multiselect("Filter by Region", options=list(df['Region'].unique()), default=list(df['Region'].unique()))
    with col_f2:
        selected_categories = st.multiselect("Filter by Category", options=list(df['Category'].unique()), default=list(df['Category'].unique()))
        
    # Filtering the raw data dynamically based on user selections
    df_filtered = df[(df['Region'].isin(selected_regions)) & (df['Category'].isin(selected_categories))]
    
    # Calculating KPI metrics
    total_sales_value = df_filtered['Sales'].sum()
    total_orders = df_filtered['Order ID'].nunique()
    avg_order_val = total_sales_value / total_orders if total_orders > 0 else 0
    unique_products = df_filtered['Product ID'].nunique()
    
    # Visualizing KPI cards
    col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)
    with col_kpi1:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-title'>Total Sales Revenue</div>
            <div class='metric-value'>${total_sales_value:,.2f}</div>
        </div>
        """, unsafe_allow_html=True)
    with col_kpi2:
        st.markdown(f"""
        <div class='metric-card' style='border-left-color: #2ca02c;'>
            <div class='metric-title'>Total Transactions</div>
            <div class='metric-value'>{total_orders:,}</div>
        </div>
        """, unsafe_allow_html=True)
    with col_kpi3:
        st.markdown(f"""
        <div class='metric-card' style='border-left-color: #ff7f0e;'>
            <div class='metric-title'>Avg Transaction Value</div>
            <div class='metric-value'>${avg_order_val:.2f}</div>
        </div>
        """, unsafe_allow_html=True)
    with col_kpi4:
        st.markdown(f"""
        <div class='metric-card' style='border-left-color: #d62728;'>
            <div class='metric-title'>Unique SKUs Active</div>
            <div class='metric-value'>{unique_products:,}</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("---")
    
    # Visualizing annual sales and monthly trends in two columns
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        st.subheader("Total Sales by Year")
        # Aggregating sales by Year
        annual_sales = df_filtered.groupby('Year')['Sales'].sum().reset_index()
        fig_annual = px.bar(
            annual_sales, x='Year', y='Sales',
            labels={'Sales': 'Sales Revenue ($)', 'Year': 'Year'},
            color_discrete_sequence=['#2f6cf6'],
            text_auto='.3s'
        )
        fig_annual.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_annual, width='stretch')
        
    with col_chart2:
        st.subheader("Monthly Sales Trend Line Chart")
        # Aggregating sales by Month and Year
        monthly_sales = df_filtered.resample('MS', on='Order Date')['Sales'].sum().reset_index()
        fig_monthly = px.line(
            monthly_sales, x='Order Date', y='Sales',
            labels={'Sales': 'Sales ($)', 'Order Date': 'Order Month'},
            color_discrete_sequence=['#ff7f0e']
        )
        fig_monthly.update_traces(mode='lines+markers', line=dict(width=2.5))
        fig_monthly.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_monthly, width='stretch')

# --- PAGE 2: FORECAST EXPLORER ---
elif page == "Forecast Explorer":
    st.markdown("<h1 class='main-header'>🔮 Demand Forecast Explorer</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-header'>Exploring future demand forecasts with confidence bounds and model error diagnostics.</p>", unsafe_allow_html=True)
    
    if dashboard_data is None:
        st.warning("Please make sure the Jupyter Notebook is executed to precompute the modeling results.")
    else:
        # Rendering dropdown filters for forecasting segment
        segment_type = st.selectbox("Select Segment View", ["Overall sales", "Furniture (Category)", "Technology (Category)", "Office Supplies (Category)", "West (Region)", "East (Region)"])
        
        # Rendering slider for forecast horizon
        horizon_months = st.slider("Select Forecast Horizon (Months Ahead)", min_value=1, max_value=3, value=3)
        
        # Displaying the segment forecasts based on selections
        st.markdown("### Future Forecast Projection")
        
        # Preparing monthly historical sales data for plotting
        if segment_type == "Overall sales":
            hist_monthly = df.resample('MS', on='Order Date')['Sales'].sum().reset_index()
            # Loading best overall forecast
            best_model_name = dashboard_data['best_model']
            forecast_values = dashboard_data['overall_forecast'][best_model_name][:horizon_months]
        else:
            # Loading segment monthly history
            if "Category" in segment_type:
                cat_name = segment_type.split(" ")[0]
                hist_monthly = df[df['Category'] == cat_name].resample('MS', on='Order Date')['Sales'].sum().reset_index()
            else:
                reg_name = segment_type.split(" ")[0]
                hist_monthly = df[df['Region'] == reg_name].resample('MS', on='Order Date')['Sales'].sum().reset_index()
            # Segment models defaults to precomputed segment forecast
            best_model_name = "SARIMA"
            forecast_values = dashboard_data['segment_forecasts'][segment_type][:horizon_months]
            
        forecast_dates = [pd.to_datetime(d) for d in dashboard_data['overall_forecast']['dates'][:horizon_months]]
        
        # Visualizing the forecast line chart with historical context
        fig_fc = go.Figure()
        
        # Historical sales trace
        fig_fc.add_trace(go.Scatter(
            x=hist_monthly['Order Date'].iloc[-12:], 
            y=hist_monthly['Sales'].iloc[-12:], 
            name='Historical (Last 12M)', 
            line=dict(color='#1f77b4', width=3)
        ))
        
        # Forecast trace
        fig_fc.add_trace(go.Scatter(
            x=forecast_dates, 
            y=forecast_values, 
            name=f'{best_model_name} Forecast', 
            line=dict(color='#d62728', width=3, dash='dash'),
            marker=dict(size=8, symbol='square')
        ))
        
        fig_fc.update_layout(
            title=f"3-Month Forecast Projection for {segment_type} using {best_model_name}",
            xaxis_title="Date",
            yaxis_title="Total Monthly Sales ($)",
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            legend=dict(x=0.01, y=0.99)
        )
        st.plotly_chart(fig_fc, width='stretch')
        
        # Visualizing model metrics and parameters
        st.markdown("### Model Diagnostics & Error Metrics")
        metrics = dashboard_data['metrics'][best_model_name]
        
        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            st.metric("Mean Absolute Error (MAE)", f"${metrics['MAE']:.2f}")
        with col_m2:
            st.metric("Root Mean Squared Error (RMSE)", f"${metrics['RMSE']:.2f}")
        with col_m3:
            st.metric("Mean Absolute Percentage Error (MAPE)", f"{metrics['MAPE']:.2f}%")

# --- PAGE 3: ANOMALY REPORT ---
elif page == "Anomaly Report":
    st.markdown("<h1 class='main-header'>🚨 Sales Anomaly Detection Report</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-header'>Reviewing automatically flagged weekly sales anomalies using Isolation Forest and Z-Score methods.</p>", unsafe_allow_html=True)
    
    if dashboard_data is None:
        st.warning("Please make sure the Jupyter Notebook is executed to precompute the anomaly results.")
    else:
        st.markdown("### Weekly Sales Outliers")
        
        # Preparing weekly sales and plotting anomalies
        weekly_sales = df.resample('W', on='Order Date')['Sales'].sum().reset_index()
        
        # Loading precomputed anomaly dates
        if_anomaly_dates = [pd.to_datetime(d) for d in dashboard_data['anomalies_if']['dates']]
        if_anomaly_sales = dashboard_data['anomalies_if']['sales']
        
        z_anomaly_dates = [pd.to_datetime(d) for d in dashboard_data['anomalies_z']['dates']]
        z_anomaly_sales = dashboard_data['anomalies_z']['sales']
        
        fig_anom = go.Figure()
        fig_anom.add_trace(go.Scatter(x=weekly_sales['Order Date'], y=weekly_sales['Sales'], name='Weekly Sales', line=dict(color='#1f77b4', width=1.5), opacity=0.7))
        
        # Highlighting Isolation Forest anomalies
        fig_anom.add_trace(go.Scatter(
            x=if_anomaly_dates, y=if_anomaly_sales, 
            mode='markers', 
            name='Isolation Forest Flag', 
            marker=dict(color='red', size=8, symbol='x')
        ))
        
        # Highlighting Z-Score anomalies
        fig_anom.add_trace(go.Scatter(
            x=z_anomaly_dates, y=z_anomaly_sales, 
            mode='markers', 
            name='Z-Score Flag (>2 Std Dev)', 
            marker=dict(color='purple', size=10, symbol='circle-open', line=dict(width=2))
        ))
        
        fig_anom.update_layout(
            title="Weekly Sales Trend with Anomaly Flags",
            xaxis_title="Date",
            yaxis_title="Weekly Sales Revenue ($)",
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig_anom, width='stretch')
        
        # Visualizing a table of detected anomalies
        st.markdown("### Flagged Anomaly Details")
        
        col_t1, col_t2 = st.columns(2)
        
        with col_t1:
            st.subheader("Isolation Forest Detections")
            df_if = pd.DataFrame({
                'Anomaly Week Start': dashboard_data['anomalies_if']['dates'],
                'Sales Revenue ($)': [f"${val:,.2f}" for val in dashboard_data['anomalies_if']['sales']]
            })
            st.dataframe(df_if, width='stretch')
            
        with col_t2:
            st.subheader("Z-Score Detections (>2 Std Dev)")
            df_z = pd.DataFrame({
                'Anomaly Week Start': dashboard_data['anomalies_z']['dates'],
                'Sales Revenue ($)': [f"${val:,.2f}" for val in dashboard_data['anomalies_z']['sales']]
            })
            st.dataframe(df_z, width='stretch')

# --- PAGE 4: PRODUCT DEMAND SEGMENTS ---
elif page == "Product Demand Segments":
    st.markdown("<h1 class='main-header'>🎯 Product Demand Segments</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-header'>Reviewing K-Means demand clusters based on sales volume, average order values, growth rates, and volatility.</p>", unsafe_allow_html=True)
    
    if dashboard_data is None:
        st.warning("Please make sure the Jupyter Notebook is executed to precompute the segmentation results.")
    else:
        # Preparing sub-category segment table
        df_seg = pd.DataFrame(dashboard_data['product_segments'])
        df_seg.columns = ['Sub-Category', 'Total Revenue ($)', 'Demand Group', 'Cluster ID']
        
        # Visualizing the 2D cluster distribution (simulated PCA or load coordinates from notebook)
        st.markdown("### Demand Clusters Distribution")
        
        # Loading and displaying the cluster assignment table
        st.markdown("### Cluster Assignment & Stocking Strategies")
        
        # Rendering table with color-coded demand groups
        st.dataframe(
            df_seg[['Sub-Category', 'Total Revenue ($)', 'Demand Group']].sort_values(by='Total Revenue ($)', ascending=False),
            width='stretch',
            column_config={
                'Total Revenue ($)': st.column_config.NumberColumn(format="$%.2f")
            }
        )
        
        # Displaying stocking strategies based on segments
        st.markdown("### Recommended Stocking Strategies")
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.markdown("""
            **High Volume, High Volatility**  
            *Sub-categories: Binders, Storage, Paper*  
            - **Strategy**: Implement dynamic safety stock buffers of 20-30% to prevent stockouts during spike weeks. Maintain close manufacturer ties for quick restocks.
            
            **High Value, Premium**  
            *Sub-categories: Copiers, Phones, Machines*  
            - **Strategy**: Capital-heavy items. Keep safety stock low (1-2 units) and fulfill orders on demand or through rapid regional distribution centers.
            """)
        with col_s2:
            st.markdown("""
            **Moderate Volume, Growing**  
            *Sub-categories: Accessories, Appliances, Art*  
            - **Strategy**: Keep standard safety stock (e.g. 1.5x lead time demand). Plan quarterly re-orders and increase inventory budget progressively.
            
            **Low Volume, Low Growth**  
            *Sub-categories: Bookcases, Chairs, Tables, Fasteners*  
            - **Strategy**: Heavy holding costs. Liquidate slow-moving products and order minimal stock. Shift to dropshipping or consolidate items.
            """)
