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

# Customizing the dashboard style using CSS for a premium Midnight Navy look
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght=300;400;500;600;700;800&display=swap');
    
    html, body, [class*="css"], .stApp {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        background-color: #0b1329 !important;
        color: #f8fafc !important;
    }
    
    /* Enforcing readability for all body text, paragraphs, lists, spans, and labels in dark mode */
    .stApp p, .stApp li, .stApp span, .stApp label, .stApp strong, .stApp em, .stApp b, .stApp i {
        color: #cbd5e1 !important;
    }
    
    .metric-card {
        background: #1c2541 !important;
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.2);
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        border-left: 6px solid #38bdf8 !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        margin-bottom: 1rem;
    }
    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 16px 32px rgba(0, 0, 0, 0.3);
    }
    .metric-title {
        font-size: 0.85rem;
        color: #94a3b8 !important;
        text-transform: uppercase;
        font-weight: 700;
        letter-spacing: 0.5px;
    }
    .metric-value {
        font-size: 2rem;
        color: #ffffff !important;
        font-weight: 800;
        margin-top: 0.25rem;
        letter-spacing: -0.5px;
    }
    
    /* Styling headers globally */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        color: #ffffff !important;
        font-weight: 700 !important;
    }
    
    /* Styling static tables for dark mode to prevent white-background clashing and invisible text */
    .stApp table {
        background-color: #1c2541 !important;
        color: #f8fafc !important;
        border-collapse: collapse !important;
        border-radius: 12px !important;
        overflow: hidden !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        width: 100% !important;
        margin: 1rem 0 !important;
    }
    .stApp th {
        background-color: #232e52 !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        padding: 12px 16px !important;
        text-align: left !important;
        border-bottom: 2px solid rgba(255, 255, 255, 0.1) !important;
    }
    .stApp td {
        padding: 12px 16px !important;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05) !important;
        color: #cbd5e1 !important;
        background-color: #1c2541 !important;
    }
    .stApp tr:hover td {
        background-color: #232e52 !important;
    }
    
    /* Horizontal checkboxes styling in dark mode */
    div[data-testid="stCheckbox"] {
        background-color: #1c2541 !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        padding: 10px 18px;
        border-radius: 12px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        transition: all 0.2s ease;
        margin-bottom: 0.5rem;
    }
    div[data-testid="stCheckbox"]:hover {
        border-color: #38bdf8 !important;
        background-color: #232e52 !important;
    }
    
    /* Force check label color in dark mode */
    div[data-testid="stCheckbox"] label span p {
        color: #f8fafc !important;
        font-weight: 500;
    }
    
    /* Segmented controls or radio layout custom styling */
    div[data-testid="stRadio"] > div {
        gap: 12px;
    }
    
    /* Enhancing form elements in dark mode */
    .stSelectbox, .stSlider {
        background-color: #1c2541 !important;
        border-radius: 12px;
        padding: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.15);
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        margin-bottom: 1rem;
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

# Helper to apply a premium theme to all Plotly figures
def apply_premium_theme(fig, title=None, is_pie=False):
    fig.update_layout(
        template="plotly_dark",
        font_family="'Plus Jakarta Sans', sans-serif",
        title={
            'text': title if title else (fig.layout.title.text if fig.layout.title else ""),
            'y': 0.95,
            'x': 0.5,
            'xanchor': 'center',
            'yanchor': 'top',
            'font': {'size': 16, 'color': '#ffffff', 'family': "'Plus Jakarta Sans', sans-serif", 'weight': 'bold'}
        },
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=50, r=50, t=65, b=50)
    )
    if not is_pie:
        fig.update_xaxes(
            gridcolor='rgba(255,255,255,0.05)',
            linecolor='rgba(255,255,255,0.1)',
            tickfont=dict(color='#94a3b8', size=10, family="'Plus Jakarta Sans', sans-serif"),
            title_font=dict(color='#cbd5e1', size=11, family="'Plus Jakarta Sans', sans-serif")
        )
        fig.update_yaxes(
            gridcolor='rgba(255,255,255,0.05)',
            linecolor='rgba(255,255,255,0.1)',
            tickfont=dict(color='#94a3b8', size=10, family="'Plus Jakarta Sans', sans-serif"),
            title_font=dict(color='#cbd5e1', size=11, family="'Plus Jakarta Sans', sans-serif")
        )
    return fig

# Rendering the main dashboard banner at the top
st.markdown("""
<div style="background: linear-gradient(135deg, #1e3a8a 0%, #0f172a 100%); padding: 1.8rem; border-radius: 20px; margin-bottom: 1.5rem; box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3); border: 1px solid rgba(255, 255, 255, 0.05);">
    <div style="display: flex; align-items: center; gap: 15px;">
        <span style="font-size: 2.8rem; line-height: 1;">⚡</span>
        <div>
            <h1 style="margin: 0; font-size: 2.2rem; font-weight: 800; color: #ffffff !important; letter-spacing: -0.5px; font-family: 'Plus Jakarta Sans', sans-serif;">Demand Intelligence & Sales Forecasting Portal</h1>
            <p style="margin: 0.2rem 0 0 0; font-size: 1rem; color: #cbd5e1 !important; font-weight: 400; font-family: 'Plus Jakarta Sans', sans-serif;">Powered by Prophet, SARIMA & XGBoost Machine Learning Models</p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Rendering the top horizontal navigation bar
st.markdown("<h4 style='color: #475569; font-weight: 600; margin-bottom: 0.5rem;'>Dashboard Navigation</h4>", unsafe_allow_html=True)
page = st.radio(
    "Select Dashboard Page",
    ["Sales Overview", "Forecast Explorer", "Anomaly Report", "Product Demand Segments"],
    horizontal=True,
    label_visibility="collapsed"
)
st.markdown("<hr style='margin: 1.5rem 0; border: none; border-top: 1px solid #e2e8f0;'>", unsafe_allow_html=True)

# --- PAGE 1: SALES OVERVIEW ---
if page == "Sales Overview":
    st.markdown("<h2 style='margin-bottom: 0.5rem;'>📊 Sales Overview Dashboard</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #64748b; font-size: 1rem; margin-bottom: 1.5rem;'>Analyzing historical sales trends, geographic distribution, and performance by category.</p>", unsafe_allow_html=True)
    
    # Implementing interactive filters as horizontal checkboxes
    st.markdown("### Interactive Filters")
    
    # Rendering region checkboxes horizontally
    st.markdown("**Filter by Region**")
    regions = list(df['Region'].unique())
    cols_reg = st.columns(len(regions))
    selected_regions = []
    for i, reg in enumerate(regions):
        with cols_reg[i]:
            if st.checkbox(reg, value=True, key=f"reg_{reg}"):
                selected_regions.append(reg)
                
    # Rendering category checkboxes horizontally
    st.markdown("**Filter by Category**")
    categories = list(df['Category'].unique())
    cols_cat = st.columns(len(categories))
    selected_categories = []
    for i, cat in enumerate(categories):
        with cols_cat[i]:
            if st.checkbox(cat, value=True, key=f"cat_{cat}"):
                selected_categories.append(cat)
        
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
        # Aggregating sales by Year
        annual_sales = df_filtered.groupby('Year')['Sales'].sum().reset_index()
        fig_annual = px.bar(
            annual_sales, x='Year', y='Sales',
            labels={'Sales': 'Sales Revenue ($)', 'Year': 'Year'},
            color_discrete_sequence=['#2f6cf6'],
            text_auto='.3s'
        )
        apply_premium_theme(fig_annual, title="Total Sales by Year")
        st.plotly_chart(fig_annual, use_container_width=True)
        
    with col_chart2:
        # Aggregating sales by Month and Year
        monthly_sales = df_filtered.resample('MS', on='Order Date')['Sales'].sum().reset_index()
        fig_monthly = px.line(
            monthly_sales, x='Order Date', y='Sales',
            labels={'Sales': 'Sales ($)', 'Order Date': 'Order Month'},
            color_discrete_sequence=['#ff7f0e']
        )
        fig_monthly.update_traces(mode='lines+markers', line=dict(width=2.5))
        apply_premium_theme(fig_monthly, title="Monthly Sales Trend Line Chart")
        st.plotly_chart(fig_monthly, use_container_width=True)

# --- PAGE 2: FORECAST EXPLORER ---
elif page == "Forecast Explorer":
    st.markdown("<h2 style='margin-bottom: 0.5rem;'>🔮 Demand Forecast Explorer</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #64748b; font-size: 1rem; margin-bottom: 1.5rem;'>Exploring future demand forecasts with confidence bounds and model error diagnostics.</p>", unsafe_allow_html=True)
    
    if dashboard_data is None:
        st.warning("Please make sure the Jupyter Notebook is executed to precompute the modeling results.")
    else:
        # Rendering dropdown filters for forecasting segment
        segment_type = st.selectbox("Select Segment View", ["Overall sales", "Furniture (Category)", "Technology (Category)", "Office Supplies (Category)", "West (Region)", "East (Region)", "Central (Region)", "South (Region)"])
        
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
            line=dict(color='#2f6cf6', width=3)
        ))
        
        # Forecast trace
        fig_fc.add_trace(go.Scatter(
            x=forecast_dates, 
            y=forecast_values, 
            name=f'{best_model_name} Forecast', 
            line=dict(color='#d62728', width=3, dash='dash'),
            marker=dict(size=8, symbol='square')
        ))
        
        apply_premium_theme(fig_fc, title=f"3-Month Forecast Projection for {segment_type} using {best_model_name}")
        fig_fc.update_layout(legend=dict(x=0.01, y=0.99))
        st.plotly_chart(fig_fc, use_container_width=True)
        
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
            
        # Adding a download button for the forecast
        st.markdown("### Export Forecast Data")
        forecast_df = pd.DataFrame({
            'Date': [d.strftime('%Y-%m-%d') for d in forecast_dates],
            'Forecasted Sales ($)': forecast_values
        })
        csv_data = forecast_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download Forecasted Demand as CSV",
            data=csv_data,
            file_name=f"{segment_type.lower().replace(' ', '_').replace('(', '').replace(')', '')}_forecast.csv",
            mime="text/csv"
        )
        
        st.markdown("---")
        
        # What-If Inventory Simulator Section
        st.markdown("### 🛠️ What-If Inventory Scenario Planner")
        st.write(
            "Use this planner to simulate procurement orders and warehouse holding costs "
            "based on the projected Q1 2019 demand forecast shown above."
        )
        
        col_s1, col_s2, col_s3 = st.columns(3)
        with col_s1:
            safety_stock_pct = st.slider("Safety Stock Buffer (%)", min_value=0, max_value=50, value=20, step=5)
        with col_s2:
            lead_time_days = st.slider("Procurement Lead Time (Days)", min_value=1, max_value=14, value=5, step=1)
        with col_s3:
            holding_cost_rate = st.slider("Monthly Holding Cost Rate (% of Sales Value)", min_value=0.5, max_value=5.0, value=2.0, step=0.5)
            
        # Calculating inventory planning metrics
        total_forecasted_demand = sum(forecast_values)
        safety_stock_val = total_forecasted_demand * (safety_stock_pct / 100.0)
        daily_demand_rate = total_forecasted_demand / 90.0 # 3 months = 90 days
        lead_time_demand = daily_demand_rate * lead_time_days
        
        recommended_order_qty = lead_time_demand + safety_stock_val
        simulated_holding_cost = recommended_order_qty * (holding_cost_rate / 100.0)
        
        col_r1, col_r2, col_r3 = st.columns(3)
        with col_r1:
            st.metric("Simulated Safety Stock Buffer Value", f"${safety_stock_val:,.2f}")
        with col_r2:
            st.metric("Recommended Procurement Order", f"${recommended_order_qty:,.2f}")
        with col_r3:
            st.metric("Projected Monthly Holding Cost", f"${simulated_holding_cost:,.2f}")

# --- PAGE 3: ANOMALY REPORT ---
elif page == "Anomaly Report":
    st.markdown("<h2 style='margin-bottom: 0.5rem;'>🚨 Sales Anomaly Detection Report</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #64748b; font-size: 1rem; margin-bottom: 1.5rem;'>Reviewing automatically flagged weekly sales anomalies using Isolation Forest and Z-Score methods.</p>", unsafe_allow_html=True)
    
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
        
        apply_premium_theme(fig_anom, title="Weekly Sales Trend with Anomaly Flags")
        st.plotly_chart(fig_anom, use_container_width=True)
        
        # Visualizing a table of detected anomalies
        st.markdown("### Flagged Anomaly Details")
        
        col_t1, col_t2 = st.columns(2)
        
        with col_t1:
            st.subheader("Isolation Forest Detections")
            df_if = pd.DataFrame({
                'Anomaly Week Start': dashboard_data['anomalies_if']['dates'],
                'Sales Revenue ($)': [f"${val:,.2f}" for val in dashboard_data['anomalies_if']['sales']]
            })
            st.table(df_if)
            
        with col_t2:
            st.subheader("Z-Score Detections (>2 Std Dev)")
            df_z = pd.DataFrame({
                'Anomaly Week Start': dashboard_data['anomalies_z']['dates'],
                'Sales Revenue ($)': [f"${val:,.2f}" for val in dashboard_data['anomalies_z']['sales']]
            })
            st.table(df_z)
            
        st.markdown("---")
        st.markdown("### 🔍 Detailed Transaction Drilldown for Anomalous Weeks")
        
        # Combine unique anomaly dates for selection
        all_anomaly_dates = sorted(list(set(dashboard_data['anomalies_if']['dates'] + dashboard_data['anomalies_z']['dates'])))
        selected_anomaly_week = st.selectbox("Select an Anomaly Week to Analyze:", all_anomaly_dates)
        
        if selected_anomaly_week:
            # Parse selected date
            selected_date = pd.to_datetime(selected_anomaly_week)
            # Find transactions that fall within 7 days of the selected week start
            week_end = selected_date + pd.Timedelta(days=7)
            
            weekly_transactions = df[(df['Order Date'] >= selected_date) & (df['Order Date'] < week_end)]
            
            if not weekly_transactions.empty:
                st.write(f"Showing transactions for the week of **{selected_anomaly_week}** to **{week_end.strftime('%Y-%m-%d')}** (Total Transactions: {len(weekly_transactions)}):")
                
                # Show top 5 highest sales transactions
                top_tx = weekly_transactions.sort_values(by='Sales', ascending=False).head(5)[
                    ['Order ID', 'Order Date', 'Customer Name', 'Category', 'Sub-Category', 'Sales', 'Region']
                ].copy()
                top_tx['Sales'] = top_tx['Sales'].apply(lambda x: f"${x:,.2f}")
                st.table(top_tx)
                
                # Plotly breakdown by Category for this anomalous week
                cat_breakdown = weekly_transactions.groupby('Category')['Sales'].sum().reset_index()
                fig_cat_breakdown = px.pie(
                    cat_breakdown, values='Sales', names='Category',
                    title=f"Category Contribution in Week {selected_anomaly_week}",
                    color_discrete_sequence=px.colors.qualitative.Pastel
                )
                apply_premium_theme(fig_cat_breakdown, is_pie=True)
                st.plotly_chart(fig_cat_breakdown, use_container_width=True)
            else:
                st.info("No transaction-level details found for this specific week.")

# --- PAGE 4: PRODUCT DEMAND SEGMENTS ---
elif page == "Product Demand Segments":
    st.markdown("<h2 style='margin-bottom: 0.5rem;'>🎯 Product Demand Segments</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #64748b; font-size: 1rem; margin-bottom: 1.5rem;'>Reviewing K-Means demand clusters based on sales volume, average order values, growth rates, and volatility.</p>", unsafe_allow_html=True)
    
    if dashboard_data is None:
        st.warning("Please make sure the Jupyter Notebook is executed to precompute the segmentation results.")
    else:
        # Preparing sub-category segment table
        df_seg = pd.DataFrame(dashboard_data['product_segments'])
        df_seg.columns = ['Sub-Category', 'Total Revenue ($)', 'Demand Group', 'Cluster ID']
        
        # Visualizing the 2D cluster distribution via a premium bubble chart
        st.markdown("### Demand Clusters Distribution")
        
        fig_cluster = px.scatter(
            df_seg, x='Sub-Category', y='Total Revenue ($)', 
            color='Demand Group', size='Total Revenue ($)', 
            hover_name='Sub-Category',
            color_discrete_sequence=px.colors.qualitative.Bold,
            size_max=35
        )
        fig_cluster.update_layout(xaxis=dict(tickangle=45))
        apply_premium_theme(fig_cluster, title="Product Demand Segment Clustering Breakdown")
        st.plotly_chart(fig_cluster, use_container_width=True)
        
        # Loading and displaying the cluster assignment table
        st.markdown("### Cluster Assignment & Stocking Strategies")
        
        # Rendering table with color-coded demand groups
        df_seg_formatted = df_seg[['Sub-Category', 'Total Revenue ($)', 'Demand Group']].sort_values(by='Total Revenue ($)', ascending=False).copy()
        df_seg_formatted['Total Revenue ($)'] = df_seg_formatted['Total Revenue ($)'].apply(lambda x: f"${x:,.2f}")
        st.table(df_seg_formatted)
        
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
