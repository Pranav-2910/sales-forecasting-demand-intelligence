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

# Rendering the top horizontal navigation bar
st.markdown("<h3 style='color: #1f3a60; font-weight: 700; margin-bottom: 0.5rem;'>Dashboard Navigation</h3>", unsafe_allow_html=True)
page = st.radio(
    "Select Dashboard Page",
    ["Sales Overview", "Forecast Explorer", "Anomaly Report", "Product Demand Segments"],
    horizontal=True,
    label_visibility="collapsed"
)
st.markdown("---")

# --- PAGE 1: SALES OVERVIEW ---
if page == "Sales Overview":
    st.markdown("<h1 class='main-header'>📊 Sales Overview Dashboard</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-header'>Analyzing historical sales trends, geographic distribution, and performance by category.</p>", unsafe_allow_html=True)
    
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
                ]
                st.dataframe(top_tx, width='stretch')
                
                # Plotly breakdown by Category for this anomalous week
                cat_breakdown = weekly_transactions.groupby('Category')['Sales'].sum().reset_index()
                fig_cat_breakdown = px.pie(
                    cat_breakdown, values='Sales', names='Category',
                    title=f"Category Contribution in Week {selected_anomaly_week}",
                    color_discrete_sequence=px.colors.qualitative.Pastel
                )
                st.plotly_chart(fig_cat_breakdown, width='stretch')
            else:
                st.info("No transaction-level details found for this specific week.")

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
