import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
import os
import io
import xlsxwriter
import joblib
import pickle
import traceback

# Set page configuration
st.set_page_config(
    page_title="Bankruptcy Risk Predictor",
    page_icon="💼",
    layout="wide"
)

def create_excel_template():
    """ Create an Excel template for financial data input. """

    # Create output in memory
    output = io.BytesIO()
    
    # Create workbook and add worksheet
    workbook = xlsxwriter.Workbook(output)
    data_sheet = workbook.add_worksheet("Financial Data")
    
    # Set up formatting
    title_format = workbook.add_format({
        'bold': True,
        'font_size': 16,
        'align': 'center',
        'valign': 'vcenter'
    })
    
    header_format = workbook.add_format({
        'bold': True,
        'bg_color': '#D3D3D3',
        'border': 1,
        'align': 'center'
    })
    
    category_format = workbook.add_format({
        'bold': True,
        'font_size': 12,
        'align': 'center',
        'valign': 'vcenter',
        'bg_color': '#E6E6E6'
    })
    
    currency_format = workbook.add_format({
        'num_format': '_($* #,##0_);_($* (#,##0);_($* "-"_);_(@_)',
        'border': 1
    })
    
    # Financial Data Sheet - Organized by categories
    data_sheet.set_column('A:A', 25)
    data_sheet.set_column('B:B', 15)
    data_sheet.set_column('C:C', 5)
    data_sheet.set_column('D:D', 25)
    data_sheet.set_column('E:E', 15)
    data_sheet.set_column('F:F', 5)
    data_sheet.set_column('G:G', 25)
    data_sheet.set_column('H:H', 15)
    
    # Add title
    data_sheet.merge_range('A1:H1', 'BANKRUPTCY RISK PREDICTOR - DATA TEMPLATE', title_format)
    
    # Note about the data
    data_sheet.merge_range('A2:H2', 'Enter financial data in the corresponding cells. All values should be in dollar amounts (no $ symbols).',
        workbook.add_format({'italic': True, 'align': 'center'}))
    
    # Category Headers
    data_sheet.merge_range('A4:B4', 'ASSETS & REVENUE', category_format)
    data_sheet.merge_range('D4:E4', 'LIABILITIES & EXPENSES', category_format)
    data_sheet.merge_range('G4:H4', 'PROFITABILITY METRICS', category_format)
    
    # Column Headers
    data_sheet.write('A5', 'Variable', header_format)
    data_sheet.write('B5', 'Amount ($)', header_format)
    data_sheet.write('D5', 'Variable', header_format)
    data_sheet.write('E5', 'Amount ($)', header_format)
    data_sheet.write('G5', 'Variable', header_format)
    data_sheet.write('H5', 'Amount ($)', header_format)
    
    # Sample Data
    assets_revenue = [
        ['Current Assets', 1000000],
        ['Total Assets', 5000000],
        ['Inventory', 250000],
        ['Total Receivables', 300000],
        ['Market Value', 7000000],
        ['Total Revenue', 2000000],
        ['Net Sales', 1800000]
    ]
    
    liabilities_expenses = [
        ['Total Liabilities', 2500000],
        ['Total Current Liabilities', 800000],
        ['Total Long-term Debt', 1700000],
        ['Total Operating Expenses', 1200000],
        ['Cost of Goods Sold', 900000]
    ]
    
    profitability = [
        ['Net Income', 400000],
        ['EBITDA', 600000],
        ['EBIT', 500000],
        ['Gross Profit', 1100000],
        ['Retained Earnings', 1000000],
        ['Depreciation and Amortization', 100000]
    ]
    
    # Write the data
    for i, (name, value) in enumerate(assets_revenue):
        data_sheet.write(5+i, 0, name)
        data_sheet.write(5+i, 1, value, currency_format)
    
    for i, (name, value) in enumerate(liabilities_expenses):
        data_sheet.write(5+i, 3, name)
        data_sheet.write(5+i, 4, value, currency_format)
    
    for i, (name, value) in enumerate(profitability):
        data_sheet.write(5+i, 6, name)
        data_sheet.write(5+i, 7, value, currency_format)
    
    # Close the workbook
    workbook.close()
    
    # Seek to the beginning of the stream
    output.seek(0)
    
    return output.getvalue()

def import_excel_template(uploaded_file):

    try:
        # Read the Excel file
        df = pd.read_excel(uploaded_file, sheet_name="Financial Data", header=None)
        
        # Define mappings from variable names to session state keys
        variable_mappings = {
            'Current Assets': 'curr_assets',
            'Total Assets': 'total_assets',
            'Inventory': 'inventory',
            'Total Receivables': 'receivables',
            'Market Value': 'market_value',
            'Total Revenue': 'total_revenue',
            'Net Sales': 'net_sales',
            'Total Liabilities': 'total_liab',
            'Total Current Liabilities': 'curr_liab',
            'Total Long-term Debt': 'lt_debt',
            'Total Operating Expenses': 'op_expenses',
            'Cost of Goods Sold': 'cogs',
            'Net Income': 'net_income',
            'EBITDA': 'ebitda',
            'EBIT': 'ebit',
            'Gross Profit': 'gross_profit',
            'Retained Earnings': 'retained',
            'Depreciation and Amortization': 'dep_amort'
        }
        
        # Initialize a dictionary to store the data
        financial_data = {}
        
        # Logging for debugging
        st.session_state.debug_log = []
        
        # Scan for known variable names and extract their values
        for i in range(df.shape[0]):
            for j in range(df.shape[1]):
                cell_value = df.iloc[i, j]
                
                # Check if the cell contains one of our variable names
                if isinstance(cell_value, str) and cell_value.strip() in variable_mappings:
                    var_name = cell_value.strip()
                    session_key = variable_mappings[var_name]
                    
                    # Look for the value in the next column (to the right)
                    if j + 1 < df.shape[1]:
                        value = df.iloc[i, j + 1]
                        
                        # Handle different value types
                        if pd.notna(value):
                            # Try to convert to float
                            try:
                                if isinstance(value, (int, float)):
                                    financial_data[session_key] = float(value)
                                elif isinstance(value, str):
                                    # Remove any currency symbols or commas
                                    cleaned_value = value.replace('$', '').replace(',', '').strip()
                                    financial_data[session_key] = float(cleaned_value)
                            except (ValueError, TypeError):
                                st.session_state.debug_log.append(f"Could not convert value '{value}' for {var_name} to a number.")
        
        # Verify that data was found
        if not financial_data:
            st.warning("No financial data variables were found in the uploaded Excel file. Make sure you're using the correct template format.")
            # Show template structure for debugging
            st.session_state.debug_log.append("Excel file structure:")
            for i in range(min(10, df.shape[0])):
                row_data = []
                for j in range(min(8, df.shape[1])):
                    row_data.append(str(df.iloc[i, j]))
                st.session_state.debug_log.append(", ".join(row_data))
        
        # Check for missing variables
        expected_keys = set(variable_mappings.values())
        found_keys = set(financial_data.keys())
        missing_keys = expected_keys - found_keys
        
        if missing_keys:
            missing_vars = [k for k, v in variable_mappings.items() if v in missing_keys]
            if len(missing_vars) <= 5:  # Show only if the list is not too long
                st.warning(f"The following variables were not found in the Excel file: {', '.join(missing_vars)}")
            else:
                st.warning(f"{len(missing_vars)} financial variables were not found in the Excel file.")
        
        return financial_data
    
    except Exception as e:
        st.error(f"Error importing data: {str(e)}")
        import traceback
        st.session_state.debug_log = traceback.format_exc()
        return {}
    
def calculate_financial_ratios(data):
    """Calculate important financial ratios from input data."""
    ratios = {}
    
    # Liquidity Ratios
    if data['Total Current Liabilities'] != 0:
        ratios['Current Ratio'] = data['Current assets'] / data['Total Current Liabilities']
        ratios['Quick Ratio'] = (data['Current assets'] - data['Inventory']) / data['Total Current Liabilities']
    else:
        ratios['Current Ratio'] = float('inf')
        ratios['Quick Ratio'] = float('inf')
    
    # Profitability Ratios
    if data['Total assets'] != 0:
        ratios['ROA'] = data['Net Income'] / data['Total assets']
    else:
        ratios['ROA'] = 0
        
    if data['Total Revenue'] != 0:
        ratios['Profit Margin'] = data['Net Income'] / data['Total Revenue']
    else:
        ratios['Profit Margin'] = 0
    
    # Leverage Ratios
    equity = data['Total assets'] - data['Total Liabilities']
    if equity != 0:
        ratios['Debt to Equity'] = data['Total Liabilities'] / equity
    else:
        ratios['Debt to Equity'] = float('inf')
    
    if data['EBIT'] != 0 and data['Total Long-term debt'] != 0:
        # Assuming an average interest rate of 5% for simplicity
        estimated_interest = data['Total Long-term debt'] * 0.05
        ratios['Interest Coverage'] = data['EBIT'] / max(estimated_interest, 1)
    else:
        ratios['Interest Coverage'] = 0
    
    return ratios

def load_model():
    """Load the pre-trained model, scaler, and metadata."""
    
    # Try to load the model, scaler, and metadata from files
    try:
        # Check if all files exist
        if (os.path.exists('ML_Model/bankruptcy_model.joblib') and 
            os.path.exists('ML_Model/bankruptcy_scaler.joblib') and
            os.path.exists('ML_Model/model_metadata.pkl')):

            # Load the model and scaler
            model = joblib.load('ML_Model/bankruptcy_model.joblib')
            scaler = joblib.load('ML_Model/bankruptcy_scaler.joblib')

            # Load additional metadata
            with open('ML_Model/model_metadata.pkl', 'rb') as f:
                model_metadata = pickle.load(f)

            # Store metadata in the model object for easy access
            model.threshold = model_metadata.get('threshold')
            model.feature_names = model_metadata.get('feature_names', [])

            # If feature importances aren't in the model but are in metadata
            if not hasattr(model, 'feature_importances_') and 'feature_importances' in model_metadata:
                model.feature_importances_ = model_metadata['feature_importances']

            return model, scaler
    except Exception as e:
        st.warning(f"Could not load existing model: {str(e)}. Creating a new model.")
    
    st.markdown("new model")
    # Create a dummy model for demonstration
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    scaler = StandardScaler()
    
    # Dummy training data
    X = np.random.rand(100, 19) 
    y = np.random.randint(0, 2, 100)  # Binary classification
    
    # Fit the model and scaler
    scaler.fit(X)
    X_scaled = scaler.transform(X)
    model.fit(X_scaled, y)
    
    # Set default threshold
    model.threshold = 0.5
    
    return model, scaler

# Handle potential division by zero 
def safe_divide(numerator, denominator):
    return numerator / denominator if denominator and denominator != 0 else 0

def predict_bankruptcy(data, model, scaler):
    """Make prediction using the loaded model with the 23 specified features."""
    try:
        # Calculate derived metrics
        working_capital = data['Current assets'] - data['Total Current Liabilities']
        
        # Calculate all ratios
        net_profit_margin = safe_divide(data['Net Income'], data['Total Revenue'])
        gross_profit_margin = safe_divide(data['Gross Profit'], data['Net sales'])
        roa = safe_divide(data['Net Income'], data['Total assets'])
        current_ratio = safe_divide(data['Current assets'], data['Total Current Liabilities'])
        debt_to_asset_ratio = safe_divide(data['Total Liabilities'], data['Total assets'])
        
        # Interest Coverage Ratio
        estimated_interest = data['Total Long-term debt'] * 0.05  # Assuming 5% interest rate
        interest_coverage_ratio = safe_divide(data['EBIT'], max(estimated_interest, 1))
        
        # Debt to Equity Ratio
        equity = max(data['Total assets'] - data['Total Liabilities'], 1)  # Prevent division by zero
        debt_to_equity_ratio = safe_divide(data['Total Liabilities'], equity)
        
        # Asset Turnover
        asset_turnover = safe_divide(data['Total Revenue'], data['Total assets'])
        
        # Inventory Turnover
        inventory_turnover = safe_divide(data['Cost of goods sold'], data['Inventory'])
        
        # Retained Earnings to Total Assets
        retained_earnings_to_total_assets = safe_divide(data['Retained Earnings'], data['Total assets'])
        
        # Calculate Altman Z-Score components
        working_capital_to_total_assets = safe_divide(working_capital, data['Total assets'])
        ebit_to_total_assets = safe_divide(data['EBIT'], data['Total assets'])
        market_value_to_total_liabilities = safe_divide(data['Market value'], data['Total Liabilities'])
        sales_to_total_assets = safe_divide(data['Net sales'], data['Total assets'])
        
        # Calculate Altman Z-Score
        altman_z_score = (
            1.2 * working_capital_to_total_assets +
            1.4 * retained_earnings_to_total_assets +
            3.3 * ebit_to_total_assets +
            0.6 * market_value_to_total_liabilities +
            0.999 * sales_to_total_assets
        )
        
        # Create features array in exactly the same order as the model expects
        features = [
            data['Current assets'],
            data['Cost of goods sold'],
            data['Depreciation and amortization'],
            data['EBITDA'],
            data['Inventory'],
            data['Net Income'],
            data['Total Receivables'],
            data['Market value'],
            data['Total Long-term debt'],
            data['Total Current Liabilities'],  
            data['Retained Earnings'],
            net_profit_margin,
            gross_profit_margin,
            roa,
            current_ratio,
            debt_to_asset_ratio,
            interest_coverage_ratio,
            debt_to_equity_ratio,
            asset_turnover,
            inventory_turnover,
            retained_earnings_to_total_assets,
            working_capital,
            altman_z_score
        ]
        
        # Reshape and scale
        X = np.array(features).reshape(1, -1)
        X_scaled = scaler.transform(X)
        
        # Get prediction and probability
        prediction = model.predict(X_scaled)[0]
        probability = model.predict_proba(X_scaled)[0]
        
        original_bankruptcy_prob = probability[1]
        rescaled_bankruptcy_prob = rescale_probability(original_bankruptcy_prob)
        
        # Replace the original probability with rescaled version
        probability[1] = rescaled_bankruptcy_prob
    
        # Apply custom threshold if available
        
        if hasattr(model, 'threshold') and model.threshold != 0.5:
            # Override prediction based on custom threshold
            custom_prediction = 1 if probability[1] >= model.threshold else 0
            if custom_prediction != prediction:
                #st.sidebar.text(f"Using custom threshold ({model.threshold}) for prediction instead of default (0.5).")
                prediction = custom_prediction
        
        return prediction, probability
        
    except Exception as e:
        st.error(f"Error in prediction: {str(e)}")
        st.sidebar.text(traceback.format_exc())
        
        # As a fallback, return a placeholder prediction
        st.warning("Using fallback prediction due to error.")
        return 0, np.array([0.7, 0.3])  # Assuming binary classification with low risk as default

def rescale_probability(original_prob):
    """Re-scale probabilities to better distribute across the range"""

    # min_original and max_original based on prior observations
    min_original = 0.01  # Lowest probability seen
    max_original = 0.40  # Highest probability seen
    
    # Scale to the full 0-1 range
    if original_prob <= min_original:
        return 0.01
    elif original_prob >= max_original:
        return 0.90
    else:
        return (original_prob - min_original) / (max_original - min_original)

def get_feature_importance(data, model, scaler):
    """Generate feature importance analysis, compatible with any model type."""
    
    # Define feature names
    feature_names = [
        'Current assets', 'Cost of goods sold', 'Depreciation and amortization',
        'EBITDA', 'Inventory', 'Net Income', 'Total Receivables',
        'Market value', 'Total Long-term debt', 'Total Current Liabilities',
        'Retained Earnings', 'Net Profit Margin', 'Gross Profit Margin',
        'ROA', 'Current Ratio', 'Debt to asset ratio', 'Interest Coverage Ratio',
        'Debt to Equity Ratio', 'Asset Turnover', 'Inventory Turnover',
        'Retained Earnings to Total Assets', 'Working Capital', 'Altman Z-Score'
    ]
    
    # Check if the model has feature_importances_ attribute (tree-based models)
    if hasattr(model, 'feature_importances_') and model.feature_importances_ is not None:
        # Get feature importances from the model
        importances = model.feature_importances_
        
        # Make sure importances is not None and has content
        if importances is not None and len(importances) > 0:
            # Make sure it does not exceed the number of available feature names
            length = min(len(feature_names), len(importances))
            importance_dict = {feature_names[i]: importances[i] for i in range(length)}
        else:
            # Fall back to default importances if it is None or empty
            importance_dict = create_default_importance_dict()
    else:
        # For models without feature_importances_
        importance_dict = create_default_importance_dict()
          
    # Sort by importance
    sorted_importances = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
    
    return sorted_importances

def create_default_importance_dict():
    """Create a default dictionary of feature importances based on prior model training. Used for models without feature_importances_ """
    return {
        'Net Income': 0.10,
        'EBITDA': 0.09,
        'Total assets': 0.08,
        'Total Liabilities': 0.08,
        'Current assets': 0.07,
        'Total Current Liabilities': 0.07,
        'Total Long-term debt': 0.07,
        'Market value': 0.06,
        'Total Revenue': 0.06,
        'Retained Earnings': 0.06,
        'Net sales': 0.05,
        'Gross Profit': 0.05,
        'Total Operating Expenses': 0.05,
        'Cost of goods sold': 0.04,
        'Total Receivables': 0.04,
        'Inventory': 0.03,
        'Net Profit Margin': 0.08,
        'Gross Profit Margin': 0.06,
        'ROA': 0.09,
        'Current Ratio': 0.07,
        'Debt to asset ratio': 0.08,
        'Interest Coverage Ratio': 0.07,
        'Debt to Equity Ratio': 0.08,
        'Asset Turnover': 0.06,
        'Inventory Turnover': 0.05,
        'Retained Earnings to Total Assets': 0.07,
        'Working Capital': 0.06,
        'Altman Z-Score': 0.10,
        'Depreciation and amortization': 0.02
    }

def create_feature_importance_chart(importance_data):
    import plotly.express as px
    
    # Use top features (up to 10)
    top_features = importance_data[:min(10, len(importance_data))]
    
    # Create bar chart
    fig = px.bar(
        x=[item[1] for item in top_features],
        y=[item[0] for item in top_features],
        orientation='h',
        labels={"x": "Importance", "y": "Feature"},
        title="Top Features Affecting Bankruptcy Risk"
    )
    
    # Update layout
    fig.update_layout(
        height=400,
        yaxis={'categoryorder':'total ascending'}
    )
    
    return fig

    # Calculate derived metrics
    working_capital = data['Current assets'] - data['Total Current Liabilities']
    
    # Calculate all ratios
    net_profit_margin = safe_divide(data['Net Income'], data['Total Revenue'])
    gross_profit_margin = safe_divide(data['Gross Profit'], data['Net sales'])
    roa = safe_divide(data['Net Income'], data['Total assets'])
    current_ratio = safe_divide(data['Current assets'], data['Total Current Liabilities'])
    debt_to_asset_ratio = safe_divide(data['Total Liabilities'], data['Total assets'])
    
    # Interest Coverage Ratio
    estimated_interest = data['Total Long-term debt'] * 0.05  # Assuming 5% interest rate
    interest_coverage_ratio = safe_divide(data['EBIT'], max(estimated_interest, 1))
    
    # Debt to Equity Ratio
    equity = max(data['Total assets'] - data['Total Liabilities'], 1)  # Prevent division by zero
    debt_to_equity_ratio = safe_divide(data['Total Liabilities'], equity)
    
    # Asset Turnover
    asset_turnover = safe_divide(data['Total Revenue'], data['Total assets'])
    
    # Inventory Turnover
    inventory_turnover = safe_divide(data['Cost of goods sold'], data['Inventory'])
    
    # Retained Earnings to Total Assets
    retained_earnings_to_total_assets = safe_divide(data['Retained Earnings'], data['Total assets'])
    
    # Calculate Altman Z-Score components
    working_capital_to_total_assets = safe_divide(working_capital, data['Total assets'])
    ebit_to_total_assets = safe_divide(data['EBIT'], data['Total assets'])
    market_value_to_total_liabilities = safe_divide(data['Market value'], data['Total Liabilities'])
    sales_to_total_assets = safe_divide(data['Net sales'], data['Total assets'])
    
    # Calculate Altman Z-Score
    altman_z_score = (
        1.2 * working_capital_to_total_assets +
        1.4 * retained_earnings_to_total_assets +
        3.3 * ebit_to_total_assets +
        0.6 * market_value_to_total_liabilities +
        0.999 * sales_to_total_assets
    )
    
    # Create features array in exactly the same order as the model expects
    features = [
        data['Current assets'],
        data['Cost of goods sold'],
        data['Depreciation and amortization'],
        data['EBITDA'],
        data['Inventory'],
        data['Net Income'],
        data['Total Receivables'],
        data['Market value'],
        data['Total Long-term debt'],
        data['Total Current Liabilities'],  
        data['Retained Earnings'],
        net_profit_margin,
        gross_profit_margin,
        roa,
        current_ratio,
        debt_to_asset_ratio,
        interest_coverage_ratio,
        debt_to_equity_ratio,
        asset_turnover,
        inventory_turnover,
        retained_earnings_to_total_assets,
        working_capital,
        altman_z_score
    ]
    
    # Calculate simulated SHAP values
    # Normalize each feature to [0,1] range to see its relative position in common ranges
    feature_values = {}
    for i, name in enumerate(feature_names):
        value = features[i]
        
        # Simplified normalization based on financial knowledge
        if 'assets' in name.lower() or 'revenue' in name.lower() or 'sales' in name.lower():
            # Higher is better 
            normalized = min(1.0, value / 1000000)  # Assume 1M is a good reference point
            impact = normalized * importance_scores.get(name, 0.05)
        elif 'liabilities' in name.lower() or 'debt' in name.lower() or 'expenses' in name.lower():
            # Lower is better 
            normalized = max(0.0, 1 - (value / 1000000)) 
            impact = normalized * importance_scores.get(name, 0.05)
        elif 'income' in name.lower() or 'profit' in name.lower() or 'ebitda' in name.lower() or 'ebit' in name.lower():
            # Higher is better 
            normalized = min(1.0, max(0.0, value / 500000))
            impact = normalized * importance_scores.get(name, 0.05)
        else:
            # Default normalization
            normalized = min(1.0, abs(value) / 1000000)
            impact = (normalized - 0.5) * importance_scores.get(name, 0.05) * 2
        
        feature_values[name] = impact
    
    # Create sorted values for waterfall chart
    sorted_items = sorted(feature_values.items(), key=lambda x: abs(x[1]), reverse=True)
    top_features = [item[0] for item in sorted_items[:5]]  # Top 5
    top_values = [item[1] for item in sorted_items[:5]]
    
    # Base value
    base_value = 0.5
    
    # Create waterfall chart
    fig = go.Figure(go.Waterfall(
        name="Feature Impact",
        orientation="h",
        measure=["relative"] * len(top_features),
        x=top_values,
        textposition="outside",
        text=top_features,
        y=top_features,
        connector={"line": {"color": "rgb(63, 63, 63)"}},
    ))
    
    fig.update_layout(
        title="Top Factors Affecting Bankruptcy Prediction",
        showlegend=False,
        height=400,
        width=600
    )
    
    return fig

def assess_risk_factors(data, ratios, prediction_prob):
    """Assess key risk factors and provide explanations."""
    risk_factors = []
    
    # Liquidity risks
    if ratios['Current Ratio'] < 1.5:
        severity = "High" if ratios['Current Ratio'] < 1.0 else "Medium"
        risk_factors.append({
            "category": "Liquidity",
            "factor": "Low Current Ratio",
            "value": f"{ratios['Current Ratio']:.2f}",
            "benchmark": "> 1.5",
            "severity": severity,
            "explanation": "The company may struggle to meet short-term obligations with its current assets."
        })
    
    # Profitability risks
    if ratios['ROA'] < 0.05:
        severity = "High" if ratios['ROA'] < 0 else "Medium"
        risk_factors.append({
            "category": "Profitability",
            "factor": "Low Return on Assets",
            "value": f"{ratios['ROA']:.2%}",
            "benchmark": "> 5%",
            "severity": severity,
            "explanation": "The company is not generating sufficient income from its assets."
        })
        
    if ratios['Profit Margin'] < 0.03:
        severity = "High" if ratios['Profit Margin'] < 0 else "Medium"
        risk_factors.append({
            "category": "Profitability",
            "factor": "Low Profit Margin",
            "value": f"{ratios['Profit Margin']:.2%}",
            "benchmark": "> 3%",
            "severity": severity,
            "explanation": "The company's revenue is not translating to adequate profit."
        })
    
    # Leverage risks
    if ratios['Debt to Equity'] > 2.0:
        severity = "High" if ratios['Debt to Equity'] > 3.0 else "Medium"
        risk_factors.append({
            "category": "Leverage",
            "factor": "High Debt to Equity",
            "value": f"{ratios['Debt to Equity']:.2f}",
            "benchmark": "< 2.0",
            "severity": severity,
            "explanation": "The company has a high level of debt relative to equity, increasing financial risk."
        })
    
    if ratios['Interest Coverage'] < 2.0:
        severity = "High" if ratios['Interest Coverage'] < 1.0 else "Medium"
        risk_factors.append({
            "category": "Solvency",
            "factor": "Low Interest Coverage",
            "value": f"{ratios['Interest Coverage']:.2f}",
            "benchmark": "> 2.0",
            "severity": severity,
            "explanation": "The company may struggle to meet interest payments on its debt."
        })
    
    # Cash flow risks
    if data['EBITDA'] < 0:
        risk_factors.append({
            "category": "Cash Flow",
            "factor": "Negative EBITDA",
            "value": f"${data['EBITDA']:,.2f}",
            "benchmark": "> 0",
            "severity": "High",
            "explanation": "The company is not generating positive earnings before interest, taxes, and depreciation."
        })
    
    # Add overall risk assessment
    if prediction_prob[1] > 0.7:
        risk_assessment = "High risk of bankruptcy within the next year."
    elif prediction_prob[1] > 0.3:
        risk_assessment = "Moderate risk of bankruptcy within the next year."
    else:
        risk_assessment = "Low risk of bankruptcy within the next year."
    
    return risk_factors, risk_assessment

def create_input_table(data):
    """Create a formatted table of input data."""
    # Organize data into categories
    categories = {
        "Assets": ["Current assets", "Total assets", "Inventory", "Total Receivables", "Market value"],
        "Liabilities": ["Total Liabilities", "Total Current Liabilities", "Total Long-term debt"],
        "Revenue & Expenses": ["Total Revenue", "Net sales", "Cost of goods sold", "Total Operating Expenses"],
        "Profitability": ["Net Income", "EBITDA", "EBIT", "Gross Profit", "Retained Earnings", "Depreciation and amortization"]
    }
    
    # Create DataFrames for each category
    dfs = {}
    for category, items in categories.items():
        category_data = {}
        for item in items:
            if item in data:
                # Format as currency
                category_data[item] = f"${data[item]:,.2f}"
        dfs[category] = pd.DataFrame(category_data.items(), columns=["Metric", "Value"])
    
    return dfs

# Cash Flow Projection
def project_cash_flows(data, ratios, projection_months=12):
    """ Project monthly cash flows based on current financial data. """
    # Calculate monthly revenue based on annual revenue
    monthly_revenue = data['Total Revenue'] / 12
    
    # Calculate monthly operating expenses
    monthly_opex = data['Total Operating Expenses'] / 12
    
    # Calculate monthly depreciation
    monthly_depreciation = data['Depreciation and amortization'] / 12
    
    # Calculate monthly interest expense (assuming 5% annual interest on long-term debt)
    monthly_interest = (data['Total Long-term debt'] * 0.05) / 12
    
    # Calculate monthly tax (approximation based on EBIT and assuming 21% corporate tax rate)
    monthly_ebit = data['EBIT'] / 12
    monthly_tax = max(0, monthly_ebit * 0.21)
    
    # Calculate current monthly cash flow
    current_monthly_cash_flow = monthly_revenue - monthly_opex - monthly_tax - monthly_interest
    
    # Days Sales Outstanding (DSO) - how long it takes to collect receivables
    if data['Net sales'] > 0:
        dso = (data['Total Receivables'] / data['Net sales']) * 365
    else:
        dso = 0
    
    # Days Inventory Outstanding (DIO) - how long inventory is held
    if data['Cost of goods sold'] > 0:
        dio = (data['Inventory'] / data['Cost of goods sold']) * 365
    else:
        dio = 0
    
    # Days Payables Outstanding (DPO) - how long to pay suppliers (estimated)
    # Estimate it as 30% of COGS
    estimated_accounts_payable = data['Cost of goods sold'] * 0.3
    if data['Cost of goods sold'] > 0:
        dpo = (estimated_accounts_payable / data['Cost of goods sold']) * 365
    else:
        dpo = 0
    
    # Cash Conversion Cycle
    cash_conversion_cycle = dso + dio - dpo
    
    # Project cash flows
    initial_cash = data['Current assets'] * 0.2 
    
    # Create monthly projections
    months = list(range(1, projection_months + 1))
    cash_balance = [initial_cash]
    
    # Simple projection assuming consistent monthly cash flow
    for i in range(projection_months):
        next_balance = cash_balance[-1] + current_monthly_cash_flow
        cash_balance.append(next_balance)
    
    # Remove the initial value which is just the starting point
    cash_balance = cash_balance[1:]
    
    # Calculate working capital metrics
    current_ratio = ratios['Current Ratio']
    quick_ratio = ratios['Quick Ratio']
    
    working_capital = data['Current assets'] - data['Total Current Liabilities']
    working_capital_to_total_assets = working_capital / max(data['Total assets'], 1)
    
    # Return projections and metrics
    return {
        "months": months,
        "projected_cash_balance": cash_balance,
        "initial_cash": initial_cash,
        "monthly_cash_flow": current_monthly_cash_flow,
        "working_capital": working_capital,
        "working_capital_to_total_assets": working_capital_to_total_assets,
        "cash_conversion_cycle": cash_conversion_cycle,
        "dso": dso,
        "dio": dio,
        "dpo": dpo,
        "current_ratio": current_ratio,
        "quick_ratio": quick_ratio
    }

# Cash Flow Visualizations
def create_cash_flow_visualizations(cash_flow_projections):
    """ Create visualizations for cash flow projections. """

    # Cash flow projection chart
    months = cash_flow_projections["months"]
    cash_balance = cash_flow_projections["projected_cash_balance"]
    
    # Create line chart for cash balance projection
    cash_projection_fig = go.Figure()
    
    # Add the cash balance line
    cash_projection_fig.add_trace(go.Scatter(
        x=months, 
        y=cash_balance,
        mode='lines+markers',
        name='Projected Cash Balance',
        line=dict(color='blue', width=2)
    ))
    
    # Add a horizontal line for the initial cash
    cash_projection_fig.add_trace(go.Scatter(
        x=[1, max(months)],
        y=[cash_flow_projections["initial_cash"], cash_flow_projections["initial_cash"]],
        mode='lines',
        name='Initial Cash Balance',
        line=dict(color='red', width=1, dash='dash')
    ))
    
    cash_projection_fig.update_layout(
        title="12-Month Cash Balance Projection",
        xaxis_title="Month",
        yaxis_title="Cash Balance ($)",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        height=400
    )
    
    # Cash Conversion Cycle visualization
    ccc_fig = go.Figure()
    
    ccc_fig.add_trace(go.Bar(
        x=['Days Sales Outstanding', 'Days Inventory Outstanding', 'Days Payables Outstanding'],
        y=[cash_flow_projections["dso"], cash_flow_projections["dio"], -cash_flow_projections["dpo"]],
        marker_color=['blue', 'green', 'red']
    ))
    
    ccc_fig.update_layout(
        title="Cash Conversion Cycle Components",
        xaxis_title="Metric",
        yaxis_title="Days",
        height=400
    )
    
    # Working Capital Gauge Chart
    wc_fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=cash_flow_projections["working_capital_to_total_assets"] * 100,
        title={"text": "Working Capital to Total Assets (%)"},
        domain={"x": [0, 1], "y": [0, 1]},
        gauge={
            "axis": {"range": [0, 50]},
            "bar": {"color": "darkblue"},
            "steps": [
                {"range": [0, 15], "color": "red"},
                {"range": [15, 30], "color": "orange"},
                {"range": [30, 50], "color": "green"},
            ],
            "threshold": {
                "line": {"color": "black", "width": 4},
                "thickness": 0.75,
                "value": cash_flow_projections["working_capital_to_total_assets"] * 100,
            },
        },
    ))
    
    wc_fig.update_layout(height=300)
    
    return {
        "cash_projection": cash_projection_fig,
        "cash_conversion_cycle": ccc_fig,
        "working_capital_gauge": wc_fig
    }

# Main application
def main():
    st.title("Corporate Bankruptcy Risk Predictor")
    
    # Load model
    model, scaler = load_model()
    
    # Create tabs for input and analysis
    tab1, tab2 = st.tabs(["Company Information", "About"])
    
    with tab1:
        
        st.header("Company Financial Information")
        st.markdown("Enter the company's financial data to analyze bankruptcy risk.")
        
        # Import Section
        with st.expander("Import Financial Data from Excel", expanded=False):
            st.markdown("Upload your completed Excel template to automatically fill the financial data form.")
            
            col1, col2 = st.columns([2, 1])
            
            
            uploaded_file = st.file_uploader("Choose Excel template", type=["xlsx"], help="Upload the Excel template with your financial data", key="excel_uploader")
            
            if uploaded_file is not None:
                if st.button("Import Data"):
                    with st.spinner("Importing financial data..."):
                        financial_data = import_excel_template(uploaded_file)
                        
                        if financial_data:
                            # Set session state variables to populate the form fields
                            for session_key, value in financial_data.items():
                                if session_key in st.session_state:
                                    st.session_state[session_key] = value
                            
                            # Success message
                            st.success(f"Successfully imported {len(financial_data)} financial data points. The form has been updated.")
                        else:
                            st.error("No valid financial data found in the template.")

            st.markdown("""  
            Download this Excel template to prepare your financial data.
            """)
            
            excel_data = create_excel_template()
            st.download_button(
                label="Download Excel Template",
                data=excel_data,
                file_name="bankruptcy_predictor_template.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="download_template_top"
            )

        # State to track if analysis has been done
        if 'analyzed' not in st.session_state:
          st.session_state.analyzed = False
              
        # Expandable sections for financial inputs
        with st.expander("Enter Financial Data Manually", expanded=False):
            # CSS to reduce input field width and add column separation
            st.markdown("""
            <style>
            input[type="number"] {
                width: 160px !important;
            }
            .financial-column {
                border-right: 1px solid #e6e6e6;
                padding-right: 15px;
                padding-left: 15px;
            }
            .financial-column-last {
                padding-left: 15px;
            }
            </style>
            """, unsafe_allow_html=True)
            
            # Container for the three columns with clear separation
            fin_container = st.container()
            
            # Create three columns for the different financial metric categories
            col1, col2, col3 = fin_container.columns([1, 1, 1])
            
            with col1:
              st.markdown('<div class="financial-column">', unsafe_allow_html=True)
              st.subheader("Assets & Revenue")
              current_assets = st.number_input("Current Assets ($)", min_value=0.0, format="%.2f", key="curr_assets")
              total_assets = st.number_input("Total Assets ($)", min_value=0.0, format="%.2f", key="total_assets")
              inventory = st.number_input("Inventory ($)", min_value=0.0, format="%.2f", key="inventory")
              total_receivables = st.number_input("Total Receivables ($)", min_value=0.0, format="%.2f", key="receivables")
              market_value = st.number_input("Market Value ($)", min_value=0.0, format="%.2f", key="market_value")
              total_revenue = st.number_input("Total Revenue ($)", min_value=0.0, format="%.2f", key="total_revenue")
              net_sales = st.number_input("Net Sales ($)", min_value=0.0, format="%.2f", key="net_sales")
              st.markdown('</div>', unsafe_allow_html=True)

            # Liabilities & Expenses column
            with col2:
                st.markdown('<div class="financial-column">', unsafe_allow_html=True)
                st.subheader("Liabilities & Expenses")
                total_liabilities = st.number_input("Total Liabilities ($)", min_value=0.0, format="%.2f", key="total_liab")
                total_current_liabilities = st.number_input("Total Current Liabilities ($)", min_value=0.0, format="%.2f", key="curr_liab")
                total_long_term_debt = st.number_input("Total Long-term Debt ($)", min_value=0.0, format="%.2f", key="lt_debt")
                total_operating_expenses = st.number_input("Total Operating Expenses ($)", min_value=0.0, format="%.2f", key="op_expenses")
                cogs = st.number_input("Cost of Goods Sold ($)", min_value=0.0, format="%.2f", key="cogs")
                st.markdown('</div>', unsafe_allow_html=True)

            # Profitability Metrics column
            with col3:
                st.markdown('<div class="financial-column-last">', unsafe_allow_html=True)
                st.subheader("Profitability Metrics")
                net_income = st.number_input("Net Income ($)", format="%.2f", key="net_income")
                ebitda = st.number_input("EBITDA ($)", format="%.2f", key="ebitda")
                ebit = st.number_input("EBIT ($)", format="%.2f", key="ebit")
                gross_profit = st.number_input("Gross Profit ($)", format="%.2f", key="gross_profit")
                retained_earnings = st.number_input("Retained Earnings ($)", format="%.2f", key="retained")
                depreciation_amortization = st.number_input("Depreciation and Amortization ($)", min_value=0.0, format="%.2f", key="dep_amort")
                st.markdown('</div>', unsafe_allow_html=True)
        
        # Create a dictionary of all inputs
        data = {
            'Current assets': current_assets,
            'Cost of goods sold': cogs,
            'Depreciation and amortization': depreciation_amortization,
            'EBITDA': ebitda,
            'Inventory': inventory,
            'Net Income': net_income,
            'Total Receivables': total_receivables,
            'Market value': market_value,
            'Net sales': net_sales,
            'Total assets': total_assets,
            'Total Long-term debt': total_long_term_debt,
            'EBIT': ebit,
            'Gross Profit': gross_profit,
            'Total Current Liabilities': total_current_liabilities,
            'Retained Earnings': retained_earnings,
            'Total Revenue': total_revenue,
            'Total Liabilities': total_liabilities,
            'Total Operating Expenses': total_operating_expenses
        }
        
        # Button to analyze data
        if st.button("Analyze Bankruptcy Risk"):
            # Show loading spinner
            with st.spinner("Analyzing financial data..."):
                # Make prediction
                prediction, probability = predict_bankruptcy(data, model, scaler)
                
                # Store results in session state
                st.session_state.data = data
                st.session_state.prediction = prediction
                st.session_state.probability = probability
                st.session_state.analyzed = True
            
            # Success message
            st.success("Analysis complete!")
        
        # Show analysis if it has been performed
        if st.session_state.analyzed:
            # Create a divider
            st.markdown("---")
            st.header("Bankruptcy Risk Analysis")
            
            # Display input data in table format
            st.subheader("Input Data Summary")
            
            # Create tables for each category
            input_tables = create_input_table(data)
            
            # Display tables in columns
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("##### Assets")
                st.table(input_tables["Assets"])
                st.markdown("##### Liabilities")
                st.table(input_tables["Liabilities"])
            
            with col2:
                st.markdown("##### Revenue & Expenses")
                st.table(input_tables["Revenue & Expenses"])
                st.markdown("##### Profitability")
                st.table(input_tables["Profitability"])
            
            # Retrieve prediction data
            prediction = st.session_state.prediction
            probability = st.session_state.probability
            
            # Calculate financial ratios
            ratios = calculate_financial_ratios(data)
            
            # Get risk factors and assessment
            risk_factors, risk_assessment = assess_risk_factors(data, ratios, probability)
            
            # Display analytics in a structured layout
            st.subheader("Bankruptcy Risk Analysis")
            
            # Main prediction and analytics in columns
            col1, col2 = st.columns([3, 2])
            
            with col1:
                # Prediction result with gauge chart
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=probability[1] * 100,
                    title={"text": "Bankruptcy Risk"},
                    domain={"x": [0, 1], "y": [0, 1]},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "darkgray"},
                        "steps": [
                            {"range": [0, 30], "color": "green"},
                            {"range": [30, 70], "color": "orange"},
                            {"range": [70, 100], "color": "red"},
                        ],
                        "threshold": {
                            "line": {"color": "red", "width": 4},
                            "thickness": 0.75,
                            "value": probability[1] * 100,
                        },
                    },
                ))
                
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
                
                # Risk assessment text
                st.markdown(f"**Assessment:** {risk_assessment}")

            with col2:
                # Financial health indicators
                st.subheader("Key Financial Ratios")
                
                # Create a function to display ratio with color
                def display_ratio(label, value, benchmark, higher_is_better=True):
                    if isinstance(value, float):
                        if higher_is_better:
                            color = "green" if value >= benchmark else "red"
                        else:
                            color = "green" if value <= benchmark else "red"
                        st.markdown(f"**{label}:** <span style='color:{color}'>{value:.2f}</span> (Benchmark: {benchmark})", unsafe_allow_html=True)
                    else:
                        st.markdown(f"**{label}:** {value} (Benchmark: {benchmark})")
                
                # Display ratios
                display_ratio("Current Ratio", ratios['Current Ratio'], 1.5, True)
                display_ratio("Quick Ratio", ratios['Quick Ratio'], 1.0, True)
                display_ratio("Return on Assets", ratios['ROA'], 0.05, True)
                display_ratio("Profit Margin", ratios['Profit Margin'], 0.03, True)
                display_ratio("Debt to Equity", ratios['Debt to Equity'], 2.0, False)
                display_ratio("Interest Coverage", ratios['Interest Coverage'], 2.0, True)
                
                # Risk factors
                st.subheader("Risk Factors")
                if not risk_factors:
                    st.success("No significant risk factors identified.")
                else:
                    for factor in risk_factors:
                        color = "red" if factor["severity"] == "High" else "orange"
                        st.markdown(f"**{factor['factor']}** - <span style='color:{color}'>{factor['severity']} Risk</span>", unsafe_allow_html=True)
                        st.markdown(f"Value: {factor['value']} (Benchmark: {factor['benchmark']})")
                        st.markdown(f"_{factor['explanation']}_")
                        st.markdown("---")
            
            # Feature importance
            st.subheader("Feature Importance")
            importance = get_feature_importance(data, model, scaler)
            top_importance = importance[:6]  # Show top 6 features
            
            # Create bar chart for feature importance
            feature_names = [item[0] for item in top_importance]
            importance_values = [item[1] for item in top_importance]
            
            fig = px.bar(
                x=importance_values,
                y=feature_names,
                orientation='h',
                labels={"x": "Importance", "y": "Feature"},
                title="Top Features Affecting Bankruptcy Risk"
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            # Cash Flow Analysis
            st.markdown("---")
            st.subheader("Cash Flow Projection and Working Capital Analysis")

            # Generate cash flow projections
            cash_flow_data = project_cash_flows(data, ratios)

            # Create visualizations
            cash_flow_viz = create_cash_flow_visualizations(cash_flow_data)

            # Display visualizations in a layout
            col1, col2 = st.columns(2)

            with col1:
                st.plotly_chart(cash_flow_viz["cash_projection"], use_container_width=True)
                
                # Cash flow metrics
                st.markdown("##### Cash Flow Metrics")
                st.markdown(f"**Initial Cash Balance:** ${cash_flow_data['initial_cash']:,.2f}")
                st.markdown(f"**Monthly Cash Flow:** ${cash_flow_data['monthly_cash_flow']:,.2f}")
                st.markdown(f"**12-Month Cash Position:** ${cash_flow_data['projected_cash_balance'][-1]:,.2f}")
                
                # Cash flow health assessment
                if cash_flow_data['monthly_cash_flow'] <= 0:
                    st.error("⚠️ Negative monthly cash flow detected. Immediate action required.")
                elif cash_flow_data['projected_cash_balance'][-1] < cash_flow_data['initial_cash']:
                    st.warning("⚠️ Cash position declining over time. Review operations to improve cash flow.")
                else:
                    st.success("✅ Positive cash flow trend. Continue monitoring and optimizing working capital.")

            with col2:
                # Working capital metrics
                st.markdown("##### Working Capital Metrics")
                st.plotly_chart(cash_flow_viz["working_capital_gauge"], use_container_width=True)
                
                # Working capital values
                st.markdown(f"**Working Capital:** ${cash_flow_data['working_capital']:,.2f}")
                working_cap_percent = cash_flow_data['working_capital_to_total_assets'] * 100
                st.markdown(f"**Working Capital to Total Assets:** {working_cap_percent:.2f}%")
                
                # Cash conversion cycle
                st.markdown("##### Cash Conversion Cycle")
                st.markdown(f"**Cash Conversion Cycle:** {cash_flow_data['cash_conversion_cycle']:.1f} days")
                st.markdown(f"**Days Sales Outstanding:** {cash_flow_data['dso']:.1f} days")
                st.markdown(f"**Days Inventory Outstanding:** {cash_flow_data['dio']:.1f} days")
                st.markdown(f"**Days Payables Outstanding:** {cash_flow_data['dpo']:.1f} days")

            # Cash conversion cycle visualization
            st.plotly_chart(cash_flow_viz["cash_conversion_cycle"], use_container_width=True)

            # Cash flow optimization recommendations
            st.subheader("Cash Flow Optimization Recommendations")

            # Generate recommendations based on cash flow metrics
            recommendations = []

            if cash_flow_data['dso'] > 45:
                recommendations.append({
                    "area": "Accounts Receivable",
                    "recommendation": "Implement stricter credit policies or offer early payment incentives to reduce Days Sales Outstanding.",
                    "potential_impact": "Reduce DSO by 15-30 days, improving cash position."
                })

            if cash_flow_data['dio'] > 60:
                recommendations.append({
                    "area": "Inventory Management",
                    "recommendation": "Optimize inventory levels through better forecasting and just-in-time ordering.",
                    "potential_impact": "Reduce inventory carrying costs and free up working capital."
                })

            if cash_flow_data['dpo'] < 30:
                recommendations.append({
                    "area": "Accounts Payable",
                    "recommendation": "Negotiate longer payment terms with suppliers or take advantage of full payment terms.",
                    "potential_impact": "Increase DPO to improve cash flow without incurring additional costs."
                })

            if cash_flow_data['working_capital_to_total_assets'] < 0.15:
                recommendations.append({
                    "area": "Working Capital",
                    "recommendation": "Seek additional short-term financing or reduce current liabilities to improve working capital position.",
                    "potential_impact": "Strengthen liquidity and reduce bankruptcy risk."
                })

            # Check if there is any recommendations
            if not recommendations:
                recommendations.append({
                    "area": "Cash Management",
                    "recommendation": "Continue current cash management practices, which appear effective.",
                    "potential_impact": "Maintain strong cash position and working capital efficiency."
                })

            # Display recommendations
            for rec in recommendations:
                st.markdown(f"**{rec['area']}**: {rec['recommendation']}")
                st.markdown(f"*Potential Impact:* {rec['potential_impact']}")
                st.markdown("---")
            
            # Recommendations section
            st.subheader("Bankruptcy Risk Recommendations")
            if prediction == 1:
                st.error("⚠️ High bankruptcy risk detected. Immediate action recommended.")
                st.markdown("""
                1. **Restructure debt** to improve cash flow
                2. **Reduce operating expenses** to improve profitability
                3. **Consider selling non-essential assets** to increase liquidity
                4. **Seek professional financial advice** for bankruptcy protection options
                """)
            elif probability[1] > 0.3:
                st.warning("⚠️ Moderate bankruptcy risk detected. Monitor carefully.")
                st.markdown("""
                1. **Improve cash flow management** to enhance liquidity
                2. **Review cost structure** to identify potential savings
                3. **Develop strategies** to increase revenue and profitability
                4. **Consider refinancing** high-interest debt
                """)
            else:
                st.success("✅ Low bankruptcy risk detected. Continue good practices.")
                st.markdown("""
                1. **Maintain current financial discipline**
                2. **Consider growth opportunities** that leverage your strong position
                3. **Monitor industry trends** to stay ahead of potential risks
                4. **Review financial strategy quarterly** to ensure continued stability
                """)
    
    with tab2:
        st.header("About This Tool")
        st.markdown("""
        ### Bankruptcy Risk Predictor
        
        This tool uses machine learning to analyze company financial data and predict the likelihood of bankruptcy within the next year.
        The model considers multiple financial metrics and provides detailed explanations of the factors influencing the prediction.
        
        #### How It Works
        
        1. **Data Input**: Enter your company's financial information
        2. **AI Analysis**: Our machine learning model analyzes the data
        3. **Risk Assessment**: View your bankruptcy risk and contributing factors
        4. **Recommendations**: Receive tailored recommendations based on your financial situation
        
        #### Data Privacy
        
        All financial data you enter is processed locally in your browser session and is not stored on any servers.
        """)

if __name__ == "__main__":
    main()


    