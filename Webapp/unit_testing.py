import unittest
import pandas as pd
import numpy as np
import io
import sys
import os
import pickle
from unittest.mock import patch, MagicMock, mock_open

# Mock to avoid dependency issues
sys.modules['streamlit'] = MagicMock()
sys.modules['plotly'] = MagicMock()
sys.modules['plotly.express'] = MagicMock()
sys.modules['plotly.graph_objects'] = MagicMock()
sys.modules['shap'] = MagicMock()

# Try importing the modules
try:
    import index as bankruptcy_app
except ImportError:
    print("Import Error.")
    sys.exit(1)

class TestBankruptcyApp(unittest.TestCase):
    
    def setUp(self):
        """Set up test data and mocks."""
        # Sample financial data for testing

        self.sample_data = {
            'Current assets': 1000000,
            'Cost of goods sold': 900000,
            'Depreciation and amortization': 100000,
            'EBITDA': 600000,
            'Inventory': 250000,
            'Net Income': 400000,
            'Total Receivables': 300000,
            'Market value': 7000000,
            'Net sales': 1800000,
            'Total assets': 5000000,
            'Total Long-term debt': 1700000,
            'EBIT': 500000,
            'Gross Profit': 1100000,
            'Total Current Liabilities': 800000,
            'Retained Earnings': 1000000,
            'Total Revenue': 2000000,
            'Total Liabilities': 2500000,
            'Total Operating Expenses': 1200000
        }
        
        # Expected financial ratios calculated from the sample data
        self.expected_ratios = {
            'Current Ratio': 1.25,  
            'Quick Ratio': 0.9375,  
            'ROA': 0.08,  
            'Profit Margin': 0.2, 
            'Debt to Equity': 1.0,
            'Interest Coverage': 5.88
        }

    def test_create_excel_template(self):
        """Test the Excel template creation function."""
        excel_data = bankruptcy_app.create_excel_template()
        
        # Verify that data is not empty
        self.assertIsNotNone(excel_data)
        self.assertGreater(len(excel_data), 0)
        
        # Try to read the Excel data to ensure it's valid
        try:
            df = pd.read_excel(io.BytesIO(excel_data))
            # Check that the dataframe contains some data
            self.assertFalse(df.empty)
        except Exception as e:
            self.fail(f"Could not read Excel data: {str(e)}")
    
    def test_calculate_financial_ratios(self):
        """Test the calculation of financial ratios."""
        ratios = bankruptcy_app.calculate_financial_ratios(self.sample_data)
        
        # Check the calculated ratios against expected values
        self.assertAlmostEqual(ratios['Current Ratio'], self.expected_ratios['Current Ratio'], places=2)
        self.assertAlmostEqual(ratios['Quick Ratio'], self.expected_ratios['Quick Ratio'], places=2)
        self.assertAlmostEqual(ratios['ROA'], self.expected_ratios['ROA'], places=2)
        self.assertAlmostEqual(ratios['Profit Margin'], self.expected_ratios['Profit Margin'], places=2)
        self.assertAlmostEqual(ratios['Debt to Equity'], self.expected_ratios['Debt to Equity'], places=2)
        self.assertAlmostEqual(ratios['Interest Coverage'], self.expected_ratios['Interest Coverage'], places=2)
    
    def test_safe_divide(self):
        """Test the safe divide function."""
        # Test normal division
        self.assertEqual(bankruptcy_app.safe_divide(10, 2), 5)

        # Test division by zero
        self.assertEqual(bankruptcy_app.safe_divide(10, 0), 0)

        # Test division with zero numerator
        self.assertEqual(bankruptcy_app.safe_divide(0, 5), 0)
    
    def test_rescale_probability(self):
        """Test rescaling probabilities."""
        # Test min value
        self.assertAlmostEqual(bankruptcy_app.rescale_probability(0.01), 0.01, places=2)
        
        # Test max value
        self.assertAlmostEqual(bankruptcy_app.rescale_probability(0.40), 0.90, places=2)
        
        # Test a middle value
        middle_prob = bankruptcy_app.rescale_probability(0.20)
        self.assertGreater(middle_prob, 0.01)
        self.assertLess(middle_prob, 0.99)
    
    def test_create_default_importance_dict(self):
        """Test creating the default importance dictionary."""
        importance_dict = bankruptcy_app.create_default_importance_dict()
        
        # Check that the dictionary has the expected keys
        expected_keys = [
            'Net Income', 'EBITDA', 'Total assets', 'Total Liabilities',
            'Current assets', 'Total Current Liabilities', 'Total Long-term debt'
        ]
        for key in expected_keys:
            self.assertIn(key, importance_dict)
        
        # Check that values are reasonable
        for value in importance_dict.values():
            self.assertGreater(value, 0)
            self.assertLessEqual(value, 0.5)  # No single factor should dominate completely
    
    @patch('index.joblib.load')
    @patch('index.os.path.exists')  
    @patch('builtins.open', new_callable=mock_open, read_data=pickle.dumps({'threshold': 0.7, 'feature_names': ['feature1']}))
    def test_load_model(self, mock_file, mock_exists, mock_joblib_load):
        """Test loading the model and scaler."""
        # Set up mocks
        mock_model = MagicMock()
        mock_scaler = MagicMock()
        mock_joblib_load.side_effect = [mock_model, mock_scaler]
        mock_exists.return_value = True
        
        # Mock pickle.load
        with patch('index.pickle.load', return_value={'threshold': 0.7, 'feature_names': ['feature1']}):
            # Call the function
            model, scaler = bankruptcy_app.load_model()
        
        # Check results
        self.assertEqual(model, mock_model)
        self.assertEqual(scaler, mock_scaler)
        self.assertEqual(model.threshold, 0.7)
        self.assertEqual(model.feature_names, ['feature1'])
    
    @patch('index.load_model')
    def test_predict_bankruptcy(self, mock_load_model):
        """Test the bankruptcy prediction function."""
        # Create mocks for model and scaler
        mock_model = MagicMock()
        mock_scaler = MagicMock()
        
        # Configure mock model's predict and predict_proba methods
        mock_model.predict.return_value = np.array([1])  # Predict bankruptcy
        mock_model.predict_proba.return_value = np.array([[0.2, 0.8]])  # 80% probability of bankruptcy
        
        # Configure mock scaler's transform method
        mock_scaler.transform.return_value = np.array([[1, 2, 3]])
        
        # Set up the load_model mock to return our mocks
        mock_load_model.return_value = (mock_model, mock_scaler)
        
        # Call the function
        with patch('index.rescale_probability', return_value=0.8):  # Mock the rescale_probability function
            prediction, probability = bankruptcy_app.predict_bankruptcy(self.sample_data, mock_model, mock_scaler)
        
        # Check the results
        self.assertEqual(probability[1], 0.8)  # Should have 80% probability
        
        # Verify the calls to the model and scaler
        mock_scaler.transform.assert_called_once()
        mock_model.predict.assert_called_once()
        mock_model.predict_proba.assert_called_once()
    
    def test_get_feature_importance(self):
        """Test the feature importance generation."""
        # Create a mock model with feature_importances_
        mock_model = MagicMock()
        mock_model.feature_importances_ = np.array([0.1, 0.2, 0.3, 0.05, 0.05, 0.1, 0.1, 0.1])
        
        mock_scaler = MagicMock()
        
        # Call the function
        importance = bankruptcy_app.get_feature_importance(self.sample_data, mock_model, mock_scaler)
        
        # Check that there is a list of tuples with feature names and importances
        self.assertIsInstance(importance, list)
        self.assertGreater(len(importance), 0)
        self.assertIsInstance(importance[0], tuple)
        self.assertEqual(len(importance[0]), 2)  # (feature_name, importance)
        
        # Test with a model that doesn't have feature_importances_
        mock_model_no_importance = MagicMock()
        mock_model_no_importance.feature_importances_ = None
        
        # Call the function again
        importance_default = bankruptcy_app.get_feature_importance(self.sample_data, mock_model_no_importance, mock_scaler)
        
        # Should fall back to default importances
        self.assertIsInstance(importance_default, list)
        self.assertGreater(len(importance_default), 0)
    
    def test_assess_risk_factors(self):
        """Test assessing risk factors."""
        # Test with high-risk data
        high_risk_ratios = {
            'Current Ratio': 0.9,
            'Quick Ratio': 0.7,
            'ROA': -0.02,
            'Profit Margin': -0.05,
            'Debt to Equity': 4.0,
            'Interest Coverage': 0.8
        }
        high_risk_data = self.sample_data.copy()
        high_risk_data['EBITDA'] = -100000
        high_risk_probability = [0.1, 0.9]
        
        risk_factors, assessment = bankruptcy_app.assess_risk_factors(high_risk_data, high_risk_ratios, high_risk_probability)
        
        # Check that risk factors were identified
        self.assertGreater(len(risk_factors), 0)
        # Check assessment text
        self.assertIn("High risk", assessment)
        
        # Test with low-risk data
        low_risk_ratios = {
            'Current Ratio': 2.5,
            'Quick Ratio': 2.0,
            'ROA': 0.15,
            'Profit Margin': 0.2,
            'Debt to Equity': 0.5,
            'Interest Coverage': 10.0
        }
        low_risk_probability = [0.9, 0.1]
        
        risk_factors, assessment = bankruptcy_app.assess_risk_factors(self.sample_data, low_risk_ratios, low_risk_probability)
        
        # Check assessment text
        self.assertIn("Low risk", assessment)
    
    def test_create_input_table(self):
        """Test creating input table."""
        dfs = bankruptcy_app.create_input_table(self.sample_data)
        
        # Check that the dictionaries contain the expected data
        self.assertIn("Assets", dfs)
        self.assertIn("Liabilities", dfs)
        self.assertIn("Revenue & Expenses", dfs)
        self.assertIn("Profitability", dfs)
        
        # Check some values
        assets_df = dfs["Assets"]
        self.assertIn("Current assets", assets_df["Metric"].values)
        self.assertIn("Total assets", assets_df["Metric"].values)
        
        # Check that values are formatted as currency
        for df_name in dfs:
            values = dfs[df_name]["Value"].values
            self.assertTrue(any('$' in str(val) for val in values), f"Currency formatting missing in {df_name}")
    
    def test_project_cash_flows(self):
        """Test projecting cash flows."""
        cash_flow_data = bankruptcy_app.project_cash_flows(self.sample_data, self.expected_ratios)
        
        # Check that the cash flow data has the expected keys
        expected_keys = ['months', 'projected_cash_balance', 'initial_cash', 'monthly_cash_flow',
                         'working_capital', 'working_capital_to_total_assets', 'cash_conversion_cycle',
                         'dso', 'dio', 'dpo', 'current_ratio', 'quick_ratio']
        for key in expected_keys:
            self.assertIn(key, cash_flow_data)
        
        # Check that there are 12 months in the projection
        self.assertEqual(len(cash_flow_data['months']), 12)
        self.assertEqual(len(cash_flow_data['projected_cash_balance']), 12)
        
        # Check initial cash is 20% of current assets
        self.assertAlmostEqual(cash_flow_data['initial_cash'], self.sample_data['Current assets'] * 0.2, places=2)
        
        # Check that working capital is calculated correctly
        expected_working_capital = self.sample_data['Current assets'] - self.sample_data['Total Current Liabilities']
        self.assertAlmostEqual(cash_flow_data['working_capital'], expected_working_capital, places=2)
        
        # Check that current_ratio matches the input ratio
        self.assertEqual(cash_flow_data['current_ratio'], self.expected_ratios['Current Ratio'])
        
        # Check that each month's cash balance builds on the previous month
        for i in range(1, len(cash_flow_data['projected_cash_balance'])):
            expected_balance = cash_flow_data['projected_cash_balance'][i-1] + cash_flow_data['monthly_cash_flow']
            self.assertAlmostEqual(cash_flow_data['projected_cash_balance'][i], expected_balance, places=2)

if __name__ == '__main__':
    unittest.main()