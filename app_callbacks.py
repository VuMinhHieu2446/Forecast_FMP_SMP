
# --- START OF FILE app_callbacks.py ---

import dash
from dash import dcc, html, Input, Output, State, dash_table
import plotly.graph_objs as go
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error
from sklearn.preprocessing import PolynomialFeatures, MinMaxScaler
from sklearn.impute import SimpleImputer  # Để xử lý NaN
import base64
import io
from datetime import datetime, timedelta
import traceback  # For detailed error logging
import os  # For checking model file existence
import json  # For loading feature list

# --- LSTM and GPR Specific Imports ---
try:
    from keras.models import Sequential, load_model
    from keras.layers import LSTM, Dense
    KERAS_AVAILABLE = True
except ImportError:
    print("WARNING (Callbacks): Keras/TensorFlow not found. LSTM model logic will be unavailable.")
    Sequential, LSTM, Dense, load_model = None, None, None, None
    KERAS_AVAILABLE = False

# Import for GPR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, RationalQuadratic
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from joblib import load

class AppCallbacks:
    def __init__(self, app):
        """
        Manages all callbacks for the Dash application.

        Args:
            app (dash.Dash): The Dash app instance.
        """
        self.app = app
        self.register_all_callbacks()

    def register_all_callbacks(self):
        """
        Wires up all callback functions to the app instance.
        """
        self.app.callback(
            [Output('stored-data-main', 'data'), Output('status-label', 'children'),
             Output('predict-button', 'disabled'), Output('date-range-picker-main', 'start_date'),
             Output('date-range-picker-main', 'end_date'), Output('statistics-display', 'value'),
             Output('series-selector-main', 'options'), Output('series-selector-main', 'value'),
             Output('predict-series-selector', 'options'), Output('predict-series-selector', 'value')],
            [Input('upload-data-button', 'contents')], [State('upload-data-button', 'filename')]
        )(self.update_data_on_upload)

        self.app.callback(
            Output('filtered-data-main', 'data'),
            [Input('stored-data-main', 'data'), Input('date-range-picker-main', 'start_date'), Input('date-range-picker-main', 'end_date')]
        )(self.filter_data_by_date_picker)

        self.app.callback(
            [Output('prediction-data-main', 'data'), Output('statistics-display', 'value', allow_duplicate=True), Output('export-button', 'disabled')],
            [Input('predict-button', 'n_clicks')],
            [State('filtered-data-main', 'data'), State('stored-data-main', 'data'),
             State('forecast-days-input', 'value'), State('model-selector', 'value'),
             State('statistics-display', 'value'), State('predict-series-selector', 'value')],
            prevent_initial_call=True
        )(self.make_prediction_multi_series)

        self.app.callback(
            Output('load-time-chart', 'figure'),
            [Input('prediction-data-main', 'data'), Input('filtered-data-main', 'data'),
             Input('stored-data-main', 'data'), Input('series-selector-main', 'value')]
        )(self.update_main_chart)

        self.app.callback(
            Output('forecast-results-table-container', 'children'),
            [Input('prediction-data-main', 'data')]
        )(self.update_forecast_results_display)

        self.app.callback(
            Output("download-results-main", "data"),
            [Input("export-button", "n_clicks")], [State("prediction-data-main", 'data')],
            prevent_initial_call=True
        )(self.export_prediction_results)

    # --- Helper Methods ---
    def build_load_figure(self, data_json, selected_display_series=['load']):
        fig = go.Figure()
        
        actual_series_styles = {
            'load': {'name': 'Load', 'color': 'blue'},
            'smp': {'name': 'SMP', 'color': 'orange'},
            'fmp': {'name': 'FMP', 'color': 'purple'},
        }
        predicted_series_styles = {
            'load': {'name': 'Load', 'fit_color': 'red'},
            'smp': {'name': 'SMP', 'fit_color': 'darkorange'},
            'fmp': {'name': 'FMP', 'fit_color': 'indigo'},
        }

        if data_json:
            try:
                df = pd.read_json(data_json, orient='split')
                if df.empty:
                    raise ValueError("Data is empty after reading from JSON.")
                
                df['datetime'] = pd.to_datetime(df['datetime'])

                historical_data_full = df[df.get('type') == 'historical'].copy() if 'type' in df.columns else df.copy()

                for series_key in selected_display_series:
                    # Plot Actual Data
                    if series_key in actual_series_styles:
                        style = actual_series_styles[series_key]
                        if not historical_data_full.empty and series_key in historical_data_full.columns and not historical_data_full[series_key].isnull().all():
                            fig.add_trace(go.Scatter(
                                x=historical_data_full['datetime'], y=historical_data_full[series_key],
                                mode='lines', name=f"Actual {style['name']}", line=dict(color=style['color'])
                            ))

                    # Plot Predicted Data (Model Fit only)
                    if series_key in predicted_series_styles:
                        pred_style = predicted_series_styles[series_key]
                        predicted_col_name = f"{series_key}_predicted"

                        if predicted_col_name in historical_data_full.columns and not historical_data_full[predicted_col_name].isnull().all():
                            fig.add_trace(go.Scatter(
                                x=historical_data_full['datetime'], y=historical_data_full[predicted_col_name],
                                mode='lines', name=f"Model Fit ({pred_style['name']})", line=dict(color=pred_style['fit_color'], dash='dash')
                            ))
                
                fig.update_layout(
                    title='Time Series Chart', xaxis_title='Time', yaxis_title='Value',
                    hovermode='x unified', template='plotly_white',
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                return fig
            except Exception as e:
                print(f"Error in build_load_figure: {e}")
                traceback.print_exc()

        fig.update_layout(title='No Data Loaded or Error in Visualization', xaxis_title='Time', yaxis_title='Value')
        return fig

    def update_data_on_upload(self, contents, filename):
        default_series_options = [{'label': 'Load', 'value': 'load', 'disabled': True}] 
        default_series_value = ['load'] if 'load' not in [opt['value'] for opt in default_series_options if opt.get('disabled')] else []

        if contents is not None:
            try:
                content_type, content_string = contents.split(',')
                decoded = base64.b64decode(content_string)
                df_excel = pd.read_excel(io.BytesIO(decoded), skiprows=2)

                required_dt_cols = ['nd_day', 'nd_month', 'nd_year', 'nd_hours', 'nd_minutes']
                if not all(col in df_excel.columns for col in required_dt_cols):
                    raise ValueError(f"Missing datetime columns: {', '.join(col for col in required_dt_cols if col not in df_excel.columns)}.")
                
                df_excel['datetime_str'] = (df_excel['nd_year'].astype(str) + '-' + df_excel['nd_month'].astype(str).str.zfill(2) + '-' + df_excel['nd_day'].astype(str).str.zfill(2) + ' ' + df_excel['nd_hours'].astype(str).str.zfill(2) + ':' + df_excel['nd_minutes'].astype(str).str.zfill(2) + ':00')
                df_excel['datetime'] = pd.to_datetime(df_excel['datetime_str'], errors='coerce')
                
                loaded_series_data_cols = []
                
                final_display_options = []
                final_predict_options = []
                initial_display_value = []
                initial_predict_value = []

                for series_config in [{'key': 'load', 'label': 'Load', 'mandatory': True}, 
                                      {'key': 'smp', 'label': 'SMP', 'mandatory': False}, 
                                      {'key': 'fmp', 'label': 'FMP', 'mandatory': False}]:
                    s_key = series_config['key']
                    s_label = series_config['label']
                    s_mandatory = series_config['mandatory']
                    
                    option_dict = {'label': s_label, 'value': s_key}
                    
                    if s_key in df_excel.columns:
                        df_excel[s_key] = pd.to_numeric(df_excel[s_key], errors='coerce')
                        if not df_excel[s_key].isnull().all():
                            option_dict['disabled'] = False
                            loaded_series_data_cols.append(s_key)
                            if s_key == 'load': 
                                initial_display_value.append(s_key)
                                initial_predict_value.append(s_key)
                            elif s_key in ['smp', 'fmp']: 
                                 initial_display_value.append(s_key)
                        else: 
                            if s_mandatory: raise ValueError(f"Mandatory column '{s_key}' is present but contains no valid data.")
                            option_dict['disabled'] = True
                    elif s_mandatory:
                        raise ValueError(f"Missing mandatory column: '{s_key}'.")
                    else: 
                        option_dict['disabled'] = True
                    
                    final_display_options.append(option_dict.copy())
                    pred_option_dict = option_dict.copy()
                    if s_key != 'load' and not pred_option_dict.get('disabled'):
                         pred_option_dict['disabled'] = False 
                    elif s_key != 'load' and pred_option_dict.get('disabled'):
                         pred_option_dict['disabled'] = True
                    final_predict_options.append(pred_option_dict)

                columns_to_keep = ['datetime'] + loaded_series_data_cols
                processed_df = df_excel[columns_to_keep].copy()
                
                required_cols_for_dropna = ['datetime']
                if 'load' in loaded_series_data_cols:
                    required_cols_for_dropna.append('load')
                
                processed_df.dropna(subset=required_cols_for_dropna, how='any', inplace=True)
                processed_df.sort_values('datetime', inplace=True, ignore_index=True)
                
                if processed_df.empty:
                    raise ValueError("No valid data after processing (datetime or critical series missing).")
                if 'load' in loaded_series_data_cols and processed_df['load'].isnull().all() and 'load' in initial_predict_value:
                    raise ValueError("Mandatory 'load' column has no valid numeric data after initial processing.")

                min_date_data, max_date_data = processed_df['datetime'].min(), processed_df['datetime'].max()
                status_msg = f"Loaded '{filename}' successfully: {len(processed_df)} rows, {len(loaded_series_data_cols)} series ({', '.join(loaded_series_data_cols)})."
                
                stats_text = f"File: {filename}\nRows: {len(processed_df)}\nDate Range: {min_date_data.strftime('%Y-%m-%d %H:%M')} to {max_date_data.strftime('%Y-%m-%d %H:%M')}\n"
                for col in loaded_series_data_cols:
                    series_data = processed_df[col].dropna()
                    stats_text += f"{col.upper()} - Min: {series_data.min():,.2f}, Max: {series_data.max():,.2f}, Mean: {series_data.mean():,.2f}, NaN: {processed_df[col].isna().sum()}\n"

                return (
                    processed_df.to_json(date_format='iso', orient='split'),
                    status_msg, False,
                    min_date_data.strftime('%Y-%m-%d'),
                    max_date_data.strftime('%Y-%m-%d'),
                    stats_text,
                    final_display_options, initial_display_value,
                    final_predict_options, initial_predict_value
                )
            except Exception as e:
                tb_str = traceback.format_exc()
                error_detail = f"Error loading file: {str(e)}\nTraceback:\n{tb_str}"
                print(error_detail)
                return (
                    None, f"Failed to load '{filename}': {str(e)}", True,
                    None, None,
                    f"Error: {str(e)}",
                    default_series_options, default_series_value,
                    default_series_options, default_series_value
                )
        return None, "Ready", True, None, None, "Load data to see statistics...", default_series_options, default_series_value, default_series_options, default_series_value

    def filter_data_by_date_picker(self, stored_data_json, start_date, end_date):
        if stored_data_json is None:
            return None
        try:
            df = pd.read_json(stored_data_json, orient='split')
            if df.empty:
                return None
            df['datetime'] = pd.to_datetime(df['datetime'])
            if start_date and end_date:
                mask = (df['datetime'] >= start_date) & (df['datetime'] <= end_date)
                filtered_df = df.loc[mask].copy()
                if filtered_df.empty:
                    return None
                return filtered_df.to_json(date_format='iso', orient='split')
            return stored_data_json
        except Exception as e:
            print(f"Error in filter_data_by_date_picker: {e}")
            traceback.print_exc()
            return None

    def make_prediction_multi_series(self, n_clicks, filtered_data_json, stored_data_json, forecast_days, model_type, stats_text, series_to_predict):
        if n_clicks is None or (filtered_data_json is None and stored_data_json is None):
            return None, stats_text, True
        
        try:
            data_json = filtered_data_json or stored_data_json
            df_full = pd.read_json(data_json, orient='split')
            if df_full.empty:
                raise ValueError("No data available for prediction.")
            
            df_full['datetime'] = pd.to_datetime(df_full['datetime'])
            df_full.sort_values('datetime', inplace=True, ignore_index=True)
            
            base_stats_text_part = stats_text
            model_perf_summary_text = "\n--- Model Performance ---\n"
            
            df_train_input = df_full.copy()
            if 'load' not in df_train_input.columns or df_train_input['load'].isnull().all():
                raise ValueError("Mandatory 'load' column is missing or contains no valid data.")
            
            if model_type == 'lstm' and not KERAS_AVAILABLE:
                raise ValueError("LSTM selected but Keras/TensorFlow is not installed.")
            
            if model_type == 'gpr':
                target_series_names = ['fmp', 'smp']
                df_hist_combined_predictions = df_train_input.copy()
                
                # Tái tạo đặc trưng từ predict.py
                def create_gpr_features(df, target_series_name):
                    df_out = df.copy()
                    n = len(df_out)
                    time_idx = np.arange(1, n + 1)
                    segment_length = 48
                    hour_of_day = ((time_idx - 1) // 2) % 24 + 1
                    time_in_day = ((time_idx - 1) % segment_length) + 1
                    df_out['hour_sin'] = np.sin(2 * np.pi * hour_of_day / 24)
                    df_out['hour_cos'] = np.cos(2 * np.pi * hour_of_day / 24)
                    df_out['daily_sin'] = np.sin(2 * np.pi * time_in_day / segment_length)
                    df_out['daily_cos'] = np.cos(2 * np.pi * time_in_day / segment_length)
                    df_out['lag_1'] = df_out[target_series_name].shift(1)
                    df_out['lag_24'] = df_out[target_series_name].shift(24)
                    df_out['rolling_mean'] = df_out[target_series_name].rolling(window=12).mean()
                    df_out['rolling_std'] = df_out[target_series_name].rolling(window=12).std()
                    df_out['load_lag'] = df_out['load'].shift(1)
                    df_out['load_smooth'] = df_out['load'].rolling(window=12).mean()
                    df_out['load_time_int'] = df_out['load'] * df_out['daily_sin']
                    return df_out
                
                all_features = ['load', 'hour_sin', 'hour_cos', 'daily_sin', 'daily_cos',
                                'lag_1', 'lag_24', 'rolling_mean', 'rolling_std',
                                'load_lag', 'load_smooth', 'load_time_int']
                
                for target_series_name in target_series_names:
                    if target_series_name not in df_train_input.columns or df_train_input[target_series_name].isnull().all():
                        model_perf_summary_text += f"Series '{target_series_name.upper()}': missing or contains no valid data. Skipped.\n"
                        continue
                    
                    # Tạo đặc trưng
                    df_train_input_featured = create_gpr_features(df_train_input, target_series_name)
                    
                    # Tải danh sách đặc trưng từ file JSON
                    gpr_features_file = f"gpr_features_{target_series_name}.json"
                    if not os.path.exists(gpr_features_file):
                        model_perf_summary_text += f"Series '{target_series_name.upper()}': GPR features file '{gpr_features_file}' not found. Please run predict.py.\n"
                        continue
                    
                    with open(gpr_features_file, 'r') as f:
                        final_features = json.load(f)
                    
                    # Kiểm tra xem tất cả đặc trưng cần thiết có trong all_features
                    if not all(f in all_features for f in final_features):
                        model_perf_summary_text += f"Series '{target_series_name.upper()}': Some required features {final_features} not found in available features {all_features}.\n"
                        continue
                    
                    # Tạo dữ liệu với các đặc trưng đã chọn
                    df_model_train = df_train_input_featured[['datetime', target_series_name] + final_features].dropna()
                    if len(df_model_train) < 48:
                        model_perf_summary_text += f"Series '{target_series_name.upper()}': Not enough data (found {len(df_model_train)}, need min 48).\n"
                        continue
                    
                    X_train = df_model_train[final_features].values
                    y_train = df_model_train[target_series_name].values
                    
                    # Sử dụng SimpleImputer để điền NaN trong X_train
                    imputer = SimpleImputer(strategy='mean')
                    X_train = imputer.fit_transform(X_train)
                    
                    # Tải mô hình GPR đã lưu
                    gpr_model_file = f"best_gpr_model_{target_series_name}.joblib"
                    if not os.path.exists(gpr_model_file):
                        model_perf_summary_text += f"Series '{target_series_name.upper()}': GPR model file '{gpr_model_file}' not found. Please run predict.py.\n"
                        continue
                    
                    model = load(gpr_model_file)
                    
                    # Dự đoán trên dữ liệu lịch sử (model fit)
                    hist_fit_predictions = model.predict(X_train)
                    df_hist_combined_predictions[f'{target_series_name}_predicted'] = np.nan
                    df_hist_combined_predictions.loc[df_model_train.index, f'{target_series_name}_predicted'] = hist_fit_predictions
                    
                    # Tính toán chỉ số hiệu suất trên 48 giá trị cuối
                    r2 = r2_score(y_train, hist_fit_predictions)
                    rmse = np.sqrt(mean_squared_error(y_train, hist_fit_predictions))
                    y_train_last_48 = y_train[-48:]
                    hist_fit_predictions_last_48 = hist_fit_predictions[-48:]
                    non_zero_mask = y_train_last_48 != 0
                    mape_str = "N/A"
                    if np.any(non_zero_mask):
                        mape = mean_absolute_percentage_error(y_train_last_48[non_zero_mask], hist_fit_predictions_last_48[non_zero_mask]) * 100
                        mape_str = f"{mape:.2f}%"
                    
                    model_perf_summary_text += f"Series '{target_series_name.upper()}': R²={r2:.3f}, RMSE={rmse:.2f}, MAPE (last 48 values)={mape_str}\n"
                
                df_hist_combined_predictions['type'] = 'historical'
                model_perf_summary_text += "--------------------------"
                
                updated_stats_text = f"{base_stats_text_part}{model_perf_summary_text}"
                return df_hist_combined_predictions.to_json(date_format='iso', orient='split'), updated_stats_text, False
            
            else:
                if model_type in ['linear', 'polynomial', 'ml_random_forest']:
                    series_to_predict = [s for s in series_to_predict if s in df_train_input.columns and not df_train_input[s].isnull().all()]
                    if not series_to_predict:
                        raise ValueError("No valid series selected for Sklearn model prediction.")
                
                def create_time_features(df):
                    df_out = df.copy()
                    df_out['time_numeric'] = (df_out['datetime'] - df_out['datetime'].min()).dt.total_seconds() / (24 * 3600)
                    df_out['hour'] = df_out['datetime'].dt.hour
                    df_out['day_of_week'] = df_out['datetime'].dt.dayofweek
                    df_out['month'] = df_out['datetime'].dt.month
                    return df_out
                
                df_train_input_featured = create_time_features(df_train_input)
                
                if model_type == 'time_series_regression':
                    features = ['time_numeric']
                else:
                    features = ['time_numeric', 'hour', 'day_of_week', 'month']
                
                df_hist_combined_predictions = df_train_input.copy()
                
                for target_series_name in series_to_predict:
                    if target_series_name not in df_train_input.columns or df_train_input[target_series_name].isnull().all():
                        model_perf_summary_text += f"Series '{target_series_name.upper()}': not in data or all NaNs. Skipped for Sklearn.\n"
                        continue
                    
                    df_model_train = df_train_input_featured[['datetime', target_series_name] + features].dropna(subset=[target_series_name] + features).copy()
                    if len(df_model_train) < 10: 
                        model_perf_summary_text += f"Series '{target_series_name.upper()}': Not enough data (found {len(df_model_train)}, need min 10). Skipped for Sklearn.\n"
                        continue

                    X_train = df_model_train[features]
                    y_train = df_model_train[target_series_name]
                    
                    if y_train.nunique() < 2:
                        model_perf_summary_text += f"Series '{target_series_name.upper()}': Skipped (constant value '{y_train.iloc[0]}' in training data).\n"
                        df_hist_combined_predictions[f'{target_series_name}_predicted'] = np.nan
                        continue
                    
                    poly_transformer = None
                    model = None 
                    if model_type == 'polynomial':
                        poly_transformer = PolynomialFeatures(degree=2, include_bias=False)
                        X_train_poly = poly_transformer.fit_transform(X_train)
                        model = LinearRegression().fit(X_train_poly, y_train)
                        hist_fit_predictions = model.predict(X_train_poly)
                    elif model_type == 'ml_random_forest':
                        model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1).fit(X_train, y_train)
                        hist_fit_predictions = model.predict(X_train)
                    else: 
                        model = LinearRegression().fit(X_train, y_train)
                        hist_fit_predictions = model.predict(X_train)
                    
                    temp_hist_preds_df = pd.DataFrame({
                        'datetime': df_model_train['datetime'],
                        f'{target_series_name}_predicted': hist_fit_predictions
                    })
                    df_hist_combined_predictions = pd.merge(df_hist_combined_predictions, temp_hist_preds_df, on='datetime', how='left')

                    r2 = r2_score(y_train, hist_fit_predictions)
                    rmse = np.sqrt(mean_squared_error(y_train, hist_fit_predictions))
                    non_zero_mask = y_train != 0
                    mape_str = "N/A"
                    if np.any(non_zero_mask):
                        mape = mean_absolute_percentage_error(y_train[non_zero_mask], hist_fit_predictions[non_zero_mask]) * 100
                        mape_str = f"{mape:.2f}%"
                    
                    model_perf_summary_text += f"Series '{target_series_name.upper()}': R²={r2:.3f}, RMSE={rmse:.2f}, MAPE={mape_str}\n"

                df_hist_combined_predictions['type'] = 'historical'
                model_perf_summary_text += "--------------------------"
                updated_stats_text = f"{base_stats_text_part}{model_perf_summary_text}"
                return df_hist_combined_predictions.to_json(date_format='iso', orient='split'), updated_stats_text, False
        
        except Exception as e:
            tb_str = traceback.format_exc()
            error_detail = f"Error during prediction: {str(e)}\nTraceback:\n{tb_str}"
            print(error_detail) 
            model_perf_summary_text += f"\nPREDICTION FAILED:\n{str(e)}"
            updated_stats_text = f"{base_stats_text_part}{model_perf_summary_text}"
            return None, updated_stats_text, True

    def update_main_chart(self, prediction_json, filtered_json, stored_json, selected_display_series):
        ctx = dash.callback_context
        trigger_id = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else 'No trigger'
        
        active_series = selected_display_series if selected_display_series else ['load'] 

        if trigger_id == 'prediction-data-main' and prediction_json:
                return self.build_load_figure(prediction_json, active_series)
        
        data_to_plot_json = filtered_json or stored_json
        return self.build_load_figure(data_to_plot_json, active_series)

    def update_forecast_results_display(self, prediction_data_json):
        if prediction_data_json:
            try:
                df = pd.read_json(prediction_data_json, orient='split')
                if df.empty or 'datetime' not in df.columns:
                    return html.P("No prediction data available.", className="text-muted small")

                df['datetime'] = pd.to_datetime(df['datetime'])
                forecast_df_base = df[df.get('type') == 'historical'].copy()  # Chỉ hiển thị model fit
                if forecast_df_base.empty:
                    return html.P("No historical prediction data available.", className="text-muted small")

                forecast_df_base['Time'] = forecast_df_base['datetime'].dt.strftime('%d/%m/%Y %H:%M')
                
                display_cols_data = [{'name': 'Time', 'id': 'Time'}]
                
                predicted_series_found_in_forecast = False
                for series_key in ['load', 'smp', 'fmp']: 
                    predicted_col_name = f"{series_key}_predicted"
                    if predicted_col_name in forecast_df_base.columns and not forecast_df_base[predicted_col_name].isnull().all():
                        col_label = f"Model Fit {series_key.upper()}"
                        display_cols_data.append({'name': col_label, 'id': predicted_col_name, 'type': 'numeric', 'format': {'specifier': ',.1f'}})
                        predicted_series_found_in_forecast = True
                
                if not predicted_series_found_in_forecast:
                    return html.P("No model fit predictions available for any series.", className="text-muted small")

                columns_for_table_records = ['Time'] + [col['id'] for col in display_cols_data if col['id'] != 'Time']
                table_data_records = forecast_df_base[columns_for_table_records].to_dict('records')

                return dash_table.DataTable(
                    data=table_data_records, columns=display_cols_data,
                    style_table={'height': '180px', 'overflowY': 'auto', 'border': '1px solid #ccc'},
                    style_cell={'textAlign': 'left', 'padding': '5px', 'font-size':'0.8rem'},
                    style_header={'fontWeight': 'bold', 'backgroundColor': '#e9ecef'}, page_size=1000,
                )
            except Exception as e:
                print(f"Error updating table: {e}")
                traceback.print_exc()
                return html.P(f"Error rendering table: {e}", className="text-danger small")
        return html.P("No prediction data available.", className="text-muted small")

    def export_prediction_results(self, n_clicks, prediction_data_json):
        if n_clicks and prediction_data_json:
            df_full = pd.read_json(prediction_data_json, orient='split')
            if df_full.empty: return None
            df_full['datetime'] = pd.to_datetime(df_full['datetime'])
            
            output_stream = io.BytesIO()
            with pd.ExcelWriter(output_stream, engine='xlsxwriter') as writer:
                hist_df = df_full[df_full.get('type') == 'historical'].copy()
                if not hist_df.empty:
                    hist_export_cols = {'datetime': 'Timestamp'}
                    for series_key in ['load', 'smp', 'fmp']:
                        if series_key in hist_df.columns and not hist_df[series_key].isnull().all():
                            hist_export_cols[series_key] = f'Actual_{series_key.upper()}'
                        if f'{series_key}_predicted' in hist_df.columns and not hist_df[f'{series_key}_predicted'].isnull().all():
                            hist_export_cols[f'{series_key}_predicted'] = f'ModelFit_{series_key.upper()}'
                    
                    hist_df_export = hist_df[list(c for c in hist_export_cols.keys() if c in hist_df.columns)].rename(columns=hist_export_cols)
                    if not hist_df_export.empty:
                            hist_df_export.to_excel(writer, sheet_name="Historical_Data_and_Fits", index=False)
            
            output_stream.seek(0)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            return dcc.send_bytes(output_stream.read(), f"TimeSeriesFitResults_{timestamp}.xlsx")
        return None

# --- END OF FILE app_callbacks.py ---
