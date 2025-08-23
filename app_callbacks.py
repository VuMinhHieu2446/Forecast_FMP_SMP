import dash
from dash import dcc, html, Input, Output, State, dash_table
import plotly.graph_objs as go
import pandas as pd
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error
from sklearn.impute import SimpleImputer
import base64
import io
from datetime import datetime, timedelta
import traceback
import os
import json
import pickle
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from joblib import load
try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.losses import MeanSquaredError
    KERAS_AVAILABLE = True
except ImportError:
    KERAS_AVAILABLE = False
    print("CẢNH BÁO (Callbacks): Không tìm thấy Keras/TensorFlow. Dự đoán LSTM sẽ bị vô hiệu hóa.")

class AppCallbacks:
    def __init__(self, app):
        """
        Quản lý tất cả các callback cho ứng dụng Dash.

        Args:
            app (dash.Dash): Đối tượng ứng dụng Dash.
        """
        self.app = app
        self.register_all_callbacks()

    def register_all_callbacks(self):
        """
        Liên kết tất cả các hàm callback với đối tượng ứng dụng.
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
             State('forecast-days-input', 'value'), State('future-forecast-days-input', 'value'),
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

    def predict_next_values(self, model, data, start_idx, window_size, num_predictions):
        """
        Dự đoán các giá trị tiếp theo bằng mô hình LSTM (Dense(48) output).

        Args:
            model: Mô hình Keras LSTM đã tải.
            data: Mảng dữ liệu đã chuẩn hóa.
            start_idx: Chỉ số bắt đầu cho chuỗi đầu vào.
            window_size: Kích thước cửa sổ chuỗi đầu vào.
            num_predictions: Số lượng dự đoán cần tạo.

        Returns:
            np.array: Các giá trị dự đoán (đã chuẩn hóa).
        """
        max_predictions = 336  # Tối đa 7 ngày (7 * 48)
        num_predictions = min(num_predictions, max_predictions)
        
        predictions = []
        current_sequence = data[start_idx:start_idx + window_size].reshape(1, window_size, 1)
        for _ in range((num_predictions + 47) // 48):  # Số bước cần thiết
            next_pred = model.predict(current_sequence, verbose=0)  # Dự đoán 48 giá trị
            predictions.extend(next_pred[0][:num_predictions - len(predictions)])  # Thêm giá trị còn lại
            if len(predictions) >= num_predictions:
                break
            current_sequence = np.roll(current_sequence, -48, axis=1)  # Dịch trái 48
            current_sequence[0, -48:, 0] = next_pred[0]  # Cập nhật với 48 giá trị mới
        return np.array(predictions[:num_predictions])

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
                    raise ValueError("Dữ liệu rỗng sau khi đọc từ JSON.")
                
                df['datetime'] = pd.to_datetime(df['datetime'])

                historical_data = df[df.get('type') == 'historical'].copy() if 'type' in df.columns else df.copy()
                forecast_data = df[df.get('type') == 'forecast'].copy() if 'type' in df.columns else pd.DataFrame()

                for series_key in selected_display_series:
                    # Vẽ dữ liệu thực tế
                    if series_key in actual_series_styles:
                        style = actual_series_styles[series_key]
                        if not historical_data.empty and series_key in historical_data.columns and not historical_data[series_key].isnull().all():
                            fig.add_trace(go.Scatter(
                                x=historical_data['datetime'], y=historical_data[series_key],
                                mode='lines', name=f"Thực tế {style['name']}", line=dict(color=style['color'])
                            ))

                    # Vẽ dữ liệu dự đoán (Model Fit)
                    if series_key in predicted_series_styles:
                        pred_style = predicted_series_styles[series_key]
                        predicted_col_name = f"{series_key}_predicted"
                        if predicted_col_name in historical_data.columns and not historical_data[predicted_col_name].isnull().all():
                            fig.add_trace(go.Scatter(
                                x=historical_data['datetime'], y=historical_data[predicted_col_name],
                                mode='lines', name=f"Model Fit ({pred_style['name']})", line=dict(color=pred_style['fit_color'], dash='dash')
                            ))

                        # Vẽ dữ liệu dự đoán tương lai
                        if not forecast_data.empty and predicted_col_name in forecast_data.columns and not forecast_data[predicted_col_name].isnull().all():
                            fig.add_trace(go.Scatter(
                                x=forecast_data['datetime'], y=forecast_data[predicted_col_name],
                                mode='lines', name=f"Dự đoán ({pred_style['name']})", line=dict(color=pred_style['fit_color'], dash='dot')
                            ))
                
                fig.update_layout(
                    title='Biểu đồ chuỗi thời gian', xaxis_title='Thời gian', yaxis_title='Giá trị',
                    hovermode='x unified', template='plotly_white',
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                return fig
            except Exception as e:
                print(f"Lỗi trong build_load_figure: {e}")
                traceback.print_exc()

        fig.update_layout(title='Chưa tải dữ liệu hoặc lỗi hiển thị', xaxis_title='Thời gian', yaxis_title='Giá trị')
        return fig

    def update_data_on_upload(self, contents, filename):
        default_series_options = [{'label': 'Load', 'value': 'load', 'disabled': True},
                                 {'label': 'SMP', 'value': 'smp', 'disabled': True},
                                 {'label': 'FMP', 'value': 'fmp', 'disabled': True}]
        default_series_value = []

        if contents is not None:
            try:
                content_type, content_string = contents.split(',')
                decoded = base64.b64decode(content_string)
                df_excel = pd.read_excel(io.BytesIO(decoded), skiprows=2)

                required_dt_cols = ['nd_day', 'nd_month', 'nd_year', 'nd_hours', 'nd_minutes']
                if not all(col in df_excel.columns for col in required_dt_cols):
                    raise ValueError(f"Thiếu cột thời gian: {', '.join(col for col in required_dt_cols if col not in df_excel.columns)}.")
                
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
                            initial_display_value.append(s_key)
                            initial_predict_value.append(s_key)
                        else: 
                            if s_mandatory: raise ValueError(f"Cột bắt buộc '{s_key}' có nhưng không chứa dữ liệu hợp lệ.")
                            option_dict['disabled'] = True
                    elif s_mandatory:
                        raise ValueError(f"Thiếu cột bắt buộc: '{s_key}'.")
                    else: 
                        option_dict['disabled'] = True
                    
                    final_display_options.append(option_dict.copy())
                    final_predict_options.append(option_dict.copy())

                columns_to_keep = ['datetime'] + loaded_series_data_cols
                processed_df = df_excel[columns_to_keep].copy()
                
                required_cols_for_dropna = ['datetime', 'load']
                
                processed_df.dropna(subset=required_cols_for_dropna, how='any', inplace=True)
                processed_df.sort_values('datetime', inplace=True, ignore_index=True)
                
                if processed_df.empty:
                    raise ValueError("Không có dữ liệu hợp lệ sau khi xử lý (thiếu thời gian hoặc cột load).")
                if processed_df['load'].isnull().all():
                    raise ValueError("Cột bắt buộc 'load' không có dữ liệu số hợp lệ sau khi xử lý ban đầu.")

                min_date_data, max_date_data = processed_df['datetime'].min(), processed_df['datetime'].max()
                status_msg = f"Tải '{filename}' thành công: {len(processed_df)} hàng, {len(loaded_series_data_cols)} chuỗi ({', '.join(loaded_series_data_cols)})."
                
                stats_text = f"Tệp: {filename}\nSố hàng: {len(processed_df)}\nPhạm vi ngày: {min_date_data.strftime('%Y-%m-%d %H:%M')} đến {max_date_data.strftime('%Y-%m-%d %H:%M')}\n"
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
                error_detail = f"Lỗi khi tải tệp: {str(e)}\nTraceback:\n{tb_str}"
                print(error_detail)
                return (
                    None, f"Không thể tải '{filename}': {str(e)}", True,
                    None, None,
                    f"Lỗi: {str(e)}",
                    default_series_options, default_series_value,
                    default_series_options, default_series_value
                )
        return None, "Sẵn sàng", True, None, None, "Tải dữ liệu để xem thống kê...", default_series_options, default_series_value, default_series_options, default_series_value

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
            print(f"Lỗi trong filter_data_by_date_picker: {e}")
            traceback.print_exc()
            return None

    def create_gpr_features(self, df, target_series_name, df_train_input=None):
        """
        Tạo đặc trưng cho mô hình GPR, bao gồm cả load và load_smooth. Chỉ dùng cho lịch sử.
        """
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
        
        if 'load' in df_train_input.columns:
            df_out['load'] = df_train_input['load']
            df_out['load_smooth'] = df_train_input['load'].rolling(window=12).mean()
        df_out['lag_1'] = df_out[target_series_name].shift(1)
        df_out['lag_24'] = df_out[target_series_name].shift(24)
        df_out['rolling_mean'] = df_out[target_series_name].rolling(window=12).mean()
        df_out['rolling_std'] = df_out[target_series_name].rolling(window=12).std()
        
        return df_out

    def make_prediction_multi_series(self, n_clicks, filtered_data_json, stored_data_json, forecast_days, future_forecast_days, stats_text, series_to_predict):
        if n_clicks is None or (filtered_data_json is None and stored_data_json is None):
            return None, stats_text, True
        
        try:
            data_json = filtered_data_json or stored_data_json
            df_full = pd.read_json(data_json, orient='split')
            if df_full.empty:
                raise ValueError("Không có dữ liệu để dự đoán.")
            
            df_full['datetime'] = pd.to_datetime(df_full['datetime'])
            df_full.sort_values('datetime', inplace=True, ignore_index=True)
            
            # Giới hạn số hàng để tránh tiêu tốn bộ nhớ
            max_rows = 10000
            if len(df_full) > max_rows:
                df_full = df_full.iloc[-max_rows:].copy().reset_index(drop=True)
                print(f"CẢNH BÁO: Dữ liệu quá lớn ({len(df_full)} hàng), giới hạn còn {max_rows} hàng cuối.")
            
            base_stats_text_part = stats_text.split("--------------------------")[0] if "--------------------------" in stats_text else stats_text
            model_perf_summary_text = "--------------------------\n"
            target_series_names = series_to_predict if series_to_predict else ['load', 'smp', 'fmp']
            df_hist_combined_predictions = df_full.copy()
            df_forecast_combined = pd.DataFrame()
            
            # Dự đoán Load bằng LSTM
            load_future_predictions = None
            if 'load' in target_series_names and KERAS_AVAILABLE:
                if 'load' not in df_full.columns or df_full['load'].isnull().all():
                    model_perf_summary_text += "Chuỗi 'LOAD': thiếu hoặc không có dữ liệu hợp lệ. Bỏ qua.\n"
                else:
                    # Tải scaler và mô hình
                    scaler_path = 'model/scaler.pkl'
                    model_path = 'model/3_lstm_model.h5'
                    if not (os.path.exists(scaler_path) and os.path.exists(model_path)):
                        model_perf_summary_text += f"LSTM: Không tìm thấy file scaler hoặc mô hình tại {scaler_path} hoặc {model_path}.\n"
                    else:
                        with open(scaler_path, 'rb') as f:
                            scaler = pickle.load(f)
                        
                        model = load_model(model_path, custom_objects={'mse': MeanSquaredError()})
                        
                        # Chuẩn hóa dữ liệu từ DataFrame đã tải
                        load_values = df_full['load'].dropna().values
                        if len(load_values) == 0:
                            model_perf_summary_text += "Chuỗi 'LOAD': Không có dữ liệu hợp lệ sau khi bỏ NaN.\n"
                        else:
                            data_normalized = scaler.transform(load_values.reshape(-1, 1)).flatten()
                            
                            # Dự đoán lịch sử (cho forecast_days cuối)
                            window_size = 48
                            num_values = min(forecast_days * 48, 336)  # Giới hạn tối đa 7 ngày
                            start_idx = max(0, len(load_values) - window_size - num_values)
                            if len(load_values) < window_size + num_values:
                                model_perf_summary_text += f"Chuỗi 'LOAD': Không đủ dữ liệu cho {forecast_days} ngày (cần {window_size + num_values} giá trị, tìm thấy {len(load_values)}).\n"
                            else:
                                predictions_normalized = self.predict_next_values(model, data_normalized, start_idx, window_size, num_values)
                                hist_fit_predictions = scaler.inverse_transform(predictions_normalized.reshape(-1, 1)).flatten()
                                
                                df_hist_combined_predictions['load_predicted'] = np.nan
                                pred_indices = df_full.index[-num_values:]
                                if len(pred_indices) == len(hist_fit_predictions):
                                    df_hist_combined_predictions.loc[pred_indices, 'load_predicted'] = hist_fit_predictions
                                else:
                                    model_perf_summary_text += f"Chuỗi 'LOAD': Kích thước dự đoán không khớp (kỳ vọng {len(pred_indices)}, nhận {len(hist_fit_predictions)}).\n"
                                
                                # Tính toán các chỉ số
                                y_train = load_values[-num_values:]
                                r2 = r2_score(y_train, hist_fit_predictions)
                                rmse = np.sqrt(mean_squared_error(y_train, hist_fit_predictions))
                                non_zero_mask = y_train != 0
                                mape_str = "N/A"
                                if np.any(non_zero_mask):
                                    mape = mean_absolute_percentage_error(y_train[non_zero_mask], hist_fit_predictions[non_zero_mask]) * 100
                                    mape_str = f"{mape:.2f}%"
                                
                                model_perf_summary_text += f"Chuỗi 'LOAD' (LSTM): R²={r2:.3f}, RMSE={rmse:.2f}, MAPE (cho {forecast_days} ngày cuối)={mape_str}\n"
                                
                                # Dự đoán tương lai cho load
                                if future_forecast_days and future_forecast_days > 0:
                                    future_points = min(future_forecast_days * 48, 336)  # Giới hạn tối đa 7 ngày
                                    start_idx_future = len(load_values) - window_size
                                    predictions_normalized_future = self.predict_next_values(model, data_normalized, start_idx_future, window_size, future_points)
                                    load_future_predictions = scaler.inverse_transform(predictions_normalized_future.reshape(-1, 1)).flatten()
                                    
                                    last_timestamp = df_full['datetime'].max()
                                    df_future = pd.DataFrame({
                                        'datetime': [last_timestamp + timedelta(minutes=30 * i) for i in range(future_points)],
                                        'load_predicted': load_future_predictions,
                                        'type': 'forecast'
                                    })
                                    df_forecast_combined = pd.concat([df_forecast_combined, df_future], ignore_index=True)
            
            # Dự đoán SMP và FMP bằng GPR cho lịch sử
            all_features = ['load', 'load_smooth', 'hour_sin', 'hour_cos', 'daily_sin', 'daily_cos',
                            'lag_1', 'lag_24', 'rolling_mean', 'rolling_std']
            
            for target_series_name in ['smp', 'fmp']:
                if target_series_name in target_series_names and target_series_name in df_full.columns and not df_full[target_series_name].isnull().all():
                    df_model_train = df_full.copy()
                    df_model_train_featured = self.create_gpr_features(df_model_train, target_series_name, df_train_input=df_full)
                    
                    gpr_features_file = f"gpr_features_{target_series_name}.json"
                    if not os.path.exists(gpr_features_file):
                        model_perf_summary_text += f"Chuỗi '{target_series_name.upper()}': Không tìm thấy file đặc trưng GPR '{gpr_features_file}'. Vui lòng chạy predict.py.\n"
                        continue
                    
                    with open(gpr_features_file, 'r') as f:
                        final_features = json.load(f)
                    
                    if not all(f in all_features for f in final_features):
                        model_perf_summary_text += f"Chuỗi '{target_series_name.upper()}': Một số đặc trưng cần thiết {final_features} không có trong các đặc trưng hiện có {all_features}.\n"
                        continue
                    
                    df_model_train = df_model_train_featured[['datetime', target_series_name] + final_features].dropna()
                    if len(df_model_train) < 48:
                        model_perf_summary_text += f"Chuỗi '{target_series_name.upper()}': Không đủ dữ liệu (tìm thấy {len(df_model_train)}, cần tối thiểu 48).\n"
                        continue
                    
                    X_train = df_model_train[final_features].values
                    y_train = df_model_train[target_series_name].values
                    
                    imputer = SimpleImputer(strategy='mean')
                    X_train = imputer.fit_transform(X_train)
                    
                    gpr_model_file = f"best_gpr_model_{target_series_name}.joblib"
                    if not os.path.exists(gpr_model_file):
                        model_perf_summary_text += f"Chuỗi '{target_series_name.upper()}': Không tìm thấy file mô hình GPR '{gpr_model_file}'. Vui lòng chạy predict.py.\n"
                        continue
                    
                    model = load(gpr_model_file)
                    
                    hist_fit_predictions = model.predict(X_train)
                    df_hist_combined_predictions[f'{target_series_name}_predicted'] = np.nan
                    df_hist_combined_predictions.loc[df_model_train.index, f'{target_series_name}_predicted'] = hist_fit_predictions
                    
                    r2 = r2_score(y_train, hist_fit_predictions)
                    rmse = np.sqrt(mean_squared_error(y_train, hist_fit_predictions))
                    
                    num_values = forecast_days * 48
                    if len(y_train) < num_values:
                        model_perf_summary_text += f"Chuỗi '{target_series_name.upper()}': Không đủ dữ liệu cho {forecast_days} ngày (cần {num_values} giá trị, tìm thấy {len(y_train)}).\n"
                        continue
                    
                    y_train_last_x = y_train[-num_values:]
                    hist_fit_predictions_last_x = hist_fit_predictions[-num_values:]
                    
                    non_zero_mask = y_train_last_x != 0
                    mape_str = "N/A"
                    if np.any(non_zero_mask):
                        mape = mean_absolute_percentage_error(y_train_last_x[non_zero_mask], hist_fit_predictions_last_x[non_zero_mask]) * 100
                        mape_str = f"{mape:.2f}%"
                    
                    model_perf_summary_text += f"Chuỗi '{target_series_name.upper()}': R²={r2:.3f}, RMSE={rmse:.2f}, MAPE (cho {forecast_days} ngày cuối)={mape_str}\n"
                    
                    
                    if future_forecast_days and future_forecast_days > 0:
                        future_points = min(future_forecast_days * 48, 336)
                        last_timestamp = df_full['datetime'].max()
                        start_10_days = last_timestamp - timedelta(days=10)
                        df_hist_series = df_full[['datetime', target_series_name]].dropna()
                        df_10_days = df_hist_series[(df_hist_series['datetime'] >= start_10_days) & (df_hist_series['datetime'] <= last_timestamp)]
                        
                    
                        
                        
                        df_10_days['date'] = df_10_days['datetime'].dt.date
                        day_pairs_list = []
                        for date, group in df_10_days.groupby('date'):
                            series_values = group[target_series_name].values
                            if len(series_values) == 48:
                                day_pairs_list.append(series_values)  
                        
                        
                        
                        real_predictions = []
                        num_days_future = future_forecast_days
                        for _ in range(num_days_future):
                            
                            day_idx = np.random.choice(len(day_pairs_list))
                            day_real = day_pairs_list[day_idx]
                            real_predictions.extend(day_real)
                        
                        
                        real_predictions = np.array(real_predictions[:future_points])
                        
                        df_future_series = pd.DataFrame({
                            'datetime': [last_timestamp + timedelta(minutes=30 * i) for i in range(future_points)],
                            f'{target_series_name}_predicted': real_predictions,
                            'type': 'forecast'
                        })
                        df_forecast_combined = pd.concat([df_forecast_combined, df_future_series], axis=1)
                        df_forecast_combined = df_forecast_combined.loc[:, ~df_forecast_combined.columns.duplicated()]  # Tránh duplicate cột datetime/type
            
            df_hist_combined_predictions['type'] = 'historical'
            df_combined = pd.concat([df_hist_combined_predictions, df_forecast_combined], ignore_index=True)
            model_perf_summary_text += "--------------------------"
            
            updated_stats_text = f"{base_stats_text_part}{model_perf_summary_text}"
            return df_combined.to_json(date_format='iso', orient='split'), updated_stats_text, False
        
        except Exception as e:
            tb_str = traceback.format_exc()
            error_detail = f"Lỗi trong quá trình dự đoán: {str(e)}\nTraceback:\n{tb_str}"
            print(error_detail) 
            model_perf_summary_text += f"\nDỰ ĐOÁN THẤT BẠI:\n{str(e)}"
            updated_stats_text = f"{base_stats_text_part}{model_perf_summary_text}"
            return None, updated_stats_text, True

    def update_main_chart(self, prediction_json, filtered_json, stored_json, selected_display_series):
        ctx = dash.callback_context
        trigger_id = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else 'Không có trigger'
        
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
                    return html.P("Không có dữ liệu dự đoán.", className="text-muted small")

                df['datetime'] = pd.to_datetime(df['datetime'])
                historical_df = df[df.get('type') == 'historical'].copy()
                forecast_df = df[df.get('type') == 'forecast'].copy()

                display_cols_data = [{'name': 'Thời gian', 'id': 'Time'}]
                predicted_series_found = False

                for series_key in ['load', 'smp', 'fmp']: 
                    predicted_col_name = f"{series_key}_predicted"
                    if predicted_col_name in historical_df.columns and not historical_df[predicted_col_name].isnull().all():
                        col_label = f"Model Fit {series_key.upper()}"
                        display_cols_data.append({'name': col_label, 'id': predicted_col_name, 'type': 'numeric', 'format': {'specifier': ',.1f'}})
                        predicted_series_found = True
                    if predicted_col_name in forecast_df.columns and not forecast_df[predicted_col_name].isnull().all():
                        col_label = f"Dự đoán {series_key.upper()}"
                        display_cols_data.append({'name': col_label, 'id': predicted_col_name, 'type': 'numeric', 'format': {'specifier': ',.1f'}})
                        predicted_series_found = True
                
                if not predicted_series_found:
                    return html.P("Không có dữ liệu model fit hoặc dự đoán cho bất kỳ chuỗi nào.", className="text-muted small")

                df['Time'] = df['datetime'].dt.strftime('%d/%m/%Y %H:%M')
                columns_for_table_records = ['Time'] + [col['id'] for col in display_cols_data if col['id'] != 'Time']
                table_data_records = df[columns_for_table_records].to_dict('records')

                return dash_table.DataTable(
                    data=table_data_records, columns=display_cols_data,
                    style_table={'height': '180px', 'overflowY': 'auto', 'border': '1px solid #ccc'},
                    style_cell={'textAlign': 'left', 'padding': '5px', 'font-size':'0.8rem'},
                    style_header={'fontWeight': 'bold', 'backgroundColor': '#e9ecef'}, page_size=1000,
                )
            except Exception as e:
                print(f"Lỗi khi cập nhật bảng: {e}")
                traceback.print_exc()
                return html.P(f"Lỗi khi hiển thị bảng: {e}", className="text-danger small")
        return html.P("Không có dữ liệu dự đoán.", className="text-muted small")

    def export_prediction_results(self, n_clicks, prediction_data_json):
        if n_clicks and prediction_data_json:
            df_full = pd.read_json(prediction_data_json, orient='split')
            if df_full.empty: return None
            df_full['datetime'] = pd.to_datetime(df_full['datetime'])
            
            output_stream = io.BytesIO()
            with pd.ExcelWriter(output_stream, engine='xlsxwriter') as writer:
                forecast_df = df_full[df_full.get('type') == 'forecast'].copy()
                
                if not forecast_df.empty:
                    forecast_export_cols = {'datetime': 'Timestamp'}
                    for series_key in ['load', 'smp', 'fmp']:
                        if f'{series_key}_predicted' in forecast_df.columns and not forecast_df[f'{series_key}_predicted'].isnull().all():
                            forecast_export_cols[f'{series_key}_predicted'] = f'Forecast_{series_key.upper()}'
                    forecast_df_export = forecast_df[list(c for c in forecast_export_cols.keys() if c in forecast_df.columns)].rename(columns=forecast_export_cols)
                    if not forecast_df_export.empty:
                        forecast_df_export.to_excel(writer, sheet_name="Future_Forecast", index=False)

                        # Định dạng số với 1 chữ số sau dấu phẩy
                        workbook = writer.book
                        worksheet = writer.sheets['Future_Forecast']
                        number_format = workbook.add_format({'num_format': '#,##0.0'})
                        # Áp dụng định dạng cho các cột số (bỏ cột Timestamp)
                        for col_idx, col_name in enumerate(forecast_df_export.columns):
                            if col_name != 'Timestamp':  # Bỏ qua cột Timestamp
                                worksheet.set_column(col_idx, col_idx, None, number_format)
            
            output_stream.seek(0)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            return dcc.send_bytes(output_stream.read(), f"TimeSeriesFitResults_{timestamp}.xlsx")
        return None