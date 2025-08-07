# --- START OF FILE app_layout.py ---

import dash
from dash import dcc, html
import dash_bootstrap_components as dbc
from datetime import datetime, timedelta, date

# --- LSTM Specific Imports ---
# This check is needed here to correctly configure the model dropdown in the layout.
try:
    # We only need to check for availability, not use the classes here.
    from keras.models import Sequential
    KERAS_AVAILABLE = True
except ImportError:
    print("WARNING (Layout): Keras/TensorFlow not found. LSTM model option will be disabled.")
    KERAS_AVAILABLE = False


class AppLayout:
    """
    Manages the layout definition of the Dash application.
    """
    def setup_layout(self):
        """
        Constructs the entire application layout.
        Returns:
            dbc.Container: The root component of the application's layout.
        """
        panel_style = {'border': '1px solid #ccc', 'padding': '15px', 'height': 'calc(100vh - 100px)', 'overflowY': 'auto', 'background-color': '#f0f0f0'}
        card_style = {'margin-bottom': '15px', 'border': '1px solid #ddd'}
        default_filter_start_date = (datetime.now() - timedelta(days=29)).date()
        default_filter_end_date = datetime.now().date()
        
        model_options = [
            {"label": "Linear Regression", "value": "linear"},
            {"label": "Time Series Regression (y=f(t))", "value": "time_series_regression"},
            {"label": "Polynomial Regression", "value": "polynomial"},
            {"label": "Random Forest", "value": "ml_random_forest"},
            {"label": "LSTM", "value": "lstm"}, 
            {"label": "Gaussian Process Regression", "value": "gpr"}
        ]
        
        if not KERAS_AVAILABLE:
            model_options[4]['disabled'] = True
            model_options[4]['label'] = "LSTM (tensorflow/keras not installed)"
        else:
            model_options[4]['label'] = "LSTM (Uses lstm_model.h5 if compatible, else trains new)"


        return dbc.Container([
            dbc.Row(dbc.Col(html.H3("Time Series Forecasting - Multi-Series Prediction", className="my-3 text-center", style={'font-weight':'bold'}), width=12)),
            dbc.Row([
                dbc.Col([
                    html.Div([
                        dcc.Upload(id='upload-data-button', children=dbc.Button("📁 Load Excel File", id="btn-load-excel", color="primary", className="w-100", outline=True), multiple=False, accept='.xlsx,.xls', style={'margin-bottom': '15px'}),
                        dbc.Card([
                            dbc.CardHeader("Display & Prediction Settings"),
                            dbc.CardBody([
                                dbc.Label("Series to Display on Chart:"),
                                dbc.Checklist(id='series-selector-main', options=[{'label': 'Load', 'value': 'load', 'disabled': True}], value=['load'], inline=True, className="mb-2"),
                                html.Hr(),
                                dbc.Label("Series to Predict (Sklearn models only):"),
                                dbc.Checklist(id='predict-series-selector', options=[{'label': 'Load', 'value': 'load', 'disabled': True}], value=['load'], inline=True, className="mb-2"),
                                html.Hr(),
                                dbc.Label("Prediction Model Type:"),
                                dcc.Markdown("*(LSTM predicts all available series, or specific set if using pre-trained)*", style={'font-size':'0.8rem'}),
                                dbc.Select(id='model-selector', options=model_options, value="linear", className="mb-2"),
                                dbc.Label("Forecast Days:"),
                                dbc.Input(id="forecast-days-input", type="number", value=7, min=1, max=90, step=1, className="mb-2"),
                            ])
                        ], style=card_style),
                        dbc.Button("🔮 Predict", id="predict-button", color="success", className="w-100 mb-2", disabled=True),
                        dbc.Button("📤 Export Results", id="export-button", color="warning", className="w-100 mb-3", disabled=True),
                        dbc.Card([
                            dbc.CardHeader("Forecast Results (Table)"),
                            dbc.CardBody([html.Div(id="forecast-results-table-container", style={'min-height': '150px'})])
                        ], style={**card_style, 'min-height': '200px'}),
                        dbc.Label("Status:", className="mt-2 small"),
                        html.Div(id="status-label", children="Ready", className="text-muted small", style={'padding':'5px', 'border': '1px dashed #ccc', 'min-height':'40px'})
                    ], style=panel_style)
                ], md=3, style={'padding-right':'5px'}),
                dbc.Col([
                    html.Div([
                         dcc.Graph(id='load-time-chart', style={'height': 'calc(65% - 20px)', 'border': '1px solid #ccc'}),
                         dbc.Card([
                             dbc.CardHeader("📅 Date Filter"),
                             dbc.CardBody([dcc.DatePickerRange(id='date-range-picker-main', start_date=default_filter_start_date, end_date=default_filter_end_date, min_date_allowed=date(2010, 1, 1), max_date_allowed=(datetime.now() + timedelta(days=365*2)).date(), display_format='DD/MM/YYYY', className="w-100", clearable=True, updatemode='singledate')], style={'padding':'10px'})
                         ], style={**card_style, 'height':'calc(35% - 20px)', 'margin-top':'10px'})
                    ], style=panel_style)
                ], md=6, style={'padding-left':'5px', 'padding-right':'5px'}),
                dbc.Col([
                    html.Div([
                        dbc.Card([
                            dbc.CardHeader("📊 Data Statistics / Model Performance"),
                            dbc.CardBody([dcc.Textarea(id='statistics-display', value="Load data to see statistics...", style={'width': '100%', 'height': 'calc(100% - 30px)', 'min-height':'300px', 'font-family':'monospace'}, readOnly=True)])
                        ], style={**card_style, 'height':'100%'})
                    ], style=panel_style)
                ], md=3, style={'padding-left':'5px'}),
            ], className="g-0"),
            dcc.Store(id='stored-data-main'), dcc.Store(id='filtered-data-main'),
            dcc.Store(id='prediction-data-main'), dcc.Download(id="download-results-main")
        ], fluid=True, style={'background-color': '#e0e0e0', 'padding':'10px', 'height':'100vh', 'overflow':'hidden'})

# --- END OF FILE app_layout.py ---