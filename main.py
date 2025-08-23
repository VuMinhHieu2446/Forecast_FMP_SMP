# --- START OF FILE main.py ---

import dash
import dash_bootstrap_components as dbc
from app_layout import AppLayout
from app_callbacks import AppCallbacks

# 1. Initialize the Dash App
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "Time Series Forecasting - Multi-Series Prediction"

# Optional: Suppress callback exceptions for smoother development if needed.
# app.config.suppress_callback_exceptions = True

# 2. Initialize Layout and Callback Managers
layout_manager = AppLayout()
# Pass the app instance to the callback manager so it can register callbacks.
# The __init__ method of AppCallbacks will handle the registration.
callback_manager = AppCallbacks(app)

# 3. Set the app layout by calling the setup method
app.layout = layout_manager.setup_layout()

# 4. Get the server instance for potential deployment
server = app.server

# 5. Run the app
if __name__ == '__main__':
    # Use the port from the original script
    app.run(debug=True, port=1609)

# --- END OF FILE main.py ---