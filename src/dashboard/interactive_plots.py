import numpy as np
import plotly.graph_objects as go


def interactive_correlation_heatmap(df):

    # Keep only numeric columns
    numeric_df = df.select_dtypes(include=[np.number])

    # Correlation matrix
    corr = numeric_df.corr()

    # Build interactive heatmap
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.columns,
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            hoverongaps=False,
            hovertemplate=
                "<b>X:</b> %{x}<br>" +
                "<b>Y:</b> %{y}<br>" +
                "<b>Correlation:</b> %{z:.3f}<extra></extra>"
        )
    )

    fig.update_layout(
        template="plotly_dark",
        height=1000,
        width=1000,

        margin=dict(
            l=50,
            r=50,
            t=80,
            b=50
        ),

        xaxis=dict(
            tickangle=45,
            side="bottom"
        ),

        yaxis=dict(
            autorange="reversed"
        )
    )

    return fig

# ----------------------------------------
# Actual vs Predicted
# ----------------------------------------

def interactive_actual_vs_predicted(
    y_true,
    y_pred,
    title="Actual vs Predicted"
):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=y_true,
            y=y_pred,
            mode='markers',
            marker=dict(
                color='#00ADB5',
                size=8,
                opacity=0.7
            ),
            name='Predictions',
            hovertemplate=
            "<b>Actual:</b> %{x}<br>" +
            "<b>Predicted:</b> %{y}<extra></extra>"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[min(y_true), max(y_true)],
            y=[min(y_true), max(y_true)],
            mode='lines',
            line=dict(color='red', dash='dash'),
            name='Perfect Prediction'
        )
    )

    fig.update_layout(
        template='plotly_dark',
        title=title,
        xaxis_title='Actual Values',
        yaxis_title='Predicted Values',
        height=700
    )

    return fig


# ----------------------------------------
# Residual Plot
# ----------------------------------------

def interactive_residual_plot(
    y_true,
    y_pred,
    title="Residual Plot"
):

    residuals = y_true - y_pred

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=y_true,
            y=residuals,
            mode='markers',
            marker=dict(
                color='#FFD369',
                size=8,
                opacity=0.7
            ),
            name='Residuals',
            hovertemplate=
            "<b>Actual:</b> %{x}<br>" +
            "<b>Residual:</b> %{y}<extra></extra>"
        )
    )

    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="red"
    )

    fig.update_layout(
        template='plotly_dark',
        title=title,
        xaxis_title='Actual Values',
        yaxis_title='Residuals',
        height=700
    )

    return fig