import marimo

__generated_with = "0.23.6"
app = marimo.App(width="full")


@app.cell
def _(mo):
    mo.md("""
    # AI-Powered Dashboard
    Talk to the agent in the sidebar to control this app.
    """)
    return


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import numpy as np
    import altair as alt
    from src.state_manager import registry
    from src.agent_core import run_agent_turn

    return alt, mo, np, pd, registry, run_agent_turn


@app.cell
def _(np, pd):
    # Create some random data
    data = pd.DataFrame({
        'category': ['A', 'B', 'C', 'D', 'E'] * 20,
        'value': np.random.randn(100).cumsum(),
        'x': np.arange(100)
    })
    return (data,)


@app.cell
def _(data, registry):
    # Register data for the agent
    registry.register_data("main_data", data)
    return


@app.cell
def _(registry):
    # Define States (Creation only)
    get_threshold, set_threshold = registry.register(
        key="threshold",
        initial_value=50,
        description="Filter data by x-value threshold (0-100)"
    )

    get_chart_color, set_chart_color = registry.register(
        key="chart_color",
        initial_value="steelblue",
        description="The color of the bars/lines in the chart"
    )

    get_selection, set_selection = registry.register(
        key="plot_selection",
        initial_value={},
        description="The points currently selected on the plot"
    )
    return (
        get_chart_color,
        get_threshold,
        set_chart_color,
        set_selection,
        set_threshold,
    )


@app.cell
def _(get_chart_color, get_threshold, mo):
    # Create UI Elements (Creation only)
    threshold_slider = mo.ui.slider(1, 100, value=get_threshold(), label="Threshold")
    color_picker = mo.ui.dropdown(["steelblue", "orange", "green", "red"], value=get_chart_color(), label="Theme Color")
    return color_picker, threshold_slider


@app.cell
def _(
    color_picker,
    get_chart_color,
    get_threshold,
    set_chart_color,
    set_threshold,
    threshold_slider,
):
    # Sync UI -> State (In a separate cell)
    if threshold_slider.value != get_threshold():
        set_threshold(threshold_slider.value)

    if color_picker.value != get_chart_color():
        set_chart_color(color_picker.value)
    return


@app.cell
def _(alt, data, get_chart_color, get_threshold, mo):
    # Filter data based on state
    filtered_data = data[data['x'] < get_threshold()]

    # Create Chart
    chart = alt.Chart(filtered_data).mark_bar(color=get_chart_color()).encode(
        x='x',
        y='value',
        color='category',
        tooltip=['category', 'value']
    ).properties(width="container", height=400)

    # Create interactive chart widget
    interactive_chart = mo.ui.altair_chart(chart)
    return (interactive_chart,)


@app.cell
def _(interactive_chart, set_selection):
    # Sync Chart Selection -> State
    if interactive_chart.value is not None:
        set_selection(interactive_chart.value)
    return


@app.cell
def _(mo, run_agent_turn):
    async def agent_chat_handler(messages, config):
        # In ADK, we run via the asynchronous runner logic
        response = await run_agent_turn(messages[-1].content)
        return response

    chat = mo.ui.chat(
        model=agent_chat_handler,
        prompts=["Set threshold to 20", "Change color to orange", "What is currently selected?"],
        show_configuration_controls=False
    )

    mo.sidebar(chat)
    return


@app.cell
def _(color_picker, interactive_chart, mo, threshold_slider):
    # Display the final layout
    mo.vstack([
        mo.hstack([threshold_slider, color_picker], justify="start"),
        interactive_chart
    ])
    return


if __name__ == "__main__":
    app.run()
