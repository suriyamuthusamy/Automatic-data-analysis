
import os
import re
import pandas as pd
from groq import Groq
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv
import warnings

warnings.filterwarnings("ignore")

# ----------------------------
# Load Environment Variables
# ----------------------------
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError(
        "GROQ_API_KEY not found. Add it to your .env file."
    )

client = Groq(api_key=api_key)

# IMPORTANT:
# Do NOT put a comma after the model name.
# A trailing comma would convert this string into a tuple.
MODEL = "openai/gpt-oss-120b"


# ----------------------------
# Helper: Display Pivot Tables Visually
# ----------------------------
def display_visual_table(data, title="Data Summary"):
    """
    Renders any Pandas DataFrame, Series, or Pivot Table
    inside an interactive visual popup window.
    """

    # Convert Series to DataFrame
    if isinstance(data, pd.Series):
        data = data.to_frame()

    # Fallback for plain text or scalar outputs
    elif not isinstance(data, pd.DataFrame):
        print(f"\n--- {title} ---")
        print(data)
        return

    # Reset index so grouped/pivot index becomes visible
    plot_df = data.reset_index()

    # Convert column names to strings
    plot_df.columns = [str(c) for c in plot_df.columns]

    # Convert values to safe display strings
    def format_value(x):
        if isinstance(x, float):
            return f"{x:.2f}"

        if isinstance(x, int) and not isinstance(x, bool):
            return str(x)

        return str(x)

    plot_df = plot_df.map(format_value)

    # Calculate popup size
    num_cols = len(plot_df.columns)
    num_rows = len(plot_df)

    fig_width = max(8, num_cols * 1.8)
    fig_height = max(3, num_rows * 0.35 + 1.5)

    # Prevent extremely large windows
    fig_width = min(fig_width, 16)
    fig_height = min(fig_height, 10)

    fig, ax = plt.subplots(
        figsize=(fig_width, fig_height)
    )

    ax.axis("off")
    ax.axis("tight")

    # Create table
    table = ax.table(
        cellText=plot_df.values,
        colLabels=plot_df.columns,
        loc="center",
        cellLoc="center"
    )

    # Table styling
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.1, 1.4)

    for (row, col), cell in table.get_celld().items():

        if row == 0:
            cell.set_text_props(
                weight="bold",
                color="white"
            )
            cell.set_facecolor("#2C3E50")

        else:
            if row % 2 == 0:
                cell.set_facecolor("#F8F9FA")
            else:
                cell.set_facecolor("#FFFFFF")

    plt.title(
        title,
        fontsize=13,
        pad=15,
        weight="bold",
        color="#2C3E50"
    )

    plt.tight_layout()
    plt.show()


# ----------------------------
# Load Dataset
# ----------------------------
def load_file(file_path):

    file_path = file_path.strip("'\"")

    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".csv":

        df = pd.read_csv(file_path)

    elif ext in [".xlsx", ".xls"]:

        df = pd.read_excel(file_path)

    else:

        raise ValueError(
            "Only CSV and Excel files are supported."
        )

    print(
        f"\nLoaded Successfully | "
        f"Rows: {len(df)} | "
        f"Columns: {len(df.columns)}"
    )

    return df


# ----------------------------
# Dataset Summary
# ----------------------------
def summarize_data(df):

    sample = df.head(15).to_string(index=False)

    prompt = f"""
You are an expert Data Analyst.

Dataset Information

Columns:
{list(df.columns)}

Shape:
{df.shape}

Missing Values:
{df.isnull().sum().to_string()}

Data Types:
{df.dtypes.to_string()}

Sample Data:
{sample}

Generate:

1. Dataset overview
2. Important columns
3. Numerical insights
4. Missing value analysis
5. Interesting patterns
6. Business insights
7. Recommendations

Keep the explanation clear and practical.
"""

    response = client.chat.completions.create(

        model=MODEL,

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],

        temperature=0.3,

        max_tokens=1000
    )

    return response.choices[0].message.content


# ----------------------------
# Smart Query Processor
# ----------------------------
def ask_question(df, question):

    sample = df.head(5).to_string(index=False)

    prompt = f"""
You are a strict data analyst assistant that generates
Python code using pandas, matplotlib, or seaborn based
on user requests.

Dataset Columns:
{list(df.columns)}

Data Types:
{df.dtypes.to_string()}

Sample Data:
{sample}

User Request:
"{question}"

CRITICAL ARCHITECTURE RULES:

1. Respond ONLY with a valid Python code block wrapped
inside ```python and ```.
No extra conversational commentary.

2. Assume the DataFrame is already loaded and named `df`.

3. DETECT USER INTENT:

IF the user asks for:

- pivot table
- cross-tab
- aggregation
- grouped calculation
- statistical matrix

Then:

- Calculate the resulting DataFrame or Series.
- Send it to:

display_visual_table(
    result_dataframe,
    title="Descriptive Title Here"
)

- Do NOT use print().
- Do NOT create standard text tables.
- ALWAYS use display_visual_table(...).

IF the user asks for:

- chart
- plot
- graph
- drawing
- visualization

Then:

- Use matplotlib or seaborn.
- Create a clear visualization.
- Add meaningful title and axis labels.
- End the code with:

plt.show()

- Do NOT use display_visual_table() for charts.

4. Ensure all column names match the dataset columns exactly.

5. Keep mathematical operations safe against:
- division by zero
- missing values
- invalid data types

6. Use only pandas, matplotlib, seaborn, and the
already available DataFrame `df`.

7. Do not import external libraries.

8. Generated code must be directly executable.
"""

    response = client.chat.completions.create(

        model=MODEL,

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],

        temperature=0.1,

        max_tokens=600
    )

    return response.choices[0].message.content


# ----------------------------
# Main Execution Loop
# ----------------------------
def main():

    print("=" * 60)

    print(
        "AI Data Analyst (Groq) — "
        "Interactive Visual Tables & Charts"
    )

    print("=" * 60)

    # Ask dataset path
    file_path = input(
        "\nEnter CSV/Excel path: "
    )

    # Load dataset
    df = load_file(file_path)

    # Generate AI summary
    print("\nGenerating summary...\n")

    summary = summarize_data(df)

    print(summary)

    # Engine information
    print("\n" + "=" * 50)

    print(
        "💡 Engine Ready! Loop is open infinitely "
        "until you type 'exit'."
    )

    print(
        "- For Visual Tables: "
        "'Make a pivot table of sales by region and product category'"
    )

    print(
        "- For Visual Charts: "
        "'Plot a line chart of sales trends'"
    )

    print("=" * 50 + "\n")

    # Infinite question loop
    while True:

        question = input(
            "👉 Ask a question: "
        ).strip()

        # Ignore empty input
        if not question:
            continue

        # Exit commands
        if question.lower() in ["exit", "quit"]:

            print(
                "\nExiting. Program closed."
            )

            break

        # Ask Groq
        try:

            ai_response = ask_question(
                df,
                question
            )

        except Exception as e:

            print(
                f"\n❌ Groq API Error: {e}"
            )

            continue

        # Extract Python code block
        code_match = re.search(
            r"```python(.*?)```",
            ai_response,
            re.DOTALL
        )

        print(
            "\n"
            + "." * 30
            + " RENDERING OUTPUT "
            + "." * 30
        )

        # If valid Python code is returned
        if code_match:

            extracted_code = (
                code_match.group(1).strip()
            )

            try:

                # Safe execution context
                local_vars = {

                    "df": df,

                    "pd": pd,

                    "plt": plt,

                    "sns": sns,

                    "display_visual_table":
                        display_visual_table
                }

                exec(
                    extracted_code,
                    globals(),
                    local_vars
                )

            except Exception as e:

                print(
                    f"❌ Execution Error: {e}"
                )

                print(
                    "\nAttempted to run code:"
                )

                print(extracted_code)

        else:

            print(
                ai_response.strip()
            )

        print(
            "." * 78
            + "\n"
        )


# ----------------------------
# Program Entry Point
# ----------------------------
if __name__ == "__main__":
    main()

